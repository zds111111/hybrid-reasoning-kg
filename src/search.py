# -*- coding: utf-8 -*-
"""经典启发式搜索：A* 与 MCTS（UCT/PUCT）。

两者共享同一接口，语义引导的逐步关系先验与遗传算法优化的打分权重共同注入
搜索过程，构成「经典启发式搜索 + 遗传算法优化 + 大模型语义引导」的
混合推理路径搜索框架。
"""
from __future__ import annotations

import heapq
import itertools
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .features import DEFAULT_WEIGHTS, linear_score, path_features
from .kg import KnowledgeGraph, Triple
from .semantic import Guidance


@dataclass
class PathCandidate:
    edges: List[Triple]
    score: float
    nodes: int
    searcher: str

    def tail(self) -> Optional[str]:
        return self.edges[-1].t if self.edges else None

    def rel_path(self) -> List[str]:
        return [e.r for e in self.edges]


@dataclass
class SearchConfig:
    searcher: str = "astar"          # astar | mcts
    use_semantic: bool = True
    weights: Tuple[float, ...] = DEFAULT_WEIGHTS
    max_nodes: int = 260
    beam: int = 8
    heuristic_weight: float = 1.0
    seed: int = 20261223


def _step_priors(guidance: Guidance, clues: Sequence[str], hops: int,
                 use_semantic: bool) -> List[Dict[str, float]]:
    if not use_semantic:
        return [{r: 1.0 / len(guidance.step_prior(clues, 0)) for r in
                 guidance.step_prior(clues, 0)} for _ in range(hops)]
    return [guidance.step_prior(clues, d) for d in range(hops)]


def astar(g: KnowledgeGraph, clues: Sequence[str], head: str, hops: int,
          guidance: Guidance, cfg: SearchConfig) -> List[PathCandidate]:
    """束式 A*：f = g + w*h，g 含逐步语义代价，h 用剩余跳数的最优先验估计。"""
    priors = _step_priors(guidance, clues, hops, cfg.use_semantic)
    h_remaining = [sum(1.0 - 0.85 * max(priors[d].values()) for d in range(k, hops))
                   for k in range(hops + 1)]
    counter = itertools.count()
    start: Tuple[Triple, ...] = ()
    heap: List[Tuple[float, int, str, int, Tuple[Triple, ...], float]] = [
        (cfg.heuristic_weight * h_remaining[0], next(counter), head, 0, start, 0.0)]
    visited = set()
    found: List[Tuple[float, Tuple[Triple, ...]]] = []
    nodes = 0
    while heap and nodes < cfg.max_nodes:
        f, _, cur, depth, edges, gcost = heapq.heappop(heap)
        nodes += 1
        key = (cur, depth, tuple(e.as_tuple() for e in edges))
        if key in visited:
            continue
        visited.add(key)
        if depth >= hops:
            found.append((f, edges))
            if len(found) >= cfg.beam * 3:
                break
            continue
        used = {head, *(e.t for e in edges)}
        for e in g.out(cur):
            if e.t in used:            # 禁止环，保持路径简洁
                continue
            rel = priors[depth].get(e.r, 0.0) if cfg.use_semantic else 0.0
            ng = gcost + 1.0 - 0.85 * rel
            # 语义连贯性前瞻：无法沿「下一步语义意图」继续的分支代价更高
            if cfg.use_semantic and depth + 1 < hops:
                pr = priors[depth + 1]
                want = max(pr, key=pr.get)
                if not any(x.r == want for x in g.out(e.t)):
                    ng += 0.35
            nf = ng + cfg.heuristic_weight * h_remaining[depth + 1]
            heapq.heappush(heap, (nf, next(counter), e.t, depth + 1, edges + (e,), ng))
    found.sort(key=lambda x: x[0])
    out = []
    for _, edges in found[:cfg.beam]:
        feats = path_features(g, clues, list(edges), guidance, hops)
        out.append(PathCandidate(list(edges), linear_score(feats, cfg.weights), nodes, "A*"))
    return out


class _Node:
    __slots__ = ("entity", "depth", "parent", "edge", "p", "n", "w", "children")

    def __init__(self, entity: str, depth: int, parent=None, edge=None, p: float = 0.0):
        self.entity, self.depth = entity, depth
        self.parent, self.edge, self.p = parent, edge, p
        self.n, self.w = 0, 0.0
        self.children: Dict[Tuple[str, str, str], "_Node"] = {}

    def q(self) -> float:
        return self.w / self.n if self.n else 0.0


def _rollout_reward(g: KnowledgeGraph, clues: Sequence[str], node: "_Node", hops: int,
                    guidance: Guidance, cfg: SearchConfig,
                    priors: List[Dict[str, float]], rng: random.Random) -> float:
    """轻量 rollout：按逐步语义先验贪心走完剩余跳数，返回归一化路径质量。"""
    cur, depth = node.entity, node.depth
    used = set()
    p = node
    while p.parent is not None:
        used.add(p.entity)
        p = p.parent
    used.add(node.entity)
    rels, conflicts = [], 0
    while depth < hops:
        edges = [e for e in g.out(cur) if e.t not in used]
        if not edges:
            break
        if cfg.use_semantic:
            pr = priors[depth]
            edges.sort(key=lambda e: pr.get(e.r, 0.0) + rng.random() * 0.02, reverse=True)
            e = edges[0]
        else:
            e = rng.choice(edges)
        rels.append(guidance.step_relevance(clues, depth, e.r) if cfg.use_semantic else 0.0)
        conflicts += len(g.out(e.h, e.r)) - 1
        used.add(e.t)
        cur, depth = e.t, depth + 1
    if not rels:
        return 0.0
    sem = sum(rels) / len(rels)
    return max(0.0, min(1.0, sem - 0.05 * conflicts / len(rels)))


def _backtrack(node: "_Node") -> List[Triple]:
    edges: List[Triple] = []
    p = node
    while p.parent is not None:
        edges.append(p.edge)
        p = p.parent
    edges.reverse()
    return edges


def mcts(g: KnowledgeGraph, clues: Sequence[str], head: str, hops: int,
         guidance: Guidance, cfg: SearchConfig) -> List[PathCandidate]:
    """PUCT 蒙特卡洛树搜索：逐步语义先验作为动作先验 P，rollout 回报作为价值。"""
    rng = random.Random(cfg.seed)
    root = _Node(head, 0)
    priors = _step_priors(guidance, clues, hops, cfg.use_semantic)
    for _ in range(cfg.max_nodes):
        node = root
        # selection
        while node.children and node.depth < hops:
            u = math.sqrt(math.log(node.n + 1) + 1e-6)
            best, best_v = None, -1e9
            for child in node.children.values():
                v = child.q() + 1.4 * child.p * u / (1 + child.n)
                if v > best_v:
                    best, best_v = child, v
            node = best
        # expansion
        if node.depth < hops and not node.children:
            used = set()
            p = node
            while p.parent is not None:
                used.add(p.entity)
                p = p.parent
            used.add(node.entity)
            edges = [e for e in g.out(node.entity) if e.t not in used]
            if edges:
                ps = [(priors[node.depth].get(e.r, 0.0) if cfg.use_semantic else 1.0) + 0.05
                      for e in edges]
                s = sum(ps)
                for e, pv in zip(edges, ps):
                    node.children[e.as_tuple()] = _Node(e.t, node.depth + 1, node, e, pv / s)
                node = max(node.children.values(), key=lambda c: c.p)
        reward = _rollout_reward(g, clues, node, hops, guidance, cfg, priors, rng)
        p: Optional[_Node] = node
        while p is not None:
            p.n += 1
            p.w += reward
            p = p.parent
    leaves: List[_Node] = []
    stack = [root]
    while stack:
        n = stack.pop()
        if n.depth == hops and n.n > 0:
            leaves.append(n)
        stack.extend(n.children.values())
    leaves.sort(key=lambda n: (n.n, n.q()), reverse=True)
    out = []
    for n in leaves[:cfg.beam]:
        edges = _backtrack(n)
        feats = path_features(g, clues, edges, guidance, hops)
        out.append(PathCandidate(edges, linear_score(feats, cfg.weights), cfg.max_nodes, "MCTS"))
    return out


def search_paths(g: KnowledgeGraph, query: Dict[str, object], guidance: Guidance,
                 cfg: SearchConfig) -> Tuple[List[PathCandidate], int]:
    head, hops = str(query["head"]), int(query["hops"])
    clues = list(query.get("clues", []))
    if cfg.searcher == "mcts":
        cands = mcts(g, clues, head, hops, guidance, cfg)
    else:
        cands = astar(g, clues, head, hops, guidance, cfg)
    return cands, (cands[0].nodes if cands else 0)
