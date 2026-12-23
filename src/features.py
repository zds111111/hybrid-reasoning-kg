# -*- coding: utf-8 -*-
"""路径特征工程与对比式检索证据。

一条候选推理路径被表示为 5 维特征向量：
  sem      逐步语义引导对齐度（大模型语义先验 / 离线蒸馏缓存）
  rel      关系全局频率先验
  pop      冷门度（抑制高频枢纽实体带来的虚假路径）
  evidence 支持证据确定性 + 路径连贯性
  contrast 对比式检索增强分数（正例证据 - 强竞争反例证据）
线性打分后再由小样本校准器映射为可信置信度。
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Sequence, Tuple

from .kg import KnowledgeGraph, RELATIONS, Triple
from .semantic import Guidance

FEATURE_KEYS = ("sem", "rel", "pop", "evidence", "contrast")
DEFAULT_WEIGHTS = (0.42, 0.08, 0.10, 0.12, 0.28)

_PRIOR_CACHE: Dict[int, Tuple[int, Dict[str, float]]] = {}


def _rel_frequency_prior(g: KnowledgeGraph) -> Dict[str, float]:
    key = id(g)
    cached = _PRIOR_CACHE.get(key)
    if cached and cached[0] == len(g.edges):
        return cached[1]
    c = Counter(e.r for e in g.edges)
    if not c:
        result = {r: 0.5 for r in RELATIONS}
    else:
        mx = max(c.values())
        result = {r: 1.0 - 0.6 * (c.get(r, 0) / mx) for r in RELATIONS}
    _PRIOR_CACHE[key] = (len(g.edges), result)
    return result


def _best_relation(guidance: Guidance, clues: Sequence[str], step: int) -> str:
    pr = guidance.step_prior(clues, step)
    return max(pr, key=pr.get)


def contrastive_evidence(g: KnowledgeGraph, clues: Sequence[str], edges: List[Triple],
                         guidance: Guidance,
                         alternatives: Sequence[List[Triple]] = ()) -> Dict[str, float]:
    """对比式检索：检索支持证据链与「最似是而非的竞争证据链」并做对比打分。

    alternatives 为搜索器返回的其它候选路径；竞争强度取「局部替代边」与
    「替代路径」两者中与问题线索对齐度最高者，体现对比解码/对比式 RAG 思想。
    """
    if not edges:
        return {"positive": 0.0, "negative": 0.0, "contrast": 0.0,
                "conflicts": 0.0, "alternatives": 0.0, "coherence": 0.0}
    pos = [guidance.step_relevance(clues, i, e.r) for i, e in enumerate(edges)]
    neg_scores: List[float] = []
    conflicts = 0
    for i, e in enumerate(edges):
        for alt in g.out(e.h):
            if alt.t == e.t:
                continue
            neg_scores.append(guidance.step_relevance(clues, i, alt.r))
            if alt.r == e.r:
                conflicts += 1
    pos_mean = sum(pos) / len(pos)
    neg_max = max(neg_scores) if neg_scores else 0.0
    neg_mean = (sum(neg_scores) / len(neg_scores)) if neg_scores else 0.0
    alt_scores = [sum(guidance.step_relevance(clues, i, e.r)
                      for i, e in enumerate(alt)) / max(1, len(alt))
                  for alt in alternatives if alt]
    alt_best = max(alt_scores) if alt_scores else 0.0
    neg_peak = max(neg_max, alt_best)
    contrast = pos_mean - 0.75 * neg_peak - 0.25 * neg_mean
    # 路径连贯性：中间节点能否沿「下一步语义意图」继续推进
    coh = []
    for i in range(len(edges) - 1):
        want = _best_relation(guidance, clues, i + 1)
        coh.append(1.0 if any(x.r == want for x in g.out(edges[i].t)) else 0.0)
    coherence = sum(coh) / len(coh) if coh else 1.0
    return {"positive": pos_mean, "negative": neg_max, "contrast": contrast,
            "conflicts": float(conflicts), "alternatives": float(len(neg_scores)),
            "coherence": coherence}


def path_features(g: KnowledgeGraph, clues: Sequence[str], edges: List[Triple],
                  guidance: Guidance, hops: int,
                  alternatives: Sequence[List[Triple]] = ()) -> Dict[str, float]:
    if not edges:
        return {k: 0.0 for k in FEATURE_KEYS}
    rel_prior = _rel_frequency_prior(g)
    sem = sum(guidance.step_relevance(clues, i, e.r) for i, e in enumerate(edges)) / len(edges)
    tail = g.entities.get(edges[-1].t)
    if tail:
        sem = 0.9 * sem + 0.1 * guidance.entity_relevance("".join(clues), tail.desc)
    rel = sum(rel_prior.get(e.r, 0.5) for e in edges) / len(edges)
    deg = [g.degree(e.h) for e in edges] + [g.degree(edges[-1].t)]
    pop = 1.0 - min(1.0, math.log1p(sum(deg) / len(deg)) / math.log1p(30.0))
    ev = contrastive_evidence(g, clues, edges, guidance, alternatives)
    evidence = 0.5 / (1.0 + ev["conflicts"]) + 0.5 * ev["coherence"]
    contrast = max(0.0, min(1.0, 0.5 + 0.5 * ev["contrast"]))
    length_pen = 1.0 - min(1.0, abs(len(edges) - hops) / max(1, hops))
    return {"sem": float(sem * length_pen), "rel": float(rel), "pop": float(pop),
            "evidence": float(evidence), "contrast": float(contrast)}


def feature_vector(feats: Dict[str, float]) -> List[float]:
    return [feats.get(k, 0.0) for k in FEATURE_KEYS]


def linear_score(feats: Dict[str, float], weights) -> float:
    return sum(f * w for f, w in zip(feature_vector(feats), weights))
