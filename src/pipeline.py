# -*- coding: utf-8 -*-
"""混合推理路径搜索管线的统一封装。

搜索（A*/MCTS）→ 路径特征与打分 → 小样本校准置信度 → 对比式检索证据校验
→ 风险决策（作答 / 弃答，即幻觉拦截）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .features import (DEFAULT_WEIGHTS, contrastive_evidence, feature_vector,
                       linear_score, path_features)
from .kg import KnowledgeGraph, Query
from .optimize import FewShotCalibrator, genetic_optimize, sigmoid
from .search import PathCandidate, SearchConfig, search_paths
from .semantic import Guidance, build_guidance


@dataclass
class ReasonerConfig:
    use_semantic: bool = True
    use_ga: bool = False
    use_calibration: bool = True
    use_contrastive: bool = True
    searcher: str = "astar"
    max_nodes: int = 260
    beam: int = 8
    weights: Tuple[float, ...] = DEFAULT_WEIGHTS
    gamma: float = 0.30
    tau: float = 0.35
    k_shot: int = 6
    guidance_kind: str = "offline"
    seed: int = 20261223


class HybridReasoner:
    def __init__(self, graph: KnowledgeGraph, cfg: Optional[ReasonerConfig] = None) -> None:
        self.graph = graph
        self.cfg = cfg or ReasonerConfig()
        self.guidance: Guidance = build_guidance(
            self.cfg.guidance_kind if self.cfg.use_semantic else "none")
        self.calibrator = FewShotCalibrator(seed=self.cfg.seed)
        self.ga_history: List[float] = []
        self.calibration_samples = 0

    # ------------------------------------------------------------------ 训练/校准
    def _search_cfg(self, weights: Optional[Tuple[float, ...]] = None) -> SearchConfig:
        c = self.cfg
        return SearchConfig(searcher=c.searcher, use_semantic=c.use_semantic,
                            weights=weights or c.weights, max_nodes=c.max_nodes,
                            beam=c.beam, seed=c.seed)

    def _candidates(self, query: Dict[str, object],
                    weights: Optional[Tuple[float, ...]] = None
                    ) -> Tuple[List[Tuple[PathCandidate, Dict[str, float], float]], int]:
        cands, nodes = search_paths(self.graph, query, self.guidance, self._search_cfg(weights))
        clues = list(query.get("clues", []))
        scored = []
        edge_lists = [c.edges for c in cands]
        for i, c in enumerate(cands):
            alts = [e for j, e in enumerate(edge_lists) if j != i][:3]
            feats = path_features(self.graph, clues, c.edges, self.guidance,
                                  int(query["hops"]), alts)
            score = linear_score(feats, weights or self.cfg.weights)
            scored.append((c, feats, score))
        scored.sort(key=lambda x: x[2], reverse=True)
        return scored, nodes

    def _confidence(self, feats: Dict[str, float], score: float) -> float:
        if self.cfg.use_calibration and self.calibrator.fitted:
            return self.calibrator.predict(feats, score)
        return sigmoid(8.0 * (score - 0.5))

    def fit(self, train_queries: List[Query], val_queries: List[Query]) -> "HybridReasoner":
        """小样本（k-shot）条件下完成遗传算法权重优化与特征校准。"""
        k = self.cfg.k_shot
        # 1) 遗传算法：适应度只在 k 个验证样本上计算
        if self.cfg.use_ga:
            val = val_queries[:k]

            def fitness(ind: Tuple[float, ...]) -> float:
                """6 维染色体：5 个路径打分权重 + 1 个风险决策阈值参数。"""
                w = tuple(max(1e-6, x) for x in ind[:5])
                s = sum(w)
                w = tuple(x / s for x in w)
                gamma = 0.20 + 0.40 * ind[5]
                hits = hall = abst = 0.0
                for q in val:
                    scored, _ = self._candidates(q.public(), w)
                    if not scored:
                        abst += 1
                        continue
                    cand, feats, score = scored[0]
                    conf = self._confidence(feats, score)
                    blocked = False
                    if self.cfg.use_contrastive:
                        ev = contrastive_evidence(
                            self.graph, q.clues, cand.edges, self.guidance,
                            [c.edges for c, _, _ in scored[1:4]])
                        blocked = ev["contrast"] < gamma
                    if (self.cfg.use_calibration or self.cfg.use_contrastive) and conf < self.cfg.tau:
                        blocked = True
                    if blocked:
                        abst += 1
                    elif cand.tail() == q.answer:
                        hits += 1
                    else:
                        hall += 1
                # 风险厌恶型适应度：幻觉惩罚显著高于弃答惩罚
                return (hits - 2.0 * hall - 0.1 * abst) / max(1, len(val))

            best, self.ga_history = genetic_optimize(
                fitness, dim=6, pop_size=12, generations=6,
                seed=self.cfg.seed,
                base=(*self.cfg.weights, 0.25))
            w = tuple(max(1e-6, x) for x in best[:5])
            s = sum(w)
            self.cfg.weights = tuple(x / s for x in w)
            self.cfg.gamma = (0.20 + 0.40 * best[5]) if self.cfg.use_contrastive else self.cfg.gamma
        # 2) 小样本特征校准：只用 k 个训练标注样本构造正负路径对
        if self.cfg.use_calibration:
            samples: List[Tuple[List[float], int]] = []
            for q in train_queries[:k]:
                scored, _ = self._candidates(q.public())
                for c, feats, score in scored[:3]:
                    samples.append((feature_vector(feats) + [score],
                                    int(c.tail() == q.answer)))
            if samples:
                self.calibrator.fit(samples)
                self.cfg.tau = self.calibrator.threshold
                self.calibration_samples = len(samples)
        return self

    # ------------------------------------------------------------------ 推理
    def reason(self, query: Dict[str, object]) -> Dict[str, object]:
        scored, nodes = self._candidates(query)
        if not scored:
            return {"qid": query.get("qid", ""), "answer_id": None, "answer": None,
                    "abstained": True, "confidence": 0.0, "score": 0.0,
                    "path": [], "path_text": "", "nodes": nodes,
                    "searcher": self.cfg.searcher, "abstain_reason": "搜索未找到完整路径",
                    "contrast": 0.0, "conflicts": 0, "candidates": []}
        cand, feats, score = scored[0]
        conf = self._confidence(feats, score)
        ev = contrastive_evidence(self.graph, list(query.get("clues", [])),
                                  cand.edges, self.guidance,
                                  [c.edges for c, _, _ in scored[1:4]])
        abstain = False
        reason_code = ""
        if self.cfg.use_contrastive and ev["contrast"] < self.cfg.gamma:
            abstain, reason_code = True, "对比式检索发现证据冲突（存在同等合理的替代答案）"
        # 置信度阈值属于安全决策模块：仅在启用校准或对比检索时生效
        if (self.cfg.use_calibration or self.cfg.use_contrastive) and conf < self.cfg.tau:
            abstain, reason_code = True, "校准置信度低于风险阈值"
        path = [{"h": e.h, "r": e.r, "t": e.t,
                 "hn": self.graph.name(e.h), "rn": self.graph.phrase(e.r),
                 "tn": self.graph.name(e.t)} for e in cand.edges]
        path_text = " → ".join([self.graph.name(cand.edges[0].h)] +
                              [f"{self.graph.phrase(e.r)} → {self.graph.name(e.t)}"
                               for e in cand.edges]) if cand.edges else ""
        tail = cand.tail()
        return {
            "qid": query.get("qid", ""),
            "answer_id": None if abstain else tail,
            "answer": None if abstain else self.graph.name(tail or ""),
            "abstained": abstain,
            "abstain_reason": reason_code,
            "confidence": round(conf, 4),
            "score": round(score, 4),
            "features": {k: round(v, 4) for k, v in feats.items()},
            "path": path,
            "path_text": path_text,
            "positive": round(ev["positive"], 4),
            "negative": round(ev["negative"], 4),
            "contrast": round(ev["contrast"], 4),
            "conflicts": int(ev["conflicts"]),
            "alternatives": int(ev["alternatives"]),
            "nodes": nodes,
            "searcher": "MCTS" if self.cfg.searcher == "mcts" else "A*",
            "candidates": [{"answer": self.graph.name(c.tail() or ""),
                            "score": round(s, 4)} for c, _, s in scored[:3]],
        }
