# -*- coding: utf-8 -*-
"""遗传算法权重优化与小样本特征校准。

对应主线 A 中的「遗传算法优化」与「小样本特征校准」：
  * genetic_optimize：实数编码（归一化权重向量），锦标赛选择、算术交叉、
    高斯变异、精英保留，适应度只在 k 个标注样本上计算（小样本设定）；
  * FewShotCalibrator：k-shot 逻辑回归（Platt/温度缩放一族）+ 阈值网格搜索，
    把路径打分映射为可用于风险决策的校准置信度。
"""
from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Sequence, Tuple


def _normalize(v: Sequence[float]) -> Tuple[float, ...]:
    vals = [max(1e-6, float(x)) for x in v]
    s = sum(vals)
    return tuple(x / s for x in vals)


def genetic_optimize(fitness: Callable[[Tuple[float, ...]], float], dim: int = 5,
                     pop_size: int = 12, generations: int = 6,
                     seed: int = 20261223, base: Sequence[float] = None
                     ) -> Tuple[Tuple[float, ...], List[float]]:
    """返回 (最优权重, 每代最优适应度)。"""
    rng = random.Random(seed)
    base = _normalize(base or [1.0] * dim)
    pop: List[Tuple[float, ...]] = [_normalize([rng.random() for _ in range(dim)])
                                    for _ in range(pop_size)]
    pop[-1] = base  # 默认权重作为对照个体参与选择
    history: List[float] = []
    best, best_fit = base, -1e9
    for _ in range(generations):
        scored = [(ind, fitness(ind)) for ind in pop]
        scored.sort(key=lambda x: x[1], reverse=True)
        history.append(scored[0][1])
        if scored[0][1] > best_fit:
            best, best_fit = scored[0]
        elites = [ind for ind, _ in scored[:max(2, pop_size // 4)]]
        nxt = list(elites)
        while len(nxt) < pop_size:
            def tournament() -> Tuple[float, ...]:
                c = rng.sample(scored, min(3, len(scored)))
                return max(c, key=lambda x: x[1])[0]
            a, b = tournament(), tournament()
            alpha = rng.random()
            child = [alpha * x + (1 - alpha) * y for x, y in zip(a, b)]
            if rng.random() < 0.6:
                i = rng.randrange(dim)
                child[i] = max(1e-6, child[i] + rng.gauss(0, 0.18))
            nxt.append(_normalize(child))
        pop = nxt
    return best, history


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-min(40.0, z)))
    e = math.exp(max(-40.0, z))
    return e / (1.0 + e)


class FewShotCalibrator:
    """k-shot 逻辑回归校准器：特征向量 -> 置信度 + 风险阈值。"""

    def __init__(self, lr: float = 0.35, epochs: int = 220, l2: float = 0.02,
                 seed: int = 20261223) -> None:
        self.lr, self.epochs, self.l2, self.seed = lr, epochs, l2, seed
        self.w: List[float] = []
        self.b: float = 0.0
        self.threshold: float = 0.5
        self.fitted = False

    def fit(self, samples: List[Tuple[List[float], int]]) -> "FewShotCalibrator":
        """samples: (特征向量, 是否正确路径)。"""
        if not samples:
            self.fitted = True
            return self
        dim = len(samples[0][0])
        self.w = [0.0] * dim
        self.b = 0.0
        # 类别不平衡时给正样本加权
        npos = sum(1 for _, y in samples if y == 1)
        wpos = max(1.0, (len(samples) - npos) / max(1, npos))
        for _ in range(self.epochs):
            gw = [0.0] * dim
            gb = 0.0
            for x, y in samples:
                p = sigmoid(sum(a * b for a, b in zip(self.w, x)) + self.b)
                wgt = wpos if y == 1 else 1.0
                err = wgt * (p - y)
                for j in range(dim):
                    gw[j] += err * x[j]
                gb += err
            n = len(samples)
            for j in range(dim):
                self.w[j] -= self.lr * (gw[j] / n + self.l2 * self.w[j])
            self.b -= self.lr * gb / n
        # 阈值：最大化 命中 - 1.5*幻觉 的安全效用
        best_t, best_u = 0.5, -1e9
        for i in range(1, 20):
            t = i / 20.0
            if t > 0.70:
                continue
            hits = sum(1 for x, y in samples if y == 1 and self.predict_vec(x) >= t)
            hall = sum(1 for x, y in samples if y == 0 and self.predict_vec(x) >= t)
            accepted = hits + hall
            if accepted < 0.35 * len(samples):   # 禁止退化为「一律弃答」
                continue
            u = hits - 1.5 * hall
            if u > best_u:
                best_t, best_u = t, u
        self.threshold = best_t
        self.fitted = True
        return self

    def predict_vec(self, x: List[float]) -> float:
        if not self.w:
            return 0.5
        return sigmoid(sum(a * b for a, b in zip(self.w, x)) + self.b)

    def predict(self, feats: Dict[str, float], score: float) -> float:
        from .features import feature_vector
        return self.predict_vec(feature_vector(feats) + [score])
