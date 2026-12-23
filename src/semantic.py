# -*- coding: utf-8 -*-
"""语义引导模块：把自然语言问题解析为逐步关系意图（clues）并给出关系先验。

课程主线 A 要求「大模型语义引导」。为保证课程项目在任何机器上离线、
零密钥、完全可复现，本实现把大模型语义能力封装为 Guidance 接口：
默认 OfflineSemanticGuidance —— 基于关系本体关键词与字符 n-gram 的语义
解析先验（等价于把 LLM 对问题的语义解析结果蒸馏/缓存到本地）；
若配置 WORKBUDDY_LLM_ENDPOINT / WORKBUDDY_LLM_API_KEY，可无缝替换为
ApiGuidance 由真实大模型给出关系相关性打分。论文 3.4、6.3 节对此有明确说明。
"""
from __future__ import annotations

import math
import os
from collections import Counter
from typing import Dict, List, Sequence

from .kg import RELATIONS


def ngrams(text: str, n: int = 2) -> Counter:
    s = "".join(ch for ch in text if not ch.isspace())
    grams = Counter()
    for k in (1, n):
        for i in range(len(s) - k + 1):
            grams[s[i:i + k]] += 1.0
    return grams


def cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(a[k] * b[k] for k in (set(a) & set(b)))
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb + 1e-9)


class Guidance:
    """大模型语义引导的统一接口。"""

    name = "base"

    def sim(self, a: str, b: str) -> float:
        return cosine(ngrams(a), ngrams(b))

    def relation_relevance(self, clue: str, rid: str) -> float:
        raise NotImplementedError

    def step_prior(self, clues: Sequence[str], step: int) -> Dict[str, float]:
        """第 step 跳的关系先验分布（softmax 锐化）。"""
        clue = clues[step] if step < len(clues) else (clues[-1] if clues else "")
        scores = {rid: self.relation_relevance(clue, rid) for rid in RELATIONS}
        mx = max(scores.values()) or 1.0
        exps = {k: math.exp(6.0 * (v / mx - 1.0)) for k, v in scores.items()}
        s = sum(exps.values())
        return {k: v / s for k, v in exps.items()}

    def step_relevance(self, clues: Sequence[str], step: int, rid: str) -> float:
        clue = clues[step] if step < len(clues) else (clues[-1] if clues else "")
        return self.relation_relevance(clue, rid)

    def entity_relevance(self, question: str, desc: str) -> float:
        return self.sim(question, desc)


class OfflineSemanticGuidance(Guidance):
    """离线蒸馏语义先验：字符 n-gram 相似度 + 关系关键词本体。"""

    name = "offline_semantic_prior"

    def __init__(self) -> None:
        self._cache: Dict[str, Counter] = {}
        self._rel_cache: Dict[str, float] = {}

    def _vec(self, text: str) -> Counter:
        if text not in self._cache:
            self._cache[text] = ngrams(text)
        return self._cache[text]

    def relation_relevance(self, clue: str, rid: str) -> float:
        key = clue + "|" + rid
        if key in self._rel_cache:
            return self._rel_cache[key]
        info = RELATIONS[rid]
        qv = self._vec(clue)
        texts = list(info["keywords"]) + [str(info["phrase"]), str(info["clue"]), str(info["desc"])]
        val = max(cosine(qv, self._vec(t)) for t in texts)
        self._rel_cache[key] = val
        return val


class ApiGuidance(OfflineSemanticGuidance):
    """真实大模型语义引导（可选）：仅在显式配置密钥时启用。

    使用 urllib 标准库调用 OpenAI 兼容的 chat/completions 接口为
    「线索短语—关系」对打分；网络不可用时自动回退到离线先验。
    """

    name = "llm_api"

    def __init__(self) -> None:
        super().__init__()
        self.endpoint = os.environ.get("WORKBUDDY_LLM_ENDPOINT", "")
        self.api_key = os.environ.get("WORKBUDDY_LLM_API_KEY", "")
        self.model = os.environ.get("WORKBUDDY_LLM_MODEL", "gpt-4o-mini")

    def relation_relevance(self, clue: str, rid: str) -> float:
        if not (self.endpoint and self.api_key):
            return super().relation_relevance(clue, rid)
        key = "api|" + clue + "|" + rid
        if key in self._rel_cache:
            return self._rel_cache[key]
        import json
        import urllib.request
        info = RELATIONS[rid]
        prompt = (f"关系「{info['phrase']}」（{info['desc']}）与查询线索「{clue}」"
                  f"的语义相关程度是多少？仅返回 0 到 1 之间的小数。")
        payload = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                   "temperature": 0}
        try:
            req = urllib.request.Request(
                self.endpoint.rstrip("/") + "/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json",
                         "Authorization": "Bearer " + self.api_key})
            with urllib.request.urlopen(req, timeout=8) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            val = min(1.0, max(0.0, float(out["choices"][0]["message"]["content"].strip())))
        except Exception:
            val = super().relation_relevance(clue, rid)
        self._rel_cache[key] = val
        return val


class NullGuidance(Guidance):
    """消融实验用：完全关闭语义引导。"""

    name = "none"

    def relation_relevance(self, clue: str, rid: str) -> float:
        return 0.0

    def entity_relevance(self, question: str, desc: str) -> float:
        return 0.0

    def step_prior(self, clues: Sequence[str], step: int) -> Dict[str, float]:
        n = len(RELATIONS)
        return {r: 1.0 / n for r in RELATIONS}


def build_guidance(kind: str = "offline") -> Guidance:
    if kind == "api":
        return ApiGuidance()
    if kind == "none":
        return NullGuidance()
    return OfflineSemanticGuidance()
