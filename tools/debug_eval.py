# -*- coding: utf-8 -*-
"""开发期诊断脚本：检查候选路径、特征、校准器与决策阈值。"""
from __future__ import annotations
import sys
sys.stdout.reconfigure(encoding="utf-8")
from src.features import feature_vector
from src.kg import load_dataset
from src.pipeline import HybridReasoner, ReasonerConfig

ds = load_dataset()
sp = ds.split()
train, val, test = sp["train"], sp["val"], sp["test"]
cfg = ReasonerConfig(use_semantic=True, use_ga=False, use_calibration=True,
                     use_contrastive=True)
r = HybridReasoner(ds.graph, cfg)
samples = []
for q in train[:6]:
    scored, _ = r._candidates(q.public())
    for c, feats, score in scored[:3]:
        samples.append((feature_vector(feats) + [score], int(c.tail() == q.answer)))
print("samples", len(samples), "pos", sum(y for _, y in samples))
for x, y in samples[:18]:
    print("  y=", y, [round(v, 3) for v in x])
r.fit(train, val)
print("tau", r.cfg.tau, "calib.w", [round(v, 3) for v in r.calibrator.w],
      "b", round(r.calibrator.b, 3))
print("--- test queries (conf / score / contrast / correct) ---")
for q in test[:20]:
    out = r.reason(q.public())
    scored, _ = r._candidates(q.public())
    tops = [(scored[i][0].tail() == q.answer, round(scored[i][2], 3)) for i in range(min(3, len(scored)))]
    print(q.qid, "h", q.hops, "n", q.noise,
          "conf", out["confidence"], "score", out["score"],
          "ctr", out["contrast"], "cf", out["conflicts"],
          "abst", out["abstained"], "ok", out["answer_id"] == q.answer,
          "tops", tops, "feats", out["features"])
