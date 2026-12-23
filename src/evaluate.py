# -*- coding: utf-8 -*-
"""对比实验、消融实验与敏感性分析（一键复现全部论文数字）。

用法：
    python -m src.evaluate            # 完整实验
    python -m src.evaluate --quick    # 快速冒烟测试
输出：data/dataset.json、results/results.json、results/tables/*.csv、figures/*.png
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

from .features import DEFAULT_WEIGHTS
from .figures import grouped_bars, lines_chart
from .kg import build_dataset, reachable, save_dataset
from .pipeline import HybridReasoner, ReasonerConfig

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE = dict(use_semantic=False, use_ga=False, use_calibration=False,
            use_contrastive=False, searcher="astar")

MAIN: List[Tuple[str, str, Dict]] = [
    ("S0_Baseline", "S0 A* 基线（无语义/优化/校准/对比）", {}),
    ("S1_Semantic", "S1 + 语义引导", {"use_semantic": True}),
    ("S2_GA", "S2 + 遗传算法优化", {"use_semantic": True, "use_ga": True}),
    ("S3_Calibration", "S3 + 小样本特征校准",
     {"use_semantic": True, "use_ga": True, "use_calibration": True}),
    ("S4_Full", "S4 + 对比式检索增强（完整系统）",
     {"use_semantic": True, "use_ga": True, "use_calibration": True,
      "use_contrastive": True}),
    ("S5_Full_MCTS", "S5 完整系统（MCTS 搜索器）",
     {"use_semantic": True, "use_ga": True, "use_calibration": True,
      "use_contrastive": True, "searcher": "mcts"}),
]

ABLATION: List[Tuple[str, str, Dict]] = [
    ("Full", "完整系统", dict(MAIN[4][2])),
    ("wo_contrastive", "去掉对比式检索增强", {**MAIN[4][2], "use_contrastive": False}),
    ("wo_calibration", "去掉小样本特征校准", {**MAIN[4][2], "use_calibration": False}),
    ("wo_ga", "去掉遗传算法优化", {**MAIN[3][2], "use_ga": False,
                                "use_calibration": True, "use_contrastive": True}),
    ("wo_semantic", "去掉语义引导", {**MAIN[4][2], "use_semantic": False}),
]

METRIC_KEYS = ["hits@1", "mrr@3", "answer_precision", "hallucination",
               "abstention", "safe_utility", "avg_nodes", "avg_ms"]

_GA_CACHE: Dict[Tuple, Tuple[Tuple[float, ...], List[float]]] = {}


def build_reasoner(ds, train, val, overrides: Dict, k_shot: int = 6) -> HybridReasoner:
    cfgd = dict(BASE)
    cfgd.update(overrides)
    cfgd["k_shot"] = k_shot
    if cfgd.get("use_ga"):
        key = (bool(cfgd["use_semantic"]), cfgd["searcher"], k_shot,
               bool(cfgd["use_contrastive"]), bool(cfgd["use_calibration"]))
        if key in _GA_CACHE:
            cfgd["weights"], hist, cfgd["gamma"] = _GA_CACHE[key]
            cfgd["use_ga"] = False
            r = HybridReasoner(ds.graph, ReasonerConfig(**cfgd))
            r.fit(train, val)
            r.ga_history = hist
            return r
        r = HybridReasoner(ds.graph, ReasonerConfig(**cfgd))
        r.fit(train, val)
        _GA_CACHE[key] = (r.cfg.weights, r.ga_history, r.cfg.gamma)
        return r
    r = HybridReasoner(ds.graph, ReasonerConfig(**cfgd))
    r.fit(train, val)
    return r


def evaluate(reasoner: HybridReasoner, ds, queries: List) -> Tuple[Dict[str, float], List[Dict]]:
    hits = hall = abst = 0
    mrr = nodes = 0.0
    t0 = time.perf_counter()
    records: List[Dict] = []
    for q in queries:
        r = reasoner.reason(q.public())
        hit = 0
        if r["abstained"]:
            abst += 1
        elif r["answer_id"] == q.answer:
            hits += 1
            hit = 1
        else:
            hall += 1
        gold_name = ds.graph.name(q.answer)
        rank = next((i + 1 for i, c in enumerate(r["candidates"])
                     if c["answer"] == gold_name), 0)
        rr = 1.0 / rank if rank else 0.0
        mrr += rr
        nodes += r["nodes"]
        records.append({"qid": q.qid, "hops": q.hops, "noise": q.noise,
                        "hit": hit, "halluc": 1 if (not r["abstained"] and not hit) else 0,
                        "abstain": 1 if r["abstained"] else 0, "rr": rr,
                        "nodes": r["nodes"], "confidence": r["confidence"]})
    elapsed = (time.perf_counter() - t0) * 1000.0
    n = max(1, len(queries))
    metrics = {
        "hits@1": hits / n,
        "mrr@3": mrr / n,
        "answer_precision": hits / max(1, hits + hall),
        "hallucination": hall / n,
        "abstention": abst / n,
        "safe_utility": (hits - 1.5 * hall) / n,
        "avg_nodes": nodes / n,
        "avg_ms": elapsed / n,
        "n": n,
    }
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}, records


def aggregate(records: List[Dict]) -> Dict[str, float]:
    n = max(1, len(records))
    hits = sum(r["hit"] for r in records)
    hall = sum(r["halluc"] for r in records)
    return {"hits@1": round(hits / n, 4),
            "mrr@3": round(sum(r["rr"] for r in records) / n, 4),
            "answer_precision": round(hits / max(1, hits + hall), 4),
            "hallucination": round(hall / n, 4),
            "abstention": round(sum(r["abstain"] for r in records) / n, 4),
            "safe_utility": round((hits - 1.5 * hall) / n, 4),
            "avg_nodes": round(sum(r["nodes"] for r in records) / n, 1),
            "n": n}


def write_csv(path: str, header: List[str], rows: List[List]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    t_start = time.perf_counter()

    print("[1/5] building dataset ...")
    ds = build_dataset(seed=args.seed)
    save_dataset(ds)
    split = ds.split()
    train, val = split["train"], split["val"]
    test = split["test"][:15] if args.quick else split["test"]

    print("[2/5] main comparison ...")
    main_res: Dict[str, Dict] = {}
    main_records: Dict[str, List[Dict]] = {}
    for name, label, ov in MAIN:
        r = build_reasoner(ds, train, val, ov)
        m, rec = evaluate(r, ds, test)
        main_res[name] = {"label": label, "metrics": m, "weights": list(r.cfg.weights),
                          "tau": r.cfg.tau, "ga_history": r.ga_history}
        main_records[name] = rec
        print(f"  {name:18s} hits@1={pct(m['hits@1'])} halluc={pct(m['hallucination'])} "
              f"abst={pct(m['abstention'])}")

    print("[3/5] ablation ...")
    abl_res: Dict[str, Dict] = {}
    for name, label, ov in ABLATION:
        r = build_reasoner(ds, train, val, ov)
        m, _ = evaluate(r, ds, test)
        abl_res[name] = {"label": label, "metrics": m}
        print(f"  {name:18s} hits@1={pct(m['hits@1'])} halluc={pct(m['hallucination'])}")

    print("[4/5] sensitivity (hops / noise / k-shot) ...")
    sens: Dict[str, Dict] = {"hops": {}, "noise": {}, "kshot": {}}
    for key, field in (("hops", "hops"), ("noise", "noise")):
        for group in sorted({getattr(q, field) for q in test}):
            qids = {q.qid for q in test if getattr(q, field) == group}
            sens[key][str(group)] = {
                "full": aggregate([r for r in main_records["S4_Full"] if r["qid"] in qids]),
                "baseline": aggregate([r for r in main_records["S0_Baseline"] if r["qid"] in qids]),
            }
    ga_w = _GA_CACHE.get((True, "astar", 6, True, True), (DEFAULT_WEIGHTS, []))[0]
    for k in (4, 8, 16):
        ov = {**MAIN[4][2], "use_ga": False, "weights": ga_w}
        r = build_reasoner(ds, train, val, ov, k_shot=k)
        m, _ = evaluate(r, ds, test)
        sens["kshot"][str(k)] = {"full": m}
        print(f"  k={k:2d} hits@1={pct(m['hits@1'])} halluc={pct(m['hallucination'])}")

    # 风险—覆盖权衡：幻觉惩罚系数 lambda 与置信阈值 tau 的敏感性
    risk: Dict[str, List[Dict]] = {"lambda": [], "tau": []}
    lams = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0)
    names = ("S0_Baseline", "S1_Semantic", "S4_Full")
    for lam in lams:
        row: Dict[str, float] = {"lambda": lam}
        for n in names:
            m = main_res[n]["metrics"]
            row[n] = round(m["hits@1"] - lam * m["hallucination"]
                           - 0.1 * m["abstention"], 4)
        risk["lambda"].append(row)
    recs = main_records["S4_Full"]
    ntest = len(recs)
    for t in (0.40, 0.45, 0.50, 0.55, 0.60):
        hits = sum(1 for r in recs if r["hit"] and r["confidence"] >= t)
        hall = sum(1 for r in recs if r["halluc"] and r["confidence"] >= t)
        risk["tau"].append({"tau": t, "hits@1": round(hits / ntest, 4),
                            "hallucination": round(hall / ntest, 4),
                            "abstention": round((ntest - hits - hall) / ntest, 4),
                            "answer_precision": round(hits / max(1, hits + hall), 4)})

    print("[5/5] writing tables and figures ...")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tables = out / "tables"
    header = ["method", "label"] + METRIC_KEYS
    def row(name: str, d: Dict) -> List:
        m = d["metrics"]
        return [name, d["label"]] + [m[k] for k in METRIC_KEYS]
    write_csv(str(tables / "main.csv"), header,
              [row(name, d) for name, d in main_res.items()])
    write_csv(str(tables / "ablation.csv"), header,
              [row(name, d) for name, d in abl_res.items()])
    for key, field in (("hops", "跳数"), ("noise", "噪声边数")):
        write_csv(str(tables / f"{key}.csv"), [field, "system"] + METRIC_KEYS[:-1],
                  [[g, s] + [d[s][k] for k in METRIC_KEYS if k in d[s]]
                   for g, d in sens[key].items() for s in ("full", "baseline")])
    write_csv(str(tables / "kshot.csv"), ["k-shot"] + METRIC_KEYS,
              [[int(k), *[d["full"][m] for m in METRIC_KEYS]] for k, d in sens["kshot"].items()])

    # 图 1 主对比：Hits@1 / 幻觉率 / 回答精确率 / 安全效用
    grouped_bars("figures/main_metrics.png",
                 [[main_res[n]["metrics"][k] for k in
                   ("hits@1", "hallucination", "answer_precision", "safe_utility")]
                  for n in main_res], series=4)
    # 图 2 消融：Hits@1 / 幻觉率
    grouped_bars("figures/ablation.png",
                 [[abl_res[n]["metrics"][k] for k in ("hits@1", "hallucination")]
                  for n in abl_res], series=2)
    # 图 3 k-shot 敏感性：Hits@1 / 幻觉率 / 弃答率
    lines_chart("figures/kshot.png",
                [[sens["kshot"][k]["full"][m] for k in ("4", "8", "16")]
                 for m in ("hits@1", "hallucination", "abstention")])
    lines_chart("figures/risk_tradeoff.png",
                [[row[n] for row in risk["lambda"]] for n in names])
    write_csv(str(tables / "risk_lambda.csv"), ["lambda", *names],
              [[row["lambda"], *[row[n] for n in names]] for row in risk["lambda"]])
    write_csv(str(tables / "risk_tau.csv"), ["tau", "hits@1", "hallucination",
                                             "abstention", "answer_precision"],
              [[r["tau"], r["hits@1"], r["hallucination"], r["abstention"],
                r["answer_precision"]] for r in risk["tau"]])

    amb = sum(1 for q in ds.queries if len(reachable(ds.graph, q.head, q.rel_path)) > 1)
    result = {
        "meta": {"seed": args.seed, "python": platform.python_version(),
                 "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "quick": bool(args.quick),
                 "elapsed_seconds": round(time.perf_counter() - t_start, 1),
                 "n_entities": len(ds.graph.entities), "n_edges": len(ds.graph.edges),
                 "n_queries": len(ds.queries),
                 "split": {k: len(v) for k, v in split.items()},
                 "ambiguous_gold_paths": amb,
                 "test_used": len(test)},
        "configs": {"main": {n: {"label": l, **o} for n, l, o in MAIN},
                    "ablation": {n: {"label": l, **o} for n, l, o in ABLATION}},
        "main": main_res, "ablation": abl_res, "sensitivity": sens,
        "risk_tradeoff": risk,
    }
    (out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(f"done in {result['meta']['elapsed_seconds']}s -> {out / 'results.json'}")


if __name__ == "__main__":
    main()
