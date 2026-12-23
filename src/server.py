# -*- coding: utf-8 -*-
"""后台服务：Python 标准库 http.server 实现的 REST API + 静态前端。

    python -m src.server            # 默认 http://127.0.0.1:8000
    python -m src.server --port 8080
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict
from urllib.parse import urlparse

from .kg import load_dataset
from .pipeline import HybridReasoner, ReasonerConfig

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"

PRESETS: Dict[str, Dict] = {
    "full": dict(use_semantic=True, use_ga=True, use_calibration=True,
                 use_contrastive=True, searcher="astar"),
    "baseline": dict(use_semantic=False, use_ga=False, use_calibration=False,
                     use_contrastive=False, searcher="astar"),
    "semantic": dict(use_semantic=True, use_ga=False, use_calibration=False,
                     use_contrastive=False, searcher="astar"),
    "no_contrastive": dict(use_semantic=True, use_ga=True, use_calibration=True,
                           use_contrastive=False, searcher="astar"),
}

DS = None
REASONERS: Dict[str, HybridReasoner] = {}


def _dataset():
    global DS
    if DS is None:
        DS = load_dataset(str(ROOT / "data"))
    return DS


def _reasoner(preset: str) -> HybridReasoner:
    if preset not in REASONERS:
        ds = _dataset()
        sp = ds.split()
        r = HybridReasoner(ds.graph, ReasonerConfig(**PRESETS[preset]))
        r.fit(sp["train"], sp["val"])
        REASONERS[preset] = r
    return REASONERS[preset]


def _stats() -> Dict:
    p = ROOT / "results" / "results.json"
    if not p.exists():
        return {"available": False}
    d = json.loads(p.read_text(encoding="utf-8"))
    return {"available": True, "meta": d["meta"],
            "main": {k: {"label": v["label"], "metrics": v["metrics"]}
                     for k, v in d["main"].items()},
            "ablation": {k: {"label": v["label"], "metrics": v["metrics"]}
                         for k, v in d["ablation"].items()},
            "risk_tradeoff": d.get("risk_tradeoff", {})}


class Handler(BaseHTTPRequestHandler):
    server_version = "HybridReasoningKG/1.0"

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _file(self, name: str, ctype: str) -> None:
        p = WEB / name
        if not p.exists():
            self._json({"error": "not found", "path": name}, 404)
            return
        self._send(200, p.read_bytes(), ctype)

    def do_GET(self) -> None:
        try:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._file("index.html", "text/html; charset=utf-8")
            elif path == "/app.js":
                self._file("app.js", "application/javascript; charset=utf-8")
            elif path == "/style.css":
                self._file("style.css", "text/css; charset=utf-8")
            elif path == "/api/health":
                self._json({"ok": True, "service": "hybrid-reasoning-kg"})
            elif path == "/api/examples":
                ds = _dataset()
                self._json({"examples": [q.public() for q in ds.split()["test"][:16]]})
            elif path == "/api/stats":
                self._json(_stats())
            else:
                self._json({"error": "not found"}, 404)
        except Exception as e:
            traceback.print_exc()
            self._json({"error": str(e)}, 500)

    def do_POST(self) -> None:
        try:
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if path != "/api/query":
                self._json({"error": "not found"}, 404)
                return
            ds = _dataset()
            qid = str(data.get("qid", ""))
            q = next((x for x in ds.queries if x.qid == qid), None)
            if q is None:
                self._json({"error": "unknown qid", "qid": qid}, 400)
                return
            preset = str(data.get("preset", "full"))
            if preset not in PRESETS:
                self._json({"error": "unknown preset", "preset": preset}, 400)
                return
            r = _reasoner(preset).reason(q.public())
            r["preset"] = preset
            self._json(r)
        except Exception as e:
            traceback.print_exc()
            self._json({"error": str(e)}, 500)

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("[server] " + (fmt % args) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    _dataset()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Hybrid Reasoning KG demo -> http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
