# -*- coding: utf-8 -*-
"""冒烟测试：数据构造、语义先验、搜索、推理管线与模块可导入性。"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import FEATURE_KEYS, path_features          # noqa: E402
from src.kg import RELATIONS, build_dataset, reachable        # noqa: E402
from src.pipeline import HybridReasoner, ReasonerConfig       # noqa: E402
from src.search import SearchConfig, search_paths             # noqa: E402
from src.semantic import build_guidance                       # noqa: E402


class SmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = build_dataset(seed=7, n_train=6, n_val=3, n_test=6)

    def test_dataset_deterministic(self):
        a = build_dataset(seed=7, n_train=6, n_val=3, n_test=6)
        self.assertEqual(len(a.graph.entities), len(self.ds.graph.entities))
        self.assertEqual(len(a.graph.edges), len(self.ds.graph.edges))
        self.assertEqual([q.qid for q in a.queries], [q.qid for q in self.ds.queries])

    def test_public_fields_do_not_leak_answer(self):
        q = self.ds.queries[0]
        self.assertNotIn("answer", q.public())
        self.assertNotIn("rel_path", q.public())
        self.assertEqual(len(q.clues), q.hops)
        self.assertTrue(reachable(self.ds.graph, q.head, q.rel_path))

    def test_semantic_prior_aligns_with_clue(self):
        gd = build_guidance("offline")
        clue = str(RELATIONS["works_at"]["clue"])
        pr = gd.step_prior([clue], 0)
        self.assertEqual(max(pr, key=pr.get), "works_at")
        self.assertGreater(pr["works_at"], 0.5)
        self.assertEqual(sum(build_guidance("none").step_prior([clue], 0).values()), 1.0)

    def test_search_returns_paths(self):
        gd = build_guidance("offline")
        q = self.ds.queries[0]
        cands, nodes = search_paths(self.ds.graph, q.public(), gd, SearchConfig(max_nodes=120))
        self.assertGreater(len(cands), 0)
        self.assertGreater(nodes, 0)
        self.assertTrue(all(len(c.edges) == q.hops for c in cands))

    def test_features_keys(self):
        gd = build_guidance("offline")
        q = self.ds.queries[0]
        cands, _ = search_paths(self.ds.graph, q.public(), gd, SearchConfig(max_nodes=120))
        feats = path_features(self.ds.graph, q.clues, cands[0].edges, gd, q.hops)
        self.assertEqual(set(feats), set(FEATURE_KEYS))
        self.assertTrue(all(0.0 <= v <= 1.01 for v in feats.values()))

    def test_reasoner_output_schema(self):
        r = HybridReasoner(self.ds.graph, ReasonerConfig(use_ga=False))
        out = r.reason(self.ds.queries[0].public())
        for k in ("answer_id", "abstained", "confidence", "path", "contrast", "nodes", "candidates"):
            self.assertIn(k, out)
        self.assertIsInstance(out["abstained"], bool)

    def test_modules_importable(self):
        import src.evaluate, src.figures, src.optimize, src.server  # noqa: F401


if __name__ == "__main__":
    unittest.main()
