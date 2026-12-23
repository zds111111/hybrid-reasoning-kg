# -*- coding: utf-8 -*-
"""可复现的知识图谱与多跳推理查询集构造。

课程说明强调「不掩盖真实难题」，因此数据集刻意包含：
  * 平行干扰边（同一头实体、同一关系指向不同尾实体）——制造似是而非的候选答案；
  * 多个关系模板与 2/3/4 跳混合——避免单一本体、单一标准答案；
  * 独立于查询链的随机噪声边——模拟真实图谱的开放性与不完备性。
所有随机过程均由 seed 固定，任何机器上运行都可复现。
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

# --------------------------------------------------------------------------- 关系本体
RELATIONS: Dict[str, Dict[str, object]] = {
    "works_at": {"phrase": "任职于", "clue": "任职机构",
                 "keywords": ["任职", "任职机构", "供职", "工作单位"],
                 "pair": ("P", "O"), "desc": "人物到任职机构"},
    "org_in": {"phrase": "坐落于", "clue": "所在城市",
               "keywords": ["坐落于", "所在城市", "位于城市", "机构所在地"],
               "pair": ("O", "C"), "desc": "机构到所在城市"},
    "city_in": {"phrase": "位于", "clue": "所属国家",
                "keywords": ["位于", "属于哪个国家", "所属国家", "隶属于"],
                "pair": ("C", "N"), "desc": "城市到所属国家"},
    "capital": {"phrase": "首都是", "clue": "首都城市",
                "keywords": ["首都", "首都是", "首都城市"],
                "pair": ("N", "C"), "desc": "国家到首都城市"},
    "author_of": {"phrase": "著作是", "clue": "代表著作",
                  "keywords": ["著作", "代表著作", "作品", "著述"],
                  "pair": ("P", "W"), "desc": "人物到代表著作"},
    "work_field": {"phrase": "研究领域是", "clue": "研究领域",
                   "keywords": ["研究领域", "领域", "学科", "方向"],
                   "pair": ("W", "F"), "desc": "著作到学科领域"},
    "born_in": {"phrase": "出生于", "clue": "出生城市",
                "keywords": ["出生", "出生于", "出生城市", "籍贯"],
                "pair": ("P", "C"), "desc": "人物到出生城市"},
    "advised_by": {"phrase": "师从", "clue": "导师",
                   "keywords": ["师从", "导师", "的导师", "受业于"],
                   "pair": ("P", "P"), "desc": "人物到导师"},
    "org_country": {"phrase": "注册于", "clue": "注册国家",
                    "keywords": ["注册", "注册国家", "机构注册", "所属国家"],
                    "pair": ("O", "N"), "desc": "机构到注册国家"},
    "person_field": {"phrase": "研究方向为", "clue": "研究方向",
                     "keywords": ["研究方向", "方向", "领域"],
                     "pair": ("P", "F"), "desc": "人物到研究方向"},
}

# --------------------------------------------------------------------------- 推理链模板
CHAINS: List[Dict[str, object]] = [
    {"id": "org_country", "path": ["works_at", "org_in", "city_in"],
     "tpl": "{h}任职机构所在城市属于哪个国家？", "hops": 3},
    {"id": "work_field", "path": ["author_of", "work_field"],
     "tpl": "{h}代表著作所属的研究领域是？", "hops": 2},
    {"id": "born_capital", "path": ["born_in", "city_in", "capital"],
     "tpl": "{h}出生城市所在国家的首都是？", "hops": 3},
    {"id": "org_capital", "path": ["works_at", "org_country", "capital"],
     "tpl": "{h}任职机构注册国家的首都是？", "hops": 3},
    {"id": "advisor_long", "path": ["advised_by", "works_at", "org_in", "city_in"],
     "tpl": "{h}的导师任职机构所在城市属于哪个国家？", "hops": 4},
    {"id": "field_short", "path": ["author_of", "work_field"],
     "tpl": "{h}的著作属于哪个学科领域？", "hops": 2},
    {"id": "org_city", "path": ["works_at", "org_in"],
     "tpl": "{h}任职机构坐落于哪座城市？", "hops": 2},
]

SURNAMES = ["李", "王", "张", "陈", "刘", "赵", "周", "吴", "徐", "孙", "郑", "何"]
GIVEN = ["明远", "思齐", "知微", "若谷", "清和", "景行", "望舒", "子衿", "砚秋", "允执", "慕白", "怀瑾"]
CITIES = ["临川", "云栖", "北辰", "海晏", "青浦", "苍梧", "江宁", "洛川", "锦官", "雁荡"]
COUNTRIES = ["澜国", "曜邦", "汀洲", "朔方", "岚屿", "昭宁"]
ORGS = ["格致研究院", "致远实验室", "知行研究所", "万象计算中心", "衡岳书院", "星纬协同创新中心"]
WORKS = ["《格物笔记》", "《智能原理》", "《推理与证据》", "《结构化世界》", "《语义的路径》"]
FIELDS = ["知识图谱", "机器学习", "自然语言理解", "计算机视觉", "智能计算", "认知推理"]

TYPE_DESC = {
    "P": "从事人工智能相关研究的学者，具有任职机构、代表著作与研究方向",
    "O": "开展人工智能研究的研究机构，坐落于某座城市并注册于某个国家",
    "C": "一座城市，隶属于某个国家，可能是该国的首都",
    "N": "一个国家，拥有首都城市与若干城市",
    "W": "一部学术著作，归属于某个研究领域",
    "F": "一个学科研究领域，是学者与著作的分类标签",
}

NOISE_LEVELS = (0, 2, 5)  # 每个实例额外注入的干扰边数量


@dataclass
class Entity:
    eid: str
    name: str
    etype: str
    desc: str = ""


@dataclass
class Triple:
    h: str
    r: str
    t: str

    def as_tuple(self) -> Tuple[str, str, str]:
        return (self.h, self.r, self.t)


@dataclass
class Query:
    qid: str
    text: str
    head: str
    hops: int
    noise: int
    chain_id: str
    answer: str = ""          # 仅评测端可见，推理端不可访问
    rel_path: List[str] = field(default_factory=list)  # 同上，仅评测端可见
    clues: List[str] = field(default_factory=list)    # 语义引导解析出的逐步关系意图

    def public(self) -> Dict[str, object]:
        """推理端可见的字段：不含答案与关系链，但含语义引导的逐步线索。"""
        return {"qid": self.qid, "text": self.text, "head": self.head,
                "hops": self.hops, "noise": self.noise, "chain_id": self.chain_id,
                "clues": list(self.clues)}


class KnowledgeGraph:
    def __init__(self) -> None:
        self.entities: Dict[str, Entity] = {}
        self.edges: List[Triple] = []
        self._out: Dict[str, List[Triple]] = {}
        self._seen: set = set()

    # ------------------------------------------------------------------ 构造
    def add_entity(self, eid: str, name: str, etype: str) -> Entity:
        if eid not in self.entities:
            self.entities[eid] = Entity(eid, name, etype, TYPE_DESC[etype] + "；" + name)
        return self.entities[eid]

    def add(self, h: str, r: str, t: str) -> bool:
        key = (h, r, t)
        if key in self._seen:
            return False
        self._seen.add(key)
        e = Triple(h, r, t)
        self.edges.append(e)
        self._out.setdefault(h, []).append(e)
        return True

    def out(self, h: str, r: Optional[str] = None) -> List[Triple]:
        edges = self._out.get(h, [])
        if r is None:
            return list(edges)
        return [e for e in edges if e.r == r]

    def degree(self, h: str) -> int:
        return len(self._out.get(h, []))

    def name(self, eid: str) -> str:
        e = self.entities.get(eid)
        return e.name if e else eid

    def phrase(self, rid: str) -> str:
        return str(RELATIONS[rid]["phrase"])

    # ------------------------------------------------------------------ 序列化
    def to_dict(self) -> Dict[str, object]:
        return {
            "entities": [vars(e) for e in self.entities.values()],
            "edges": [vars(t) for t in self.edges],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "KnowledgeGraph":
        g = cls()
        for e in d["entities"]:
            g.add_entity(e["eid"], e["name"], e["etype"])
            g.entities[e["eid"]].desc = e.get("desc", "")
        for t in d["edges"]:
            g.add(t["h"], t["r"], t["t"])
        return g


class Dataset:
    def __init__(self, graph: KnowledgeGraph, queries: List[Query]) -> None:
        self.graph = graph
        self.queries = queries

    def split(self) -> Dict[str, List[Query]]:
        return {
            "train": [q for q in self.queries if q.qid.startswith("tr")],
            "val": [q for q in self.queries if q.qid.startswith("va")],
            "test": [q for q in self.queries if q.qid.startswith("te")],
        }

    def to_dict(self) -> Dict[str, object]:
        return {"graph": self.graph.to_dict(), "queries": [vars(q) for q in self.queries]}

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "Dataset":
        g = KnowledgeGraph.from_dict(d["graph"])
        qs = [Query(**q) for q in d["queries"]]
        return cls(g, qs)


def _new_entity(g: KnowledgeGraph, etype: str, i: int, rng: random.Random) -> str:
    pools = {"P": None, "O": ORGS, "C": CITIES, "N": COUNTRIES, "W": WORKS, "F": FIELDS}
    if etype == "P":
        name = rng.choice(SURNAMES) + rng.choice(GIVEN) + f"·{i:03d}"
    else:
        name = rng.choice(pools[etype]) + f"·{i:03d}"
    eid = f"{etype}{i:04d}"
    g.add_entity(eid, name, etype)
    return eid


def build_dataset(seed: int = 20261223, n_train: int = 72, n_val: int = 18,
                  n_test: int = 45) -> Dataset:
    """确定性地构造图谱、查询集与 train/val/test 划分。"""
    rng = random.Random(seed)
    g = KnowledgeGraph()
    queries: List[Query] = []
    counter = {t: 0 for t in "POCNWF"}
    split_spec = [("tr", n_train), ("va", n_val), ("te", n_test)]

    def fresh(etype: str) -> str:
        counter[etype] += 1
        return _new_entity(g, etype, counter[etype], rng)

    for prefix, n in split_spec:
        # 让 2/3/4 跳与三档噪声在三个划分中均匀分布，便于敏感性分析
        for i in range(n):
            hops = (2, 3, 4)[i % 3]
            templates = [c for c in CHAINS if c["hops"] == hops]
            chain = rng.choice(templates)
            noise = NOISE_LEVELS[i % len(NOISE_LEVELS)]
            path = list(chain["path"])
            head = fresh("P")
            cur = head
            chain_eids = [head]
            for rid in path:
                ht, tt = RELATIONS[rid]["pair"]
                assert g.entities[cur].etype == ht, (cur, rid)
                nxt = fresh(tt)
                g.add(cur, rid, nxt)
                cur = nxt
                chain_eids.append(cur)
            answer = cur

            # 注入干扰边：优先挂在链上实体，制造分叉与似是而非的候选答案
            pool = list(g.entities.values())
            type_by_id = {e.eid: e.etype for e in pool}
            for _ in range(noise * 3):
                rid = rng.choice(list(RELATIONS))
                ht, tt = RELATIONS[rid]["pair"]
                hs = [e.eid for e in pool if e.etype == ht]
                ts = [e.eid for e in pool if e.etype == tt]
                if not hs or not ts:
                    continue
                # 一半概率从链上节点出发，制造真正的推理分叉
                if rng.random() < 0.6:
                    cand = [e for e in chain_eids if type_by_id[e] == ht]
                    h = rng.choice(cand) if cand else rng.choice(hs)
                else:
                    h = rng.choice(hs)
                # 多数干扰边指向新建的「哑实体」：似是而非、但后续证据不连贯，
                # 使语义引导、连贯性前瞻与对比式检索有真实的区分空间
                if rng.random() < 0.7:
                    t = fresh(tt)
                    for _ in range(rng.randint(0, 1)):
                        r2 = rng.choice(list(RELATIONS))
                        ht2, tt2 = RELATIONS[r2]["pair"]
                        if g.entities[t].etype == ht2:
                            g.add(t, r2, fresh(tt2))
                else:
                    t = rng.choice(ts)
                if t != h:
                    g.add(h, rid, t)

            qid = f"{prefix}{i:04d}"
            text = str(chain["tpl"]).format(h=g.name(head))
            clues = [str(RELATIONS[rid]["clue"]) for rid in path]
            queries.append(Query(qid=qid, text=text, head=head, hops=hops, noise=noise,
                                 chain_id=str(chain["id"]), answer=answer,
                                 rel_path=path, clues=clues))

    return Dataset(g, queries)


def reachable(g: KnowledgeGraph, head: str, path: List[str]) -> List[str]:
    """沿给定关系链可达的实体集合（评测端用于数据体检）。"""
    frontier = [head]
    for rid in path:
        nxt = []
        for h in frontier:
            nxt.extend(e.t for e in g.out(h, rid))
        frontier = list(dict.fromkeys(nxt))
        if not frontier:
            break
    return frontier


def save_dataset(ds: Dataset, directory: str = "data") -> None:
    p = Path(directory)
    p.mkdir(parents=True, exist_ok=True)
    (p / "dataset.json").write_text(json.dumps(ds.to_dict(), ensure_ascii=False, indent=1),
                                    encoding="utf-8")


def load_dataset(directory: str = "data") -> Dataset:
    return Dataset.from_dict(json.loads((Path(directory) / "dataset.json").read_text(encoding="utf-8")))


if __name__ == "__main__":
    ds = build_dataset()
    save_dataset(ds)
    split = ds.split()
    amb = sum(1 for q in ds.queries if len(reachable(ds.graph, q.head, q.rel_path)) > 1)
    print("entities", len(ds.graph.entities), "edges", len(ds.graph.edges),
          "queries", len(ds.queries), "split", {k: len(v) for k, v in split.items()},
          "ambiguous_gold_paths", amb)
