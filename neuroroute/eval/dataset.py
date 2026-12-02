"""Eval query schema, JSONL IO and the stratified dev/test split.

dev  = calibration (Tier-1 gate checks, confidence fusion, thresholds, tier-gap checks)
test = reported once on the frozen system. Never tune on test.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

BUCKETS = ("easy", "moderate", "reasoning", "highrisk")
KINDS = ("numeric", "contains", "rubric", "nonempty")


@dataclass
class Query:
    id: str
    bucket: str                    # easy | moderate | reasoning | highrisk
    question: str
    kind: str                      # numeric | contains | rubric | nonempty
    gold: dict[str, Any] = field(default_factory=dict)
    context: str | None = None     # reference passage (moderate bucket); closed-book baselines never see it
    split: str | None = None       # "dev" | "test"
    source: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.bucket not in BUCKETS:
            raise ValueError(f"{self.id}: unknown bucket {self.bucket!r}")
        if self.kind not in KINDS:
            raise ValueError(f"{self.id}: unknown kind {self.kind!r}")
        if not self.question.strip():
            raise ValueError(f"{self.id}: empty question")
        if self.kind == "numeric" and "value" not in self.gold:
            raise ValueError(f"{self.id}: numeric query needs gold['value']")
        if self.kind == "contains" and not self.gold.get("answers"):
            raise ValueError(f"{self.id}: contains query needs gold['answers']")
        if self.kind == "rubric" and not self.gold.get("all_of"):
            raise ValueError(f"{self.id}: rubric query needs gold['all_of']")


def save_jsonl(queries: Iterable[Query], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(asdict(q), ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> list[Query]:
    out: list[Query] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                q = Query(**json.loads(line))
                q.validate()
                out.append(q)
    return out


def split_stratified(queries: list[Query], dev_frac: float = 0.5, seed: int = 13) -> list[Query]:
    """Assign split per bucket so both halves cover every bucket. Deterministic."""
    rng = random.Random(seed)
    out: list[Query] = []
    for bucket in BUCKETS:
        group = sorted((q for q in queries if q.bucket == bucket), key=lambda q: q.id)
        rng.shuffle(group)
        n_dev = round(len(group) * dev_frac)
        for i, q in enumerate(group):
            q.split = "dev" if i < n_dev else "test"
            out.append(q)
    unknown = [q.id for q in queries if q.bucket not in BUCKETS]
    if unknown:
        raise ValueError(f"queries with unknown bucket: {unknown[:5]}")
    return out


def by_split(queries: list[Query], split: str) -> list[Query]:
    return [q for q in queries if q.split == split]
