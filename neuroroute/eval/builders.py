"""Turn public datasets into eval queries + a retrieval corpus.

reasoning bucket <- GSM8K test split (MIT licence)
moderate bucket  <- SQuAD v1.1 dev (CC BY-SA 4.0): the question is asked closed-book by the
                    baselines; the passages go into a corpus (gold paragraph + distractors)
                    that the Phase-2 retriever searches.

Pure functions only (no network) so they are unit-testable; scripts/build_eval_set.py
does the downloading.
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

from .dataset import Query

# SQuAD questions that only make sense with the passage in front of you.
_CONTEXT_WORDS = re.compile(r"\b(this|these|that|those|the passage|the text|the article|the author|above|following)\b", re.I)


def parse_gsm8k(lines: list[str], n: int, seed: int) -> list[Query]:
    items = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        d = json.loads(line)
        final = d["answer"].split("####")[-1].strip().replace(",", "")
        try:
            value = float(final)
        except ValueError:
            continue
        items.append((i, d["question"].strip(), value))
    rng = random.Random(seed)
    rng.shuffle(items)
    return [
        Query(id=f"gsm8k-{i:04d}", bucket="reasoning", question=q, kind="numeric",
              gold={"value": v}, source="gsm8k-test")
        for i, q, v in items[:n]
    ]


def _answerable_closed_book(question: str, answers: list[str]) -> bool:
    words = question.split()
    if len(words) < 5 or _CONTEXT_WORDS.search(question):
        return False
    if not any(w[0].isupper() for w in words[1:] if w[0].isalpha()):
        return False  # heuristic: needs a named entity to be askable without the passage
    return bool(answers) and all(len(a.split()) <= 5 for a in answers)


def parse_squad(squad: dict[str, Any], n_questions: int, n_distractors: int, seed: int) -> tuple[list[Query], list[dict]]:
    """Return (queries, passages). One question per article, so topics are spread out."""
    rng = random.Random(seed)
    articles = list(enumerate(squad["data"]))
    passages: dict[str, dict] = {}
    candidates: list[tuple[str, dict]] = []  # (passage_id, qa)

    for ai, art in articles:
        for pi, para in enumerate(art["paragraphs"]):
            pid = f"p{ai:03d}_{pi:03d}"
            passages[pid] = {"id": pid, "title": art.get("title", ""), "text": para["context"].strip()}
            for qa in para["qas"]:
                answers = sorted({a["text"].strip() for a in qa["answers"] if a["text"].strip()})
                if _answerable_closed_book(qa["question"], answers):
                    candidates.append((pid, {"id": qa["id"], "question": qa["question"].strip(), "answers": answers}))

    rng.shuffle(candidates)
    chosen: list[tuple[str, dict]] = []
    seen_articles: set[str] = set()
    for pid, qa in candidates:
        art_key = pid.split("_")[0]
        if art_key in seen_articles:
            continue
        seen_articles.add(art_key)
        chosen.append((pid, qa))
        if len(chosen) == n_questions:
            break

    queries = [
        Query(id=f"squad-{qa['id']}", bucket="moderate", question=qa["question"], kind="contains",
              gold={"answers": qa["answers"]}, context=passages[pid]["text"], source="squad-v1.1-dev",
              meta={"passage_id": pid})
        for pid, qa in chosen
    ]
    gold_ids = {pid for pid, _ in chosen}
    rest = sorted(set(passages) - gold_ids)
    rng.shuffle(rest)
    corpus_ids = sorted(gold_ids | set(rest[:n_distractors]))
    return queries, [passages[p] for p in corpus_ids]
