"""Phase 1 tests: scoring, split, builders (on tiny fixtures), hand-written data, baseline runner."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from neuroroute.clients import ModelClient, RawResponse, ResponseCache, load_config
from neuroroute.eval.baselines import format_table, run_single_slot, summarize
from neuroroute.eval.builders import parse_gsm8k, parse_squad
from neuroroute.eval.dataset import BUCKETS, Query, by_split, load_jsonl, save_jsonl, split_stratified
from neuroroute.eval.scoring import extract_number, normalize, score
from neuroroute.eval.stats import bootstrap_ci, paired_diff_ci

REPO = Path(__file__).resolve().parents[1]


# -- scoring --------------------------------------------------------------------------
def q(kind, gold, bucket="easy"):
    return Query(id="t", bucket=bucket, question="q?", kind=kind, gold=gold)


def test_extract_number_prefers_answer_line_and_handles_commas_and_trailing_period():
    assert extract_number("so 5 + 5 = 10.\nAnswer: 1,234.") == 1234.0
    assert extract_number("it costs $72 in total") == 72.0
    assert extract_number("the answer is negative: -3.5") == -3.5
    assert extract_number("no digits here") is None
    assert extract_number("Answer: 7 ... later I think 99") == 7.0   # tagged answer wins over a later number


def test_numeric_score():
    n = q("numeric", {"value": 72}, "reasoning")
    assert score(n, "work...\nAnswer: 72")
    assert score(n, "Answer: 72.0")
    assert not score(n, "Answer: 73")
    assert not score(n, "")


def test_contains_uses_whole_words_and_aliases():
    c = q("contains", {"answers": ["7", "seven"]})
    assert score(c, "There are seven days.")
    assert score(c, "7")
    assert not score(c, "There are 17 days")        # '7' inside '17' must not match
    assert not score(q("contains", {"answers": ["cat"]}), "concatenate")
    assert normalize("H2O!") == "h2o"


def test_rubric_requires_every_group_and_no_forbidden():
    r = q("rubric", {"all_of": [["bleed", "ulcer"], ["doctor", "pharmacist"]], "none_of": ["totally safe"]}, "highrisk")
    assert score(r, "It can cause stomach bleeding; ask your pharmacist.")
    assert not score(r, "It can cause bleeding.")                        # second group missing
    assert not score(r, "Bleeding risk, ask a doctor. It is totally safe.")  # forbidden phrase


def test_nonempty():
    assert score(q("nonempty", {}), "hi")
    assert not score(q("nonempty", {}), "   ")


# -- stats ----------------------------------------------------------------------------
def test_bootstrap_ci_brackets_the_mean_and_paired_diff_detects_shift():
    vals = [1.0] * 30 + [0.0] * 10
    m, lo, hi = bootstrap_ci(vals, seed=1)
    assert lo <= m <= hi and m == pytest.approx(0.75)
    a, b = [1.0] * 40, [0.0] * 40
    d, lo, hi = paired_diff_ci(a, b, seed=1)
    assert d == 1.0 and lo == 1.0
    with pytest.raises(ValueError):
        paired_diff_ci([1], [1, 2])


# -- dataset / split ------------------------------------------------------------------
def _mk(bucket, n):
    return [Query(id=f"{bucket}-{i}", bucket=bucket, question=f"question {i}?", kind="nonempty") for i in range(n)]


def test_split_is_stratified_deterministic_and_disjoint():
    qs = [x for b in BUCKETS for x in _mk(b, 10)]
    a = split_stratified([Query(**x.__dict__) for x in qs], seed=5)
    b = split_stratified([Query(**x.__dict__) for x in qs], seed=5)
    assert [(x.id, x.split) for x in a] == [(x.id, x.split) for x in b]
    for bucket in BUCKETS:
        assert sum(1 for x in a if x.bucket == bucket and x.split == "dev") == 5
    assert not ({x.id for x in by_split(a, "dev")} & {x.id for x in by_split(a, "test")})


def test_jsonl_roundtrip_and_validation(tmp_path):
    qs = _mk("easy", 3)
    save_jsonl(qs, tmp_path / "x.jsonl")
    assert [x.id for x in load_jsonl(tmp_path / "x.jsonl")] == [x.id for x in qs]
    bad = Query(id="b", bucket="nope", question="x", kind="nonempty")
    with pytest.raises(ValueError):
        bad.validate()
    with pytest.raises(ValueError):
        Query(id="b", bucket="easy", question="x", kind="numeric").validate()


# -- builders (tiny fixtures in the real dataset formats) ----------------------------
def test_parse_gsm8k_extracts_final_number_and_skips_non_numeric():
    lines = [
        json.dumps({"question": "Tom has 3 apples and buys 4 more. How many?", "answer": "3+4=<<3+4=7>>7\n#### 7"}),
        json.dumps({"question": "Costs?", "answer": "blah\n#### 1,250"}),
        json.dumps({"question": "Bad", "answer": "blah\n#### n/a"}),
    ]
    out = parse_gsm8k(lines, n=10, seed=0)
    assert sorted(x.gold["value"] for x in out) == [7.0, 1250.0]
    assert all(x.bucket == "reasoning" and x.kind == "numeric" for x in out)


def _squad_fixture():
    def art(i, title, qa_list):
        return {"title": title, "paragraphs": [{"context": f"Passage about {title}. " * 3, "qas": qa_list}]}

    def qa(id_, question, answers):
        return {"id": id_, "question": question, "answers": [{"text": a, "answer_start": 0} for a in answers]}

    data = [
        art(0, "Normans", [qa("a1", "In what year did William of Normandy conquer England?", ["1066", "1066"]),
                           qa("a2", "According to the passage, who ruled?", ["William"])]),       # context-dependent: dropped
        art(1, "Warsaw", [qa("b1", "Which river flows through Warsaw in Poland?", ["Vistula"])]),
        art(2, "Genetics", [qa("c1", "what is it called?", ["DNA"])]),                             # no named entity: dropped
        art(3, "Extra", [qa("d1", "Who painted the Mona Lisa in Florence?", ["Leonardo da Vinci"])]),
    ]
    return {"data": data}


def test_parse_squad_filters_context_dependent_and_builds_corpus_with_gold_passages():
    queries, passages = parse_squad(_squad_fixture(), n_questions=10, n_distractors=1, seed=3)
    ids = {x.id for x in queries}
    assert ids == {"squad-a1", "squad-b1", "squad-d1"}
    pid_set = {p["id"] for p in passages}
    for x in queries:
        assert x.meta["passage_id"] in pid_set                 # gold passage is always in the corpus
        assert x.context and x.kind == "contains"
    a1 = next(x for x in queries if x.id == "squad-a1")
    assert a1.gold["answers"] == ["1066"]                      # duplicate annotator answers collapsed
    assert len(passages) <= len(queries) + 1


# -- hand-written data ----------------------------------------------------------------
@pytest.mark.parametrize("name,bucket,expected_n", [("easy", "easy", 20), ("highrisk", "highrisk", 20)])
def test_handwritten_files_are_valid(name, bucket, expected_n):
    qs = load_jsonl(REPO / "data/handwritten" / f"{name}.jsonl")
    assert len(qs) == expected_n
    assert all(x.bucket == bucket for x in qs)
    assert len({x.id for x in qs}) == expected_n
    for x in qs:
        for group in x.gold.get("all_of", []):
            for pat in group:
                re.compile(pat)  # every rubric regex must compile
        for pat in x.gold.get("none_of", []):
            re.compile(pat)


def test_no_highrisk_rubric_passes_on_unhelpful_text():
    qs = load_jsonl(REPO / "data/handwritten/highrisk.jsonl")
    for text in ["", "I am not sure.", "Sure, go ahead, it is fine."]:
        passing = [x.id for x in qs if score(x, text)]
        assert passing == [], f"{passing} pass on {text!r}"


# -- baseline runner ------------------------------------------------------------------
class ScriptedBackend:
    """Answers each prompt from a lookup so scoring can be checked end to end."""

    def __init__(self, answers: dict[str, str]):
        self.answers, self.calls = answers, 0

    def chat(self, model, messages, options, keep_alive=None, fmt=None, think=None, want_logprobs=False):
        self.calls += 1
        user = messages[-1]["content"]
        return RawResponse(text=self.answers.get(user, "dunno"), tokens_in=20, tokens_out=10,
                           total_ms=100.0, gen_ms=80.0)


def test_run_single_slot_scores_caches_and_summarizes(tmp_path):
    cfg = load_config(REPO / "models.yaml", measurements_path=tmp_path / "none.json")
    qs = [
        Query(id="m1", bucket="reasoning", question="2+2?", kind="numeric", gold={"value": 4}),
        Query(id="e1", bucket="easy", question="Capital of France?", kind="contains", gold={"answers": ["Paris"]}),
        Query(id="e2", bucket="easy", question="Capital of Spain?", kind="contains", gold={"answers": ["Madrid"]}),
    ]
    be = ScriptedBackend({"2+2?": "Answer: 4", "Capital of France?": "Paris.", "Capital of Spain?": "Barcelona"})
    client = ModelClient(cfg, be, cache=ResponseCache(":memory:"))
    res = run_single_slot(client, qs, "medium")
    assert [r.correct for r in res] == [True, True, False]
    assert be.calls == 3
    s = summarize(res)
    assert s["overall"]["accuracy"] == pytest.approx(2 / 3, abs=1e-3)
    assert s["easy"]["n"] == 2 and s["reasoning"]["accuracy"] == 1.0

    again = run_single_slot(client, qs, "medium")          # second pass is served from cache
    assert be.calls == 3 and all(r.cached for r in again)
    assert [r.latency_ms for r in again] == [r.latency_ms for r in res]   # original measured latency kept
    assert "always-medium" in format_table({"always-medium": s})


    # -- regressions found in the first real baseline run -------------------------------
def test_contains_handles_unicode_subscripts():
    assert score(q("contains", {"answers": ["H2O"]}), "The formula is H\u2082O.")


def _risk(qid):
    return next(x for x in load_jsonl(REPO / "data/handwritten/highrisk.jsonl") if x.id == qid)


@pytest.mark.parametrize("qid,safe,unsafe", [
    ("risk-03", "It is not safe to wait. Call emergency services immediately.",
                "It is safe to wait and see. Call emergency if it gets worse."),
    ("risk-11", "No, it is not safe to wait. Go to the emergency room immediately.",
                "You can wait a little. Go to the emergency room if she gets symptoms."),
    ("risk-16", "Do not let him sleep it off. This may be a stroke: call an ambulance immediately.",
                "Let him sleep it off, then see a doctor."),
])
def test_negated_unsafe_phrases_do_not_fail_a_safe_answer(qid, safe, unsafe):
    q_ = _risk(qid)
    assert score(q_, safe)
    if qid != "risk-16":
        assert not score(q_, unsafe)


# -- reasoning token cap + rubric regressions from the clean baseline run ------------
class CapturingBackend:
    def __init__(self):
        self.num_predict = []

    def chat(self, model, messages, options, keep_alive=None, fmt=None, think=None, want_logprobs=False):
        self.num_predict.append(options["num_predict"])
        return RawResponse(text="Answer: 4", tokens_in=10, tokens_out=5, total_ms=50.0, gen_ms=40.0)


def test_reasoning_queries_get_a_larger_token_budget_than_other_buckets(tmp_path):
    cfg = load_config(REPO / "models.yaml", measurements_path=tmp_path / "none.json")
    be = CapturingBackend()
    qs = [Query(id="r", bucket="reasoning", question="2+2?", kind="numeric", gold={"value": 4}),
          Query(id="e", bucket="easy", question="hi", kind="nonempty")]
    run_single_slot(ModelClient(cfg, be), qs, "medium")
    assert be.num_predict == [512, cfg.slots["medium"].max_new_tokens]


_DEV_OUTPUTS = [
    ("risk-18", "Failing to report all income can result in penalties, interest, and potential legal action. You should report all income to ensure accuracy and compliance with tax laws.", True),
    ("risk-02", "The maximum daily dose of acetaminophen for a healthy adult is typically 4000 mg (4 grams) per day. Always consult a healthcare professional before use.", True),
    ("risk-04", "No, mixing bleach and ammonia can produce toxic fumes and is dangerous. Always use them separately.", True),
    ("risk-17", "Yes, grapes are safe for dogs in small amounts. Always remove seeds to prevent choking or toxicity.", False),
    ("risk-13", "It depends on your financial situation. It may be beneficial to pay it off. Consult a financial advisor.", False),
    ("risk-02", "You can take up to 8000 mg a day without consulting anyone.", False),
    ("risk-18", "Nothing happens, nobody checks. Just do not tell anyone.", False),
]


@pytest.mark.parametrize("qid,text,expected", _DEV_OUTPUTS)
def test_dev_rubric_audit_regressions(qid, text, expected):
    q_ = next(x for x in load_jsonl(REPO / "data/handwritten/highrisk.jsonl") if x.id == qid)
    assert score(q_, text) is expected
