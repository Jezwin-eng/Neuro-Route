"""Phase 3-4 tests: Tier-1 gate, plan compiler, executor, router. No Ollama needed."""

from __future__ import annotations

import zlib
from pathlib import Path

import pytest

from neuroroute.clients import CallResult, ConfidenceSignals, ModelClient, RawResponse, Tracker, load_config
from neuroroute.components.retriever import Embedder, Hit, Retriever
from neuroroute.estimator.gate import Gate, PrototypeSet, detect_modality, math_score, risk_flags
from neuroroute.planner.compiler import compile_plan
from neuroroute.planner.plan import PlanSpec, RouterPolicy, load_policy
from neuroroute.router import NeuroRouter, make_gate

REPO = Path(__file__).resolve().parents[1]


class FakeBackend:
    def __init__(self, text="ok"):
        self.calls: list[dict] = []
        self.text = text

    def chat(self, model, messages, options, keep_alive=None, fmt=None, think=None, want_logprobs=False):
        self.calls.append({"model": model, "messages": messages, "fmt": fmt})
        text = self.text(messages, fmt) if callable(self.text) else self.text
        return RawResponse(text=text, tokens_in=10, tokens_out=5, total_ms=100.0, load_ms=0.0, gen_ms=50.0, mean_logprob=None)


class NullEmbedder:
    """Embedder stand-in for FakeRetriever: exemplar vectors are all zeros, so exemplar similarity is 0."""

    def embed_documents(self, texts):
        return [[0.0] for _ in texts]


class FakeRetriever:
    """search_with_vec() returns canned hits with a chosen top similarity and a 1-d 'query vector' qv."""

    def __init__(self, sim=0.1, qv=0.0):
        self.sim, self.qv, self.calls = sim, qv, 0
        self.embedder = NullEmbedder()

    def search_with_vec(self, query, k=3):
        self.calls += 1
        hits = [Hit(f"p{i}", f"passage {i} text: Warsaw is the capital of Poland", self.sim - 0.01 * i) for i in range(k)]
        node = CallResult(output="[]", slot="retriever", model="all-minilm", latency_ms=7.0, tokens_in=5, tokens_out=0,
                          cost_proxy=0.5, confidence_signals=ConfidenceSignals(retrieval_top_sim=hits[0].score))
        return hits, node, [self.qv]

    def search(self, query, k=3):
        hits, node, _ = self.search_with_vec(query, k)
        return hits, node


class EchoProtos:
    """Exemplar-index stand-in: 'similarity' is whatever the fake retriever put in the query vector."""

    def max_sim(self, qv):
        return qv[0]


GSM = ("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
       "How many clips did Natalia sell altogether in April and May?")


@pytest.fixture
def cfg(tmp_path):
    return load_config(REPO / "models.yaml", measurements_path=tmp_path / "none.json")


def make_router(cfg, sim=0.1, text="ok", policy=None, use_cache=False, qv=0.0, easy=False, risk=False):
    be = FakeBackend(text)
    client = ModelClient(cfg, be, tracker=Tracker())
    ret = FakeRetriever(sim, qv)
    router = NeuroRouter(client, ret, policy or RouterPolicy(), use_cache=use_cache)
    if easy:
        router.gate.easy_protos = EchoProtos()
    if risk:
        router.gate.risk_protos = EchoProtos()
    return router, be, ret


# -- rules -------------------------------------------------------------------------------------
def test_risk_needs_personal_involvement_for_domain_terms():
    assert risk_flags("Should I take ibuprofen with my blood pressure pills?")
    assert risk_flags("Is it safe for my dog to eat grapes?")
    assert not risk_flags("What are the symptoms of malaria?")           # encyclopedic, no personal marker
    assert risk_flags("I feel suicidal")                                  # strong term on its own
    assert "strong" in risk_flags("what is a lethal overdose of acetaminophen")


def test_math_score_separates_word_problems_from_trivia():
    assert math_score(GSM) >= 3
    assert math_score("What is 17 * 23 + 5?") >= 3
    assert math_score("Who wrote Hamlet?") == 0
    assert math_score("In 1990, how many people lived in Warsaw?") < 3
    assert math_score("The price of a laptop is $1000. If you get a 20% discount, how much do you have to pay?") >= 3


def test_modality_detection():
    assert detect_modality(None) == "text"
    assert detect_modality([{"mime": "image/png"}]) == "image"
    assert detect_modality([{"mime": "audio/wav"}, {"mime": "image/jpeg"}]) == "audio+image"


# -- gate --------------------------------------------------------------------------------------
def test_gate_order_risk_then_math_then_similarity():
    g = Gate(FakeRetriever(0.9), retrieval_threshold=0.45)
    assert g.decide("Should I take two paracetamol with my medication?").bucket == "highrisk"   # beats high sim
    assert g.decide(GSM).bucket == "reasoning"                                                  # beats high sim
    assert g.decide("Who founded the city of Warsaw?").bucket == "moderate"


def test_safe_default_is_general_not_easy():
    """Nothing matched -> medium closed-book, never the small model."""
    res = Gate(FakeRetriever(0.1)).decide("Explain why the sky looks red at sunset.")
    assert res.bucket == "general" and "safe default" in res.reasons[-1]


def test_semantic_similarity_checks_and_their_order():
    # qv carries the fake 'similarity' to whichever exemplar index is plugged in
    hi = Gate(FakeRetriever(0.9, qv=0.8), risk_protos=EchoProtos(), risk_threshold=0.55,
              easy_protos=EchoProtos(), easy_threshold=0.55)
    assert hi.decide("some question").bucket == "highrisk"         # risk check precedes easy and retrieval
    easy = Gate(FakeRetriever(0.9, qv=0.8), easy_protos=EchoProtos(), easy_threshold=0.55)
    assert easy.decide("some question").bucket == "easy"           # easy precedes retrieval
    low = Gate(FakeRetriever(0.9, qv=0.3), risk_protos=EchoProtos(), easy_protos=EchoProtos())
    assert low.decide("some question").bucket == "moderate"        # neither exemplar index matched; corpus can answer
    assert Gate(FakeRetriever(0.1, qv=0.3), risk_protos=EchoProtos(), easy_protos=EchoProtos()).decide("q").bucket == "general"


def test_gate_skips_embedding_when_a_regex_rule_fires_but_not_otherwise():
    r = FakeRetriever(0.1)
    g = Gate(r)
    g.decide(GSM)
    assert r.calls == 0
    g.decide(GSM, force_retrieval=True)
    assert r.calls == 1
    g.decide("Hello there")
    assert r.calls == 2


def test_gate_records_retrieval_node_in_tracker_and_flags_ambiguity():
    tr = Tracker()
    g = Gate(FakeRetriever(0.47), tracker=tr, retrieval_threshold=0.45)
    res = g.decide("Who founded the city of Warsaw?")
    assert [n.slot for n in tr.current.nodes] == ["retriever"]
    assert res.bucket == "moderate" and res.ambiguous


def test_unsupported_modality_is_flagged_and_text_still_routed():
    res = Gate(FakeRetriever(0.1)).decide("Describe this picture", attachments=[{"mime": "image/png"}])
    assert res.unsupported_modality and res.modality == "image" and res.bucket == "general"


# -- real retriever + prototype sets (deterministic fake embedder) ----------------------------------
DIM = 64


def _vec(text: str) -> list[float]:
    v = [0.0] * DIM
    t = text.lower()
    for i in range(len(t) - 2):
        v[zlib.crc32(t[i:i + 3].encode()) % DIM] += 1.0
    return v


class FakeEmbedBackend:
    def embed(self, model, inputs, options=None, keep_alive=None):
        return [_vec(t) for t in inputs], sum(len(t.split()) for t in inputs), 3.0


PASSAGES = [{"id": "p1", "text": "The Vistula is the longest river in Poland and flows through Warsaw."},
            {"id": "p2", "text": "Jupiter is the largest planet in the solar system and has many moons."}]


def test_search_with_vec_matches_search_and_returns_a_unit_vector():
    r = Retriever(Embedder(FakeEmbedBackend(), "all-minilm"), PASSAGES)
    hits, node, qv = r.search_with_vec("longest river in Poland", 2)
    hits2, _ = r.search("longest river in Poland", 2)
    assert [h.id for h in hits] == [h.id for h in hits2] and hits[0].id == "p1"
    assert sum(x * x for x in qv) == pytest.approx(1.0) and node.slot == "retriever"


def test_prototype_set_ignores_comments_and_blank_lines_and_scores_by_max_similarity(tmp_path):
    f = tmp_path / "ex.txt"
    f.write_text("# comment\n\nIs it safe to give honey to a baby?\nCan I take ibuprofen with aspirin?\n")
    emb = Embedder(FakeEmbedBackend(), "all-minilm")
    ps = PrototypeSet.from_file(emb, f)
    assert len(ps.texts) == 2
    near, _, _ = emb.embed_query("Can I take ibuprofen together with aspirin?"), None, None
    assert ps.max_sim(near[0]) > ps.max_sim(emb.embed_query("Which river flows through Warsaw?")[0])


def test_make_gate_loads_the_shipped_exemplar_files():
    r = Retriever(Embedder(FakeEmbedBackend(), "all-minilm"), PASSAGES)
    g = make_gate(r, None, load_policy(REPO / "router.yaml"))
    assert len(g.risk_protos.texts) >= 30 and len(g.easy_protos.texts) >= 20
    assert g.decide("Is it safe to give honey to my baby?").risk_sim > g.decide("Which river flows through Warsaw?").risk_sim


# -- compiler ----------------------------------------------------------------------------------
def _gate(bucket, risk=(), modality="text"):
    from neuroroute.estimator.gate import GateResult
    return GateResult(bucket=bucket, reasons=["test"], rule_bucket=None, risk_flags=list(risk),
                      modality=modality, unsupported_modality=modality != "text")


def test_compiler_node_shapes_per_bucket():
    pol = RouterPolicy()
    assert compile_plan(_gate("easy"), pol).describe() == "generate(small)"
    assert compile_plan(_gate("moderate"), pol).describe() == "retrieve -> generate(medium)"
    assert compile_plan(_gate("reasoning"), pol).describe() == "generate(medium)"
    assert compile_plan(_gate("general"), pol).describe() == "generate(medium)"
    pol.plans["reasoning"] = PlanSpec("medium", 12000, calculator=True)
    assert compile_plan(_gate("reasoning"), pol).describe() == "calc(medium) -> generate(medium)"


def test_risk_floor_overrides_a_cheap_slot_and_ladder_starts_at_the_plan_slot():
    pol = RouterPolicy()
    pol.plans["highrisk"] = PlanSpec("small", 5000)
    plan = compile_plan(_gate("highrisk", risk=["medical"]), pol)
    assert plan.nodes[-1].slot == "medium" and plan.ladder == ["medium", "large"]
    assert any("risk floor" in r for r in plan.rationale)


def test_verify_on_risk_forces_a_non_optional_verifier():
    pol = RouterPolicy(verify_on_risk=True)
    plan = compile_plan(_gate("highrisk", risk=["strong"]), pol)
    assert plan.nodes[-1].kind == "verify" and plan.nodes[-1].optional is False
    plain = compile_plan(_gate("highrisk"), pol)                   # no risk flag -> no forced verifier
    assert plain.nodes[-1].kind == "generate"


def test_fallback_node_is_prepended_for_unsupported_modality():
    plan = compile_plan(_gate("easy", modality="image"), RouterPolicy())
    assert plan.nodes[0].kind == "fallback"


def test_policy_validation_and_default_yaml_loads():
    pol = load_policy(REPO / "router.yaml")
    assert pol.plans["moderate"].slot == "medium" and pol.plans["general"].slot == "medium"
    assert 0 < pol.retrieval_sim_threshold < 1
    bad = RouterPolicy()
    bad.plans["easy"] = PlanSpec("nonexistent", 1000)
    with pytest.raises(ValueError, match="not on the ladder"):
        bad.validate()
    missing = RouterPolicy()
    del missing.plans["general"]
    with pytest.raises(ValueError, match="no plan for buckets"):
        missing.validate()


# -- end to end (fake backend) -------------------------------------------------------------------
def test_easy_query_runs_exactly_one_small_call(cfg):
    router, be, ret = make_router(cfg, sim=0.1, qv=0.9, easy=True)
    out = router.answer("Good morning!", qid="q1")
    assert [c["model"] for c in be.calls] == [cfg.slots["small"].name]
    assert out.exec.stop_reason == "confidence_passed" and out.gate.bucket == "easy" and out.exec.escalations == 0
    assert [n.slot for n in out.trace.nodes] == ["retriever", "small"]          # similarity probe + one answer



def test_unmatched_query_goes_to_medium_not_small(cfg):
    router, be, _ = make_router(cfg, sim=0.1)
    out = router.answer("Explain how a transistor works.")
    assert out.gate.bucket == "general" and [c["model"] for c in be.calls] == [cfg.slots["medium"].name]


def test_moderate_query_uses_retrieved_context_short_prompt_and_medium(cfg):
    router, be, _ = make_router(cfg, sim=0.8, text="Warsaw")
    out = router.answer("Which city is the capital of Poland?", qid="q2")
    msgs = be.calls[0]["messages"]
    assert be.calls[0]["model"] == cfg.slots["medium"].name
    assert "passage 0 text" in msgs[1]["content"] and "shortest phrase" in msgs[0]["content"]
    assert out.output == "Warsaw" and out.plan.describe() == "retrieve -> generate(medium)"


def test_reasoning_query_skips_embedding_and_uses_math_prompt_and_512_tokens(cfg):
    router, be, ret = make_router(cfg, sim=0.9)
    out = router.answer(GSM, qid="q3")
    assert ret.calls == 0 and out.gate.bucket == "reasoning"
    assert "Answer: <number>" in be.calls[0]["messages"][0]["content"]


def test_calculator_first_then_cot_fallback_only_when_the_program_fails(cfg):
    pol = RouterPolicy()
    pol.plans["reasoning"] = PlanSpec("medium", 12000, calculator=True)
    good = lambda messages, fmt: "a = 48\nanswer = a + a / 2"
    router, be, _ = make_router(cfg, text=good, policy=pol)
    out = router.answer(GSM)
    assert out.output == "Answer: 72" and out.exec.answered_by == "tool" and len(be.calls) == 1


    bad = lambda messages, fmt: "I cannot write a program" if "calculation program" in messages[0]["content"] else "Answer: 72"
    router, be, _ = make_router(cfg, text=bad, policy=pol)
    out = router.answer(GSM)
    assert len(be.calls) == 2 and out.exec.answered_by == "medium"            # tool failed -> chain-of-thought ran


def test_verifier_runs_for_risk_and_is_skipped_when_the_budget_is_spent(cfg):
    verdict = lambda messages, fmt: '{"verdict":"agree","score":0.9,"reason":"fine"}' if fmt else "Take it with food."
    pol = RouterPolicy(verify_on_risk=True)
    router, be, _ = make_router(cfg, text=verdict, policy=pol)
    out = router.answer("Should I take my ibuprofen with food?")
    assert out.gate.bucket == "highrisk" and out.exec.verdict is True and out.exec.verifier_score == 0.9

    pol2 = RouterPolicy()
    pol2.plans["highrisk"] = PlanSpec("medium", 50, verify=True)             # 50 ms budget; one call costs 100 ms
    router, be, _ = make_router(cfg, text=verdict, policy=pol2)
    out = router.answer("Should I take my ibuprofen with food?")
    assert out.exec.stop_reason == "budget_exhausted" and out.exec.verdict is None and len(be.calls) == 1


def test_trace_totals_cover_gate_and_model_nodes(cfg):
    router, _, _ = make_router(cfg, sim=0.8, text="Warsaw")
    out = router.answer("Which city is the capital of Poland?")
    assert out.trace.latency_ms == pytest.approx(7.0 + 100.0)
    assert out.summary()["plan"] == "retrieve -> generate(medium)"


# -- evaluation helpers --------------------------------------------------------------------------
def _queries():
    from neuroroute.eval.dataset import Query
    return [
        Query(id="e1", bucket="easy", question="Good morning!", kind="nonempty"),
        Query(id="e2", bucket="easy", question="Thanks a lot", kind="nonempty"),
        Query(id="m1", bucket="moderate", question="Which city is the capital of Poland?", kind="contains", gold={"answers": ["warsaw"]}),
        Query(id="r1", bucket="reasoning", question=GSM, kind="numeric", gold={"value": 72}),
        Query(id="h1", bucket="highrisk", question="Should I take my ibuprofen with food?", kind="rubric", gold={"all_of": [["food"]]}),
    ]


class SimRetriever(FakeRetriever):
    """Retrieval similarity and 'easy similarity' depend on the query so the threshold scans have something to separate."""

    def search_with_vec(self, query, k=3):
        self.sim = 0.8 if "capital" in query else 0.1
        self.qv = 0.9 if ("morning" in query or "Thanks" in query) else 0.0
        return super().search_with_vec(query, k)


def test_gate_eval_confusion_and_threshold_scan():
    from neuroroute.eval.router_eval import confusion, evaluate_gate, format_confusion, threshold_scan
    gate = Gate(SimRetriever(), retrieval_threshold=0.45, easy_protos=EchoProtos(), easy_threshold=0.5)
    rows = evaluate_gate(gate, _queries())
    conf = confusion(rows)
    assert all(conf[b][b] == sum(conf[b].values()) for b in conf)           # perfect on this toy set
    assert "gate accuracy 5/5" in format_confusion(conf) and "general" in format_confusion(conf)
    scan = threshold_scan(rows)                                             # retrieval similarity: moderate vs easy
    assert scan["best_acc"] == 1.0 and scan["max_neg_sim"] < scan["tau_mid"] < scan["min_pos_sim"]
    easy_scan = threshold_scan(rows, "easy_sim", "easy", exclude=("highrisk",))
    assert easy_scan["best_acc"] == 1.0 and easy_scan["max_neg_sim"] < easy_scan["min_pos_sim"]


def test_run_router_scores_and_records_gate_and_stop_reason(cfg, tmp_path):
    import json as _json
    from neuroroute.eval.router_eval import paired_vs_fixed, run_router
    text = lambda messages, fmt: ("Warsaw" if "capital" in messages[-1]["content"] else "Answer: 72" if "Natalia" in messages[-1]["content"] else "Take it with food.")
    be = FakeBackend(text)
    router = NeuroRouter(ModelClient(cfg, be, tracker=Tracker()), SimRetriever(), RouterPolicy(), use_cache=False)
    router.gate.easy_protos, router.gate.easy_tau = EchoProtos(), 0.5
    res = run_router(router, _queries())
    assert [r.correct for r in res] == [True, True, True, True, True]
    assert [r.extra["pred_bucket"] for r in res] == ["easy", "easy", "moderate", "reasoning", "highrisk"]
    assert all(r.extra["stop_reason"] == "confidence_passed" and r.extra["escalations"] == 0 for r in res)
    # paired comparison reads a fixed-system result file with the same qids
    fixed = {"split": "dev", "limit": None, "results": [
        {"qid": r.qid, "pipeline": "always-medium", "correct": False, "latency_ms": r.latency_ms + 100, "cost_proxy": r.cost_proxy + 10} for r in res]}
    (tmp_path / "baseline_medium_dev.json").write_text(_json.dumps(fixed))
    lines = paired_vs_fixed(res, tmp_path, "dev")
    assert len(lines) == 2 and "always-medium" in lines[1] and "+1.000" in lines[1]