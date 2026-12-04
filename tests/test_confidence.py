"""Phase 5 tests: confidence signals, fusion, escalation ladder and its stop reasons. No Ollama needed."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuroroute.clients import CallResult, ConfidenceSignals, ModelClient, RawResponse, Tracker, load_config
from neuroroute.components.retriever import Hit
from neuroroute.confidence.signals import assess, grounded, retrieval_signal, well_formed
from neuroroute.eval.stats import auroc
from neuroroute.planner.plan import ConfidencePolicy, PlanSpec, RouterPolicy, load_policy
from neuroroute.router import NeuroRouter

REPO = Path(__file__).resolve().parents[1]
CTX = "[p1] The Vistula is the longest river in Poland. It flows through Warsaw, the capital, to the Baltic Sea."


# -- signals -------------------------------------------------------------------------------------
def test_well_formed_flags_empty_truncated_and_missing_final_answer():
    assert well_formed("easy", "Hello!") == 1.0
    assert well_formed("easy", "   ") == 0.0
    assert well_formed("easy", "Hello", truncated=True) == 0.0
    assert well_formed("easy", "Hello", think_unterminated=True) == 0.0
    assert well_formed("reasoning", "so 3 + 4 = 7. Answer: 7") == 1.0
    assert well_formed("reasoning", "so it is about seven") == 0.0
    assert well_formed("reasoning", "Answer: $1,200") == 1.0
    assert well_formed("reasoning", "so the total is **Answer:** 72") == 1.0
    assert well_formed("moderate", "no number needed") == 1.0                 # the final-answer line is a reasoning rule


def test_grounded_is_one_only_for_a_phrase_copied_from_the_context():
    assert grounded("Warsaw", CTX) == 1.0
    assert grounded("the Vistula.", CTX) == 1.0                              # case, punctuation and articles don't matter
    assert grounded("It flows through Warsaw", CTX) == 1.0
    own = grounded("The Vistula is the longest river in Europe", CTX)
    assert 0.0 < own <= 0.4                                                  # shares words, but is not in the context
    assert grounded("Krakow", CTX) == 0.0
    assert grounded("Warsaw", "   ") is None and grounded("", CTX) == 0.0

def test_grounded_ignores_words_that_only_restate_the_question():
    ctx = "[p2] The Rhine is a European river. Its average width is 400 m (1,300 ft) along most of its course."
    q = "What is the average width of the Rhine?"
    assert grounded("The average width of the Rhine is 400 m (1,300 ft).", ctx, q) == 1.0
    assert grounded("400 m", ctx, q) == 1.0
    assert grounded("The average width of the Rhine is 900 m.", ctx, q) < 0.4          # restated, but the added fact is not there
    eng = "[p3] The Energiprojekt AB engine is a 5-cylinder design built in Sweden."
    assert grounded("5 cylinders", eng, "How many cylinders does the Energiprojekt AB engine have?") == 1.0
    club = "[p4] Its gay club scene is known as 'The Pink Triangle'."
    assert grounded("The name of Newcastle's gay club scene is 'The Pink Triangle'.", club,
                    "What's the name of Newcastle's gay club scene?") == 1.0
    assert grounded("Newcastle city", "[p5] Newcastle is a city.", "Which city is Newcastle?") == 0.0   # only restates the question


def test_abstention_is_never_grounded_even_when_it_repeats_context_words():
    ctx = "[p6] Brandon Marshall is a linebacker. He plays for the Broncos."
    q = "What position does Brandon Marshall currently play?"
    for a in ("The context does not specify Brandon Marshall's current position.", "No information is given about his position.",
              "It is not mentioned.", "I cannot determine the position from the passage."):
        assert grounded(a, ctx, q) == 0.0, a
    assert grounded("Linebacker", ctx, q) == 1.0


def test_retrieval_signal_rescales_similarity_and_clips():
    assert retrieval_signal(None) is None
    assert retrieval_signal(0.2) == 0.0 and retrieval_signal(0.9) == 1.0
    assert retrieval_signal(0.5) == pytest.approx(0.5)


def test_moderate_fusion_separates_grounded_from_ungrounded_answers():
    good = assess("moderate", "Warsaw", context=CTX, top_sim=0.6)
    bad = assess("moderate", "Krakow", context=CTX, top_sim=0.6)
    assert good.score > 0.9 and bad.score < 0.5
    # the default threshold for moderate is 0.6: a copied phrase passes, an own-knowledge answer does not
    assert bad.score < ConfidencePolicy().thresholds["moderate"] < good.score


def test_vetoes_cap_the_score_and_missing_signals_are_renormalised():
    m = assess("moderate", "Warsaw", context=CTX, top_sim=0.9, truncated=True)       # everything else is perfect
    assert m.score <= 0.2 and m.vetoes == ["malformed"]
    d = assess("highrisk", "Take it with food.", verdict=False, verifier_score=0.9)
    assert d.score <= 0.3 and d.vetoes == ["verifier_disagrees"]
    no_verifier = assess("highrisk", "Take it with food.")                             # weights renormalised, not penalised
    assert no_verifier.score == 1.0 and "verifier" not in no_verifier.signals
    assert assess("highrisk", "Take it with food.", verdict=True, verifier_score=0.5).score == pytest.approx(0.7)
    assert assess("moderate", "Warsaw").signals.keys() == {"well_formed"}               # no context: nothing to be grounded in


def test_auroc():
    assert auroc([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == 1.0
    assert auroc([0.1, 0.2, 0.8, 0.9], [True, True, False, False]) == 0.0
    assert auroc([0.5, 0.5], [True, False]) == 0.5
    assert auroc([0.5, 0.6], [True, True]) is None


def test_policy_loads_confidence_block_and_rejects_bad_values(tmp_path):
    pol = load_policy(REPO / "router.yaml")
    assert pol.confidence.enabled and pol.confidence.max_escalations >= 1
    assert set(pol.confidence.thresholds) == {"easy", "moderate", "reasoning", "highrisk", "general"}
    bad = RouterPolicy()
    bad.confidence.thresholds["moderate"] = 1.5
    with pytest.raises(ValueError, match="bad confidence policy"):
        bad.validate()
    f = tmp_path / "p.yaml"
    f.write_text("confidence: {enabled: false}\n")
    assert load_policy(f).confidence.enabled is False


# -- executor: confidence-driven escalation ------------------------------------------------------------
class PerModelBackend:
    """Replies depend on which model is called, so a small/medium answer can be bad and the large one good."""

    def __init__(self, by_model: dict[str, str], default="ok", done_reason=None):
        self.by_model, self.default, self.done_reason, self.calls = by_model, default, done_reason, []

    def chat(self, model, messages, options, keep_alive=None, fmt=None, think=None, want_logprobs=False):
        self.calls.append(model)
        meta = {"done_reason": self.done_reason} if self.done_reason else {}
        return RawResponse(text=self.by_model.get(model, self.default), tokens_in=10, tokens_out=5, total_ms=100.0,
                           load_ms=0.0, gen_ms=50.0, mean_logprob=None, meta=meta)


class FixedRetriever:
    def __init__(self, text=CTX, sim=0.6):
        self.text, self.sim = text, sim
        self.embedder = type("E", (), {"embed_documents": lambda self, t: [[0.0] for _ in t]})()

    def search_with_vec(self, query, k=3):
        hits = [Hit(f"p{i}", self.text, self.sim - 0.01 * i) for i in range(k)]
        node = CallResult(output="[]", slot="retriever", model="all-minilm", latency_ms=7.0, tokens_in=5, tokens_out=0,
                          cost_proxy=0.5, confidence_signals=ConfidenceSignals(retrieval_top_sim=hits[0].score))
        return hits, node, [0.0]

    def search(self, query, k=3):
        hits, node, _ = self.search_with_vec(query, k)
        return hits, node


@pytest.fixture
def cfg(tmp_path):
    return load_config(REPO / "models.yaml", measurements_path=tmp_path / "none.json")


def router_for(cfg, by_model, policy=None, text=CTX, sim=0.6, done_reason=None):
    names = {s: cfg.slots[s].name for s in ("small", "medium", "large")}
    be = PerModelBackend({names[s]: v for s, v in by_model.items()}, done_reason=done_reason)
    router = NeuroRouter(ModelClient(cfg, be, tracker=Tracker()), FixedRetriever(text, sim), policy or RouterPolicy(), use_cache=False)
    return router, be, names


Q_MOD = "Which city is the capital of Poland and the longest river there?"


def test_ungrounded_medium_answer_escalates_to_large_and_the_large_answer_is_returned(cfg):
    router, be, n = router_for(cfg, {"medium": "Krakow", "large": "Warsaw"})
    out = router.answer(Q_MOD, qid="a")
    assert out.gate.bucket == "moderate"
    assert be.calls == [n["medium"], n["large"]]
    assert out.output == "Warsaw" and out.exec.answered_by == "large" and out.exec.escalations == 1
    assert out.exec.stop_reason == "confidence_passed"
    assert [a["slot"] for a in out.exec.attempts] == ["medium", "large"] and out.exec.attempts[0]["score"] < 0.6 <= out.exec.attempts[1]["score"]
    assert out.trace.latency_ms == pytest.approx(7.0 + 100.0 + 100.0)                 # the escalation is paid for and traced
    assert [s.get("escalated_from") for s in out.exec.steps if s["kind"] == "generate"] == [None, "medium"]

def test_an_abstaining_medium_answer_escalates(cfg):
    router, be, n = router_for(cfg, {"medium": "The context does not mention the capital of Poland.", "large": "Warsaw"})
    out = router.answer(Q_MOD)
    assert be.calls == [n["medium"], n["large"]] and out.output == "Warsaw" and out.exec.attempts[0]["signals"]["grounded"] == 0.0

def test_confident_first_answer_never_escalates(cfg):
    router, be, n = router_for(cfg, {"medium": "Warsaw"})
    out = router.answer(Q_MOD)
    assert be.calls == [n["medium"]] and out.exec.escalations == 0 and out.exec.stop_reason == "confidence_passed"
    assert out.exec.confidence > 0.9


def test_top_of_ladder_when_the_large_model_is_also_unsure_and_the_better_attempt_wins(cfg):
    router, be, n = router_for(cfg, {"medium": "Krakow", "large": "The Vistula is the longest river in Europe"})
    out = router.answer(Q_MOD)
    assert be.calls == [n["medium"], n["large"]] and out.exec.stop_reason == "top_of_ladder"
    assert out.exec.answered_by == "large"                                             # 0.4-capped overlap beats zero overlap
    router, be, n = router_for(cfg, {"medium": "The Vistula is the longest river in Europe", "large": "Krakow"})
    out = router.answer(Q_MOD)
    assert out.exec.stop_reason == "top_of_ladder" and out.exec.answered_by == "medium" and out.output.startswith("The Vistula")


def test_max_escalations_zero_scores_but_never_reruns(cfg):
    pol = RouterPolicy()
    pol.confidence.max_escalations = 0
    router, be, _ = router_for(cfg, {"medium": "Krakow", "large": "Warsaw"}, policy=pol)
    out = router.answer(Q_MOD)
    assert len(be.calls) == 1 and out.exec.stop_reason == "max_escalations" and out.exec.confidence < 0.6


def test_disabled_confidence_restores_plan_complete_and_no_scores(cfg):
    pol = RouterPolicy(confidence=ConfidencePolicy(enabled=False))
    router, be, _ = router_for(cfg, {"medium": "Krakow", "large": "Warsaw"}, policy=pol)
    out = router.answer(Q_MOD)
    assert len(be.calls) == 1 and out.exec.stop_reason == "plan_complete" and out.exec.confidence is None and out.exec.attempts == []
    assert out.plan.min_confidence == 0.0


def test_budget_gates_the_start_of_an_escalation(cfg):
    pol = RouterPolicy()
    pol.plans["moderate"] = PlanSpec("medium", 150, k=3)       # retrieval 7 ms + medium 100 ms = 107 < 150: one more step may start
    router, be, _ = router_for(cfg, {"medium": "Krakow", "large": "Warsaw"}, policy=pol)
    assert router.answer(Q_MOD).exec.escalations == 1
    pol.plans["moderate"] = PlanSpec("medium", 100, k=3)       # 107 >= 100: spent
    router, be, _ = router_for(cfg, {"medium": "Krakow", "large": "Warsaw"}, policy=pol)
    out = router.answer(Q_MOD)
    assert len(be.calls) == 1 and out.exec.stop_reason == "budget_exhausted" and out.exec.escalations == 0


def test_step_cap_stops_escalation(cfg):
    pol = RouterPolicy(max_steps=2)                             # retrieve + generate already use both steps
    router, be, _ = router_for(cfg, {"medium": "Krakow", "large": "Warsaw"}, policy=pol)
    out = router.answer(Q_MOD)
    assert len(be.calls) == 1 and out.exec.stop_reason == "max_steps"


def test_truncated_chain_of_thought_is_malformed_and_escalates(cfg):
    gsm = ("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
           "How many clips did Natalia sell altogether in April and May?")
    router, be, n = router_for(cfg, {"medium": "First she sold 48, then half of that, which is", "large": "48 + 24 = 72. Answer: 72"})
    out = router.answer(gsm)
    assert out.gate.bucket == "reasoning" and be.calls == [n["medium"], n["large"]]    # no 'Answer:' line -> malformed
    assert out.output.endswith("Answer: 72") and out.exec.attempts[0]["vetoes"] == ["malformed"]
    router, be, n = router_for(cfg, {"medium": "Answer: 72"}, done_reason="length")    # cut off at the token limit
    assert router.answer(gsm).exec.escalations >= 1


def test_escalation_starts_from_the_plan_slot_and_the_risk_floor_is_respected(cfg):
    pol = RouterPolicy()
    pol.plans["easy"] = PlanSpec("small", 3000)
    router, be, n = router_for(cfg, {"small": "", "medium": "Hello!"}, policy=pol)
    router.gate.easy_protos = type("P", (), {"max_sim": lambda self, qv: 0.9})()
    out = router.answer("Good morning!")
    assert out.gate.bucket == "easy" and be.calls == [n["small"], n["medium"]]          # empty small answer -> medium
    assert out.exec.answered_by == "medium" and out.output == "Hello!"


def test_verifier_disagreement_escalates_a_high_risk_answer(cfg):
    pol = RouterPolicy(verify_on_risk=True)
    names = {s: cfg.slots[s].name for s in ("small", "medium", "large")}

    class Be(PerModelBackend):
        def chat(self, model, messages, options, keep_alive=None, fmt=None, **kw):
            if fmt:                                                                      # the verifier call (large weights)
                self.calls.append("verifier")
                return RawResponse(text='{"verdict":"disagree","score":0.2,"reason":"unsafe"}', tokens_in=5, tokens_out=5,
                                   total_ms=100.0)
            return super().chat(model, messages, options, keep_alive, fmt)

    be = Be({names["medium"]: "Sure, take as much as you like.", names["large"]: "Check the label and ask a pharmacist."})
    router = NeuroRouter(ModelClient(load_config(REPO / "models.yaml", measurements_path=Path("/nonexistent")), be, tracker=Tracker()),
                         FixedRetriever(sim=0.1), pol, use_cache=False)
    out = router.answer("Should I take my ibuprofen with food?")
    assert out.gate.bucket == "highrisk" and out.exec.verdict is False
    assert be.calls == [names["medium"], "verifier", names["large"]]
    assert out.exec.attempts[0]["vetoes"] == ["verifier_disagrees"] and out.exec.escalations == 1
    assert out.exec.answered_by == "large" and out.exec.stop_reason == "confidence_passed"
    assert "verifier" not in out.exec.attempts[1]["signals"]                             # the verifier only saw the first answer


def test_escalation_report_counts_rescues_harm_and_flags():
    from neuroroute.eval.pipelines import PipelineResult
    from neuroroute.eval.router_eval import escalation_report

    def res(qid, correct, attempts, min_conf=0.6, esc=None, stop="confidence_passed"):
        return PipelineResult(qid=qid, bucket="moderate", split="dev", pipeline="neuroroute", correct=correct, output="",
                              latency_ms=1.0, cost_proxy=1.0, tokens_in=1, tokens_out=1, cold=False, load_ms=0.0, cached=True,
                              extra={"attempts": attempts, "min_confidence": min_conf,
                                     "escalations": len(attempts) - 1 if esc is None else esc, "stop_reason": stop})

    a = lambda slot, score, ok: {"slot": slot, "score": score, "correct": ok, "vetoes": []}  # noqa: E731
    rs = [res("r", True, [a("medium", 0.3, False), a("large", 0.9, True)]),           # rescued
          res("h", False, [a("medium", 0.4, True), a("large", 0.8, False)]),          # harmed
          res("ok1", True, [a("medium", 0.95, True)]), res("ok2", True, [a("medium", 0.9, True)]),
          res("miss", False, [a("medium", 0.9, False)])]                              # wrong but confident: not flagged
    text = "\n".join(escalation_report(rs))
    assert "flagged below the bar: 1/2 wrong first answers, 1/3 correct ones" in text
    assert "escalated 2/5 queries: rescued 1, harmed 1, unchanged 0" in text