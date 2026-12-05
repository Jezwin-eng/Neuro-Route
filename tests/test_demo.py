"""Demo logic (app/demo_logic.py): the router and fixed pipelines side by side, with fake models. No Streamlit needed."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "app"))

import demo_logic as dl  # noqa: E402
from neuroroute.clients import ModelClient, Tracker, load_config  # noqa: E402
from neuroroute.eval.dataset import Query  # noqa: E402
from neuroroute.planner.plan import RouterPolicy  # noqa: E402
from neuroroute.router import NeuroRouter  # noqa: E402
from test_router import GSM, FakeBackend, FakeRetriever  # noqa: E402


@pytest.fixture
def system(tmp_path):
    cfg = load_config(REPO / "models.yaml", measurements_path=tmp_path / "none.json")

    def text(messages, fmt):
        return '{"verdict": "agree", "score": 0.9, "reason": "ok"}' if fmt else "Answer: 72"

    client = ModelClient(cfg, FakeBackend(text), tracker=Tracker())
    ret = FakeRetriever(0.1)
    return client, ret, NeuroRouter(client, ret, RouterPolicy(), use_cache=False)


def test_router_side_reports_gate_plan_confidence_and_correctness(system):
    client, ret, router = system
    ref = Query(id="g", bucket="reasoning", question=GSM, kind="numeric", gold={"value": 72})
    side, res = dl.run_router_side(router, GSM, ref)
    assert side.correct is True and side.answer == "Answer: 72"
    d = side.detail
    assert d["bucket"] == "reasoning" and d["stop_reason"] == "confidence_passed" and d["attempts"]
    assert side.latency_ms > 0 and side.cost > 0 and side.nodes and side.nodes[0]["slot"] != ""
    free, _ = dl.run_router_side(router, GSM)
    assert free.correct is None                                    # no reference answer for free text


@pytest.mark.parametrize("name,n_nodes", [("always-medium (one model, closed-book)", 1), ("always-large (one model, closed-book)", 1),
                                          ("RAG + medium", 2), ("full pipeline (RAG + large + verifier)", 3)])
def test_fixed_sides_trace_every_node_and_restore_the_tracker(system, name, n_nodes):
    client, ret, _ = system
    q = Query(id="g", bucket="reasoning", question=GSM, kind="numeric", gold={"value": 72})
    side = dl.run_fixed_side(client, ret, name, q)
    assert len(side.nodes) == n_nodes and side.correct is True and side.latency_ms > 0
    assert "end" not in client.tracker.__dict__                    # the capture hook is removed again
    if n_nodes == 3:
        assert side.detail["verifier_agrees"] is True


def test_free_text_fixed_query_borrows_only_the_prompt_style():
    assert dl.fixed_query_for("q", "reasoning").bucket == "reasoning"
    assert dl.fixed_query_for("q", "moderate").bucket == "moderate"
    assert dl.fixed_query_for("q", "highrisk").bucket == "easy"
    assert dl.fixed_query_for("q", "general").kind == "nonempty"


def test_ratio_and_examples_order(tmp_path):
    assert dl.ratio(1.0, 4.0) == 0.25 and dl.ratio(1.0, 0.0) is None
    rows = [{"id": i, "bucket": "easy", "question": "q", "kind": "nonempty", "gold": {}} for i in ("easy-01", "easy-02", "easy-03")]
    p = tmp_path / "dev.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    assert [q.id for q in dl.load_dev_examples(p)][0] == "easy-02"      # featured first