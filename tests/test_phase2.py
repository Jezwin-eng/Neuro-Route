"""Phase 2 tests: retriever, calculator tool, verifier, retrieval/calculator pipelines."""

from __future__ import annotations

import json
import threading
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from neuroroute.clients import ModelClient, OllamaBackend, RawResponse, ResponseCache, load_config
from neuroroute.components.retriever import Embedder, Retriever
from neuroroute.components.tools import CalcError, format_number, run_program
from neuroroute.components.verifier import parse_verdict, verify_answer
from neuroroute.eval.dataset import Query
from neuroroute.eval.pipelines import run_calc, run_rag

REPO = Path(__file__).resolve().parents[1]
DIM = 64


def _vec(text: str) -> list[float]:
    v = [0.0] * DIM
    t = text.lower()
    for i in range(len(t) - 2):
        v[zlib.crc32(t[i:i + 3].encode()) % DIM] += 1.0
    return v


class FakeEmbedBackend:
    def __init__(self):
        self.calls: list[tuple[list[str], dict]] = []

    def embed(self, model, inputs, options=None, keep_alive=None):
        self.calls.append((list(inputs), dict(options or {})))
        return [_vec(t) for t in inputs], sum(len(t.split()) for t in inputs), 3.0


PASSAGES = [
    {"id": "p1", "title": "Rivers", "text": "The Vistula is the longest river in Poland and flows through Warsaw."},
    {"id": "p2", "title": "Art", "text": "Leonardo da Vinci painted the Mona Lisa in Florence in the early sixteenth century."},
    {"id": "p3", "title": "Space", "text": "Jupiter is the largest planet in the solar system and has many moons."},
]


@pytest.fixture
def cfg(tmp_path):
    return load_config(REPO / "models.yaml", measurements_path=tmp_path / "none.json")


# -- embedder / retriever -------------------------------------------------------------
def test_embedder_caches_documents_forces_cpu_and_normalizes():
    be = FakeEmbedBackend()
    emb = Embedder(be, "all-minilm")
    a = emb.embed_documents(["alpha beta", "gamma delta"])
    b = emb.embed_documents(["alpha beta", "gamma delta"])
    assert len(be.calls) == 1 and a == b                         # second call served from cache
    assert be.calls[0][1] == {"num_gpu": 0}                      # CPU only
    assert sum(x * x for x in a[0]) == pytest.approx(1.0)        # L2-normalized
    q, tokens, ms = emb.embed_query("alpha beta")
    assert len(be.calls) == 2 and tokens == 2 and ms == 3.0      # queries are never cached


def test_retriever_ranks_the_right_passage_first_and_traces_a_node(cfg):
    r = Retriever(Embedder(FakeEmbedBackend(), "all-minilm"), PASSAGES)
    hits, node = r.search("Which river flows through Warsaw in Poland?", k=2)
    assert hits[0].id == "p1" and len(hits) == 2 and hits[0].score >= hits[1].score
    assert node.slot == "retriever" and node.latency_ms > 0 and node.cost_proxy > 0
    assert node.confidence_signals.retrieval_top_sim == pytest.approx(hits[0].score)
    assert json.loads(node.output)[0] == "p1"


def test_ollama_embed_http_roundtrip():
    seen = {}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.update(req)
            body = json.dumps({"embeddings": [[1.0, 0.0]] * len(req["input"]), "prompt_eval_count": 7}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        vecs, tokens, ms = OllamaBackend(f"http://127.0.0.1:{srv.server_port}").embed(
            "all-minilm", ["a", "b"], {"num_gpu": 0}, -1)
    finally:
        srv.shutdown()
    assert len(vecs) == 2 and tokens == 7 and ms >= 0
    assert seen["options"] == {"num_gpu": 0} and seen["keep_alive"] == -1 and seen["model"] == "all-minilm"


# -- calculator -----------------------------------------------------------------------
def test_program_with_assignments_and_answer_variable():
    assert run_program("a = 12 * 3\nb = a - 6\nanswer = b / 2") == (15.0, None)
    assert run_program("2 + 3 * 4") == (14.0, None)                  # last value when no `answer`
    assert run_program("```python\nx = 5\nanswer = round(x / 3, 2)\n```") == (1.67, None)
    assert run_program("answer = 6 \u00d7 7") == (42.0, None)
    val, err = run_program("answer = $1,5")  # malformed input must not raise
    assert val is None and err


@pytest.mark.parametrize("bad", [
    "__import__('os').system('echo hi')",
    "answer = open('/etc/passwd')",
    "x = ().__class__",
    "answer = 'a' * 5",
    "answer = [1,2,3]",
    "answer = 2 ** 1000",
    "answer = 10 ** 30",
    "answer = 1 / 0",
    "answer = y + 1",
    "lambda: 1",
    "answer = round(1, 2, 3, 4)",
    "round = 3",
    "",
])
def test_unsafe_or_invalid_programs_are_rejected_without_executing(bad):
    val, err = run_program(bad)
    assert val is None and err


def test_repeated_squaring_cannot_blow_up():
    prog = "x = 999999999\n" + "\n".join("x = x * x" for _ in range(25))
    val, err = run_program(prog)
    assert val is None and "too large" in err


def test_format_number():
    assert format_number(72.0) == "72" and format_number(12.5) == "12.5" and format_number(1 / 3) == "0.333333"


# -- verifier -------------------------------------------------------------------------
def test_parse_verdict_variants():
    v = parse_verdict('{"verdict": "agree", "score": 0.9, "reason": "ok"}')
    assert v.agree is True and v.score == 0.9
    v = parse_verdict('noise {"verdict": "Disagree", "score": 7, "reason": "x"} noise')
    assert v.agree is False and v.score == 1.0                      # clamped
    assert parse_verdict("not json").agree is None
    assert parse_verdict('{"verdict": "maybe"}').agree is None


class FnBackend:
    def __init__(self, fn):
        self.fn, self.calls = fn, []

    def chat(self, model, messages, options, keep_alive=None, fmt=None, think=None, want_logprobs=False):
        self.calls.append({"model": model, "messages": messages, "fmt": fmt})
        text = self.fn(model, messages, fmt)
        return RawResponse(text=text, tokens_in=30, tokens_out=12, total_ms=200.0, gen_ms=150.0)


def test_verify_answer_uses_schema_large_weights_and_sets_signal(cfg):
    be = FnBackend(lambda m, msgs, fmt: '{"verdict": "disagree", "score": 0.2, "reason": "wrong"}')
    client = ModelClient(cfg, be)
    v, node = verify_answer(client, "Capital of France?", "Berlin", "Paris is the capital of France.")
    assert v.agree is False and v.score == 0.2
    assert be.calls[0]["model"] == cfg.slots["large"].name and be.calls[0]["fmt"]["required"]
    assert "Berlin" in be.calls[0]["messages"][-1]["content"] and "Paris is the capital" in be.calls[0]["messages"][-1]["content"]
    assert node.slot == "verifier" and node.confidence_signals.verifier_agree == 0.2


# -- pipelines ------------------------------------------------------------------------
def _moderate_q():
    return Query(id="m1", bucket="moderate", question="Which river flows through Warsaw in Poland?",
                 kind="contains", gold={"answers": ["Vistula"]}, meta={"passage_id": "p1"})


def test_rag_pipeline_retrieves_answers_traces_and_verifies(cfg):
    def fn(model, msgs, fmt):
        if fmt:  # verifier call
            return '{"verdict": "agree", "score": 0.95, "reason": "supported"}'
        assert "Vistula is the longest river" in msgs[-1]["content"]      # retrieved context reached the model
        return "The Vistula."

    client = ModelClient(cfg, FnBackend(fn), cache=ResponseCache(":memory:"))
    retriever = Retriever(Embedder(FakeEmbedBackend(), "all-minilm"), PASSAGES)
    [res] = run_rag(client, retriever, [_moderate_q()], "large", k=2, verify=True)
    assert res.pipeline == "full" and res.correct
    assert res.extra["gold_in_topk"] is True and res.extra["verdict"] is True
    # latency/cost are the sum of retriever + large + verifier nodes
    assert res.latency_ms > 400 and res.cost_proxy > 0

    [small] = run_rag(client, retriever, [_moderate_q()], "small", k=2)
    assert small.pipeline == "rag-small"
    assert small.cost_proxy < res.cost_proxy                          # fewer nodes, smaller model


def test_calc_pipeline_runs_program_and_scores(cfg):
    q = Query(id="g1", bucket="reasoning", question="Sam has 3 apples and buys 4 more, then doubles them. How many?",
              kind="numeric", gold={"value": 14})
    ok = ModelClient(cfg, FnBackend(lambda m, msgs, f: "a = 3 + 4\nanswer = a * 2"))
    [res] = run_calc(ok, [q])
    assert res.correct and res.output == "Answer: 14" and res.extra["tool_error"] is None

    bad = ModelClient(cfg, FnBackend(lambda m, msgs, f: "I think the answer is 14."))
    [res] = run_calc(bad, [q])
    assert not res.correct and res.extra["tool_error"]                # failure is recorded, not hidden