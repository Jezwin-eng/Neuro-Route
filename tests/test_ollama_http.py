"""End-to-end check of the real HTTP path and scripts/measure.py against a mock Ollama server."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import yaml

from neuroroute.clients import BackendError, ModelClient, OllamaBackend, load_config

REPO = Path(__file__).resolve().parents[1]

# tokens/s the mock reports per model; GPU models "load" for 1.5 s when switched in
RATES = {"qwen3:1.7b": 20.0, "qwen3:4b": 40.0, "qwen3:8b": 25.0}
GPU_MODELS = {"qwen3:4b", "qwen3:8b"}


class MockOllama(BaseHTTPRequestHandler):
    loaded: dict[str, bool] = {}   # model -> resident

    def log_message(self, *a):  # silence
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._send({"models": [{"name": n} for n in RATES]})
        elif self.path == "/api/version":
            self._send({"version": "0.0-mock"})
        elif self.path == "/api/ps":
            size = 5_000_000_000
            self._send({"models": [
                {"name": m, "size": size, "size_vram": size if m in GPU_MODELS else 0}
                for m in MockOllama.loaded
            ]})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        n = int(self.headers["Content-Length"])
        req = json.loads(self.rfile.read(n))
        if self.path != "/api/chat":
            return self._send({"error": "not found"}, 404)
        model = req["model"]
        if model not in RATES:
            return self._send({"error": f"model '{model}' not found"}, 404)
        load_ns = 0
        if model not in MockOllama.loaded:
            load_ns = 1_500_000_000
            if model in GPU_MODELS:  # one heavy GPU model at a time
                for m in [m for m in MockOllama.loaded if m in GPU_MODELS]:
                    del MockOllama.loaded[m]
            MockOllama.loaded[model] = True
        out_tokens = 100
        resp = {
            "message": {"role": "assistant", "content": "<think>x</think>mock answer"},
            "prompt_eval_count": 15, "prompt_eval_duration": 10_000_000,
            "eval_count": out_tokens, "eval_duration": int(out_tokens / RATES[model] * 1e9),
            "load_duration": load_ns, "done_reason": "stop",
        }
        if req.get("logprobs"):
            resp["logprobs"] = [{"logprob": -0.5}, {"logprob": -1.5}]
        self._send(resp)


@pytest.fixture
def server():
    MockOllama.loaded = {}
    srv = HTTPServer(("127.0.0.1", 0), MockOllama)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()

MOCK_NAMES = {"small": "qwen3:1.7b", "medium": "qwen3:4b", "large": "qwen3:8b"}   # what the mock server knows

def test_backend_roundtrip_parses_durations(server, tmp_path):
    cfg = load_config(REPO / "models.yaml", measurements_path=tmp_path / "none.json")
    cfg.slots["large"].name = MOCK_NAMES["large"]        # independent of what models.yaml currently uses
    r = ModelClient(cfg, OllamaBackend(server)).generate("large", "hi")
    assert r.output == "mock answer"
    assert r.tokens_in == 15 and r.tokens_out == 100
    assert r.load_ms == pytest.approx(1500.0) and r.cold
    assert r.tok_per_s == pytest.approx(100 / (0.01 + 4.0), rel=1e-3)


def test_unreachable_server_gives_helpful_error():
    with pytest.raises(BackendError, match="ollama serve"):
        OllamaBackend("http://127.0.0.1:9", timeout_s=2).list_models()


def test_missing_model_gives_pull_hint(server):
    with pytest.raises(BackendError, match="ollama pull"):
        OllamaBackend(server).chat("nope:1b", [{"role": "user", "content": "x"}], {})


def test_measure_script_end_to_end(server, tmp_path):
    raw = yaml.safe_load((REPO / "models.yaml").read_text())
    raw["runtime"]["ollama_url"] = server
    for slot, name in MOCK_NAMES.items():                 # independent of what models.yaml currently uses
        raw["slots"][slot]["name"] = name
    cfg_path = tmp_path / "models.yaml"
    cfg_path.write_text(yaml.safe_dump(raw))
    out = tmp_path / "measurements.json"
    p = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "measure.py"), "--config", str(cfg_path),
         "--out", str(out), "--runs", "2", "--swaps", "3"],
        capture_output=True, text=True, timeout=60,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    m = json.loads(out.read_text())
    assert m["models"]["qwen3:8b"]["tok_per_s"] == pytest.approx(100 / 4.01 * 1.0, rel=0.02)
    assert m["models"]["qwen3:1.7b"]["residency"]["gpu_fraction"] == 0.0     # CPU slot
    assert m["models"]["qwen3:4b"]["residency"] is None or m["models"]["qwen3:4b"]["residency"]["gpu_fraction"] in (0.0, 1.0)
    assert m["swap"]["pair"] == ["qwen3:4b", "qwen3:8b"]
    assert m["swap"]["mean_s"] == pytest.approx(1.5, abs=0.01)
    assert m["logprobs_supported"] is True

    # measurements are picked up by the config loader, keyed by model name
    cfg = load_config(cfg_path, measurements_path=out)
    assert cfg.slots["large"].measured_tok_s == m["models"]["qwen3:8b"]["tok_per_s"]
    assert cfg.runtime.swap_penalty_s == pytest.approx(1.5, abs=0.01)
