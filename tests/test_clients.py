"""Phase 0 tests. A fake backend stands in for Ollama, so these run anywhere."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from neuroroute.clients import ModelClient, RawResponse, ResponseCache, Tracker, load_config
from neuroroute.clients.cost import base_cost, swap_cost
from neuroroute.clients.hardware import check_slots
from neuroroute.clients.ollama import _mean_logprob

REPO = Path(__file__).resolve().parents[1]


class FakeBackend:
    def __init__(self, **defaults):
        self.calls: list[dict] = []
        self.defaults = dict(text="hello", tokens_in=10, tokens_out=20, total_ms=500.0,
                             load_ms=0.0, gen_ms=400.0, mean_logprob=None)
        self.defaults.update(defaults)

    def chat(self, model, messages, options, keep_alive=None, fmt=None, think=None, want_logprobs=False):
        self.calls.append({"model": model, "messages": messages, "options": options,
                           "fmt": fmt, "think": think})
        return RawResponse(**self.defaults)


@pytest.fixture
def cfg(tmp_path):
    return load_config(REPO / "models.yaml", measurements_path=tmp_path / "none.json")


# -- cost -----------------------------------------------------------------------------
def test_base_cost_formula():
    assert base_cost(100, 50, 4.0, 0.1, 1.0) == pytest.approx((100 * 0.1 + 50 * 1.0) * 4.0)


def test_swap_cost_converts_seconds_to_token_units():
    # 2 s of loading, valued at 50 tok/s, w_out=1, 8B -> 2*50*1*8 = 800
    assert swap_cost(2000, 50.0, 8.0, 1.0) == pytest.approx(800.0)
    assert swap_cost(2000, None, 8.0, 1.0) == 0.0
    assert swap_cost(0, 50.0, 8.0, 1.0) == 0.0


# -- ModelClient ----------------------------------------------------------------------
def test_generate_result_fields_and_cost(cfg):
    be = FakeBackend(text="<think>hmm</think>\nAnswer.", tokens_in=100, tokens_out=50)
    r = ModelClient(cfg, be).generate("large", "q")
    assert r.output == "Answer."
    assert r.meta["think_stripped"] is True
    assert r.tokens_in == 100 and r.tokens_out == 50 and r.latency_ms == 500.0
    assert r.cost_proxy == pytest.approx(base_cost(100, 50, 8.0, 0.1, 1.0))
    assert r.tok_per_s == pytest.approx(50 / 0.4)
    assert r.cold is False


def test_cpu_slot_forces_num_gpu_zero_and_gpu_slot_does_not(cfg):
    be = FakeBackend()
    c = ModelClient(cfg, be)
    c.generate("small", "q")
    c.generate("large", "q")
    assert be.calls[0]["options"]["num_gpu"] == 0
    assert "num_gpu" not in be.calls[1]["options"]
    assert be.calls[0]["options"]["num_ctx"] == 4096


def test_cold_load_adds_priced_swap_cost(cfg):
    be = FakeBackend(load_ms=2000.0, tokens_out=40, gen_ms=1000.0)  # 40 tok/s observed
    r = ModelClient(cfg, be).generate("large", "q")
    assert r.cold is True
    expected = base_cost(10, 40, 8.0, 0.1, 1.0) + swap_cost(2000, 40.0, 8.0, 1.0)
    assert r.cost_proxy == pytest.approx(expected)
    assert r.meta["swap_cost"] > 0


def test_small_load_below_threshold_is_not_a_swap(cfg):
    r = ModelClient(cfg, FakeBackend(load_ms=30.0)).generate("large", "q")
    assert r.cold is False and "swap_cost" not in r.meta


def test_schema_is_passed_through(cfg):
    be = FakeBackend()
    ModelClient(cfg, be).generate("small", "q", schema={"type": "object"})
    assert be.calls[0]["fmt"] == {"type": "object"}


def test_verifier_uses_large_weights_but_keeps_its_own_slot_label(cfg):
    be = FakeBackend()
    r = ModelClient(cfg, be).generate("verifier", "check this")
    assert be.calls[0]["model"] == cfg.slots["large"].name
    assert r.slot == "verifier"


def test_unterminated_think_block_is_flagged_not_leaked(cfg):
    r = ModelClient(cfg, FakeBackend(text="<think>still reasoning and ran out of tokens")).generate("large", "q")
    assert r.output == "" and r.meta["think_unterminated"] is True


def test_config_paths_resolve_against_repo_root_not_cwd(cfg):
    assert cfg.resolve_path("data/cache/x.sqlite") == REPO / "data/cache/x.sqlite"


# -- cache ----------------------------------------------------------------------------
def test_cache_hit_skips_backend_and_keeps_original_numbers(cfg):
    be = FakeBackend(total_ms=777.0)
    c = ModelClient(cfg, be, cache=ResponseCache(":memory:"))
    a = c.generate("large", "same prompt", use_cache=True)
    b = c.generate("large", "same prompt", use_cache=True)
    assert len(be.calls) == 1
    assert b.cached and not a.cached
    assert b.latency_ms == 777.0 and b.cost_proxy == a.cost_proxy and b.output == a.output


def test_cache_misses_on_changed_prompt_params_or_model(cfg):
    be = FakeBackend()
    c = ModelClient(cfg, be, cache=ResponseCache(":memory:"))
    c.generate("large", "p1", use_cache=True)
    c.generate("large", "p2", use_cache=True)                    # new prompt
    c.generate("large", "p1", max_new_tokens=64, use_cache=True)  # new params
    c.generate("medium", "p1", use_cache=True)                   # new model
    assert len(be.calls) == 4


def test_cache_not_used_unless_requested(cfg):
    be = FakeBackend()
    c = ModelClient(cfg, be, cache=ResponseCache(":memory:"))
    c.generate("large", "p")
    c.generate("large", "p")
    assert len(be.calls) == 2


def test_cache_invalidate_model(cfg):
    cache = ResponseCache(":memory:")
    c = ModelClient(cfg, FakeBackend(), cache=cache)
    c.generate("large", "p", use_cache=True)
    assert cache.invalidate_model(cfg.slots["large"].name) == 1


# -- tracker --------------------------------------------------------------------------
def test_tracker_totals_and_jsonl(cfg, tmp_path):
    tr = Tracker(tmp_path)
    c = ModelClient(cfg, FakeBackend(total_ms=100.0, tokens_in=10, tokens_out=10, load_ms=1000.0, gen_ms=100.0), tracker=tr)
    tr.begin("q1")
    c.generate("small", "a")
    c.generate("large", "b")
    t = tr.end()
    assert t.latency_ms == 200.0 and t.tokens_out == 20
    assert t.swap_ms == 2000.0  # both calls were cold in this fake
    line = json.loads((tmp_path / "traces.jsonl").read_text().splitlines()[0])
    assert line["query_id"] == "q1" and len(line["nodes"]) == 2


# -- config + measurements ------------------------------------------------------------
def test_measurements_merge_and_staleness(tmp_path):
    base = load_config(REPO / "models.yaml", measurements_path=tmp_path / "none.json")
    med, lar = base.slots["medium"].name, base.slots["large"].name   # whatever models.yaml currently names
    m = tmp_path / "m.json"
    m.write_text(json.dumps({
        "models": {lar: {"tok_per_s": 33.3}},
        "swap": {"pair": [med, lar], "mean_s": 1.5},
    }))
    cfg = load_config(REPO / "models.yaml", measurements_path=m)
    assert cfg.slots["large"].measured_tok_s == 33.3 and not cfg.slots["large"].measurement_stale
    assert cfg.slots["small"].measurement_stale          # measured other models, not this one
    assert cfg.runtime.swap_penalty_s == 1.5


def test_swap_measurement_ignored_when_a_model_changed(tmp_path):
    m = tmp_path / "m.json"
    m.write_text(json.dumps({"swap": {"pair": ["other:4b", "qwen3:8b"], "mean_s": 1.5}}))
    cfg = load_config(REPO / "models.yaml", measurements_path=m)
    assert cfg.runtime.swap_penalty_s is None


def test_missing_slot_field_is_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("slots:\n  small:\n    name: x\n    device: cpu\n")
    with pytest.raises(ValueError, match="missing fields"):
        load_config(p, measurements_path=tmp_path / "none.json")


# -- hardware checks ------------------------------------------------------------------
def test_default_lineup_has_no_errors(cfg):
    assert [f for f in check_slots(cfg) if f.level == "ERROR"] == []


def test_8b_on_6gb_is_borderline_warning_not_error(cfg):
    # Q4 8B + 4k KV is right at the limit of a 6 GB card: must be flagged, but measured.
    warns = [f for f in check_slots(cfg) if f.level == "WARN" and f.slot == "large"]
    assert warns and "spill" in warns[0].message


def test_14b_on_6gb_gpu_is_an_error(cfg):
    cfg.slots["large"].size_weight = 14.0
    errs = [f for f in check_slots(cfg) if f.level == "ERROR" and f.slot == "large"]
    assert errs and "exceeds usable VRAM" in errs[0].message


def test_large_ctx_over_limit_is_an_error(cfg):
    cfg.slots["large"].ctx = 8192
    assert any(f.level == "ERROR" and "ctx" in f.message for f in check_slots(cfg))


def test_big_cpu_model_warns(cfg):
    cfg.slots["small"].size_weight = 7.0
    assert any(f.level == "WARN" and f.slot == "small" for f in check_slots(cfg))


def test_stale_measurement_warns(tmp_path):
    m = tmp_path / "m.json"
    m.write_text(json.dumps({"models": {"somethingelse": {"tok_per_s": 1}}}))
    cfg = load_config(REPO / "models.yaml", measurements_path=m)
    assert any(f.level == "WARN" and "re-run" in f.message for f in check_slots(cfg))


# -- logprob parsing ------------------------------------------------------------------
def test_mean_logprob_none_when_absent_and_mean_when_present():
    assert _mean_logprob({}) is None
    assert _mean_logprob({"logprobs": [{"logprob": -1.0}, {"logprob": -3.0}]}) == pytest.approx(-2.0)
