"""Ablations (policy changes) and the report script (loading, shared queries, tables)."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from neuroroute.eval.ablations import ABLATIONS, apply_ablation
from neuroroute.planner.plan import load_policy

ROOT = Path(__file__).resolve().parents[1]


def _load_report():
    spec = importlib.util.spec_from_file_location("make_report", ROOT / "scripts/make_report.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_report"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_every_ablation_changes_exactly_what_it_says():
    base = load_policy()
    p = load_policy(); apply_ablation(p, "no-escalation"); assert p.confidence.max_escalations == 0
    p = load_policy(); apply_ablation(p, "no-small"); assert p.plans["easy"].slot == "medium" and base.plans["easy"].slot == "small"
    p = load_policy(); apply_ablation(p, "moderate-large"); assert p.plans["moderate"].slot == "large"
    p = load_policy(); apply_ablation(p, "verify-risk"); assert p.plans["highrisk"].verify and not base.plans["highrisk"].verify
    p = load_policy(); apply_ablation(p, "rules-only-gate"); assert p.risk_exemplars == "" and p.easy_exemplars == ""
    for name, ab in ABLATIONS.items():
        assert ab.description and ab.prediction, name


def test_ablated_policies_still_validate():
    for name in ABLATIONS:
        p = load_policy()
        apply_ablation(p, name)
        p.validate({"small", "medium", "large", "verifier"})


def test_unknown_ablation_rejected():
    with pytest.raises(KeyError):
        apply_ablation(load_policy(), "nope")


def test_empty_exemplar_path_disables_check():
    from neuroroute.router import make_gate

    class Emb:
        def embed(self, texts):                       # never called: both checks are off
            raise AssertionError
    class R:
        embedder = Emb()
    p = load_policy(); apply_ablation(p, "rules-only-gate")
    g = make_gate(R(), None, p)
    assert g.risk_protos is None and g.easy_protos is None


def _write(d: Path, name: str, pipeline: str, split: str, correct, lat, extra=None, limit=None):
    rows = [{"qid": f"q{i}", "bucket": ["easy", "reasoning", "moderate", "highrisk"][i % 4], "pipeline": pipeline,
             "correct": c, "latency_ms": lat, "cost_proxy": 10.0 * (i + 1), "extra": extra or {}} for i, c in enumerate(correct)]
    (d / name).write_text(json.dumps({"split": split, "pipeline": pipeline, "limit": limit, "results": rows}))


def test_report_loads_labels_and_skips_partial_runs(tmp_path):
    mr = _load_report()
    ok = [True] * 8
    _write(tmp_path, "baseline_medium_dev.json", "always-medium", "dev", ok, 100)
    _write(tmp_path, "pipeline_rag-medium_dev.json", "rag-medium", "dev", ok, 120)
    _write(tmp_path, "pipeline_neuroroute_dev.json", "neuroroute", "dev", ok, 80,
           {"pred_bucket": "easy", "plan": "easy:small", "stop_reason": "confidence_passed", "escalations": 0})
    _write(tmp_path, "pipeline_neuroroute_dev_noesc.json", "neuroroute", "dev", ok[:-1] + [False], 80)
    _write(tmp_path, "pipeline_neuroroute_dev_abl-no-small.json", "neuroroute", "dev", ok, 90)
    _write(tmp_path, "pipeline_neuroroute_dev_live.json", "neuroroute", "dev", ok, 95)
    _write(tmp_path, "pipeline_neuroroute_dev_live_noesc.json", "neuroroute", "dev", ok, 85)
    _write(tmp_path, "pipeline_neuroroute_dev_limit8.json", "neuroroute", "dev", ok, 1, limit=8)
    _write(tmp_path, "pipeline_neuroroute_test.json", "neuroroute", "test", ok, 1)
    runs = mr.load_runs(tmp_path, "dev")
    assert sorted(runs) == ["always-medium", "neuroroute", "neuroroute_abl-no-small", "neuroroute_live",
                            "neuroroute_live_noesc", "neuroroute_noesc", "rag-medium"]
    names = ("neuroroute", "neuroroute_live", "neuroroute_noesc", "neuroroute_abl-no-small", "neuroroute_live_noesc", "rag-medium")
    assert [mr.kind_of(n) for n in names] == ["neuroroute", "neuroroute", "ablation", "ablation", "ablation", "fixed"]
    assert [mr.short_name(n) for n in names] == ["neuroroute", "neuroroute (live)", "abl: no-escalation", "abl: no-small",
                                                 "abl: no-escalation (live)", "rag-medium"]
    ids = mr.restrict_to_reference(runs, 'neuroroute')[1]
    rows = mr.summarise(runs, ids)
    by = {r["name"]: r for r in rows}
    assert by["neuroroute"]["acc"][0] == 1.0 and by["neuroroute_noesc"]["acc"][0] == 7 / 8
    assert by["neuroroute"]["per_bucket"]["highrisk"] == 1.0
    table = "\n".join(mr.md_table(rows, len(ids)))
    assert "neuroroute_noesc" in table and "n = 8" in table
    paired = "\n".join(mr.paired_lines(runs, ids, "neuroroute"))
    assert "always-medium" in paired and "-20" in paired       # 80 ms vs 100 ms
    assert "gate accuracy" in "\n".join(mr.traffic_lines(runs["neuroroute"], ids))




def test_partial_systems_are_left_out_not_allowed_to_shrink_n(tmp_path):
    mr = _load_report()
    _write(tmp_path, "pipeline_neuroroute_dev.json", "neuroroute", "dev", [True] * 8, 80)
    _write(tmp_path, "baseline_medium_dev.json", "always-medium", "dev", [True] * 8, 100)
    _write(tmp_path, "pipeline_calc-medium_dev.json", "calc-medium", "dev", [True] * 3, 50)      # covers 3 of 8 queries
    runs, ids, partial = mr.restrict_to_reference(mr.load_runs(tmp_path, "dev"), "neuroroute")
    assert len(ids) == 8 and sorted(runs) == ["always-medium", "neuroroute"] and partial == {"calc-medium": 3}