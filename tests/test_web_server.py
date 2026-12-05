"""The pixel web app's server: real HTTP against a real server on a free port, with the same fake engines the other tests use.
Covers the pages, the local-only guards, uploads, one job at a time, results (text and audio), ranges and the failure paths."""

from __future__ import annotations

import http.client
import json
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import server as srv  # noqa: E402
import web_logic as wl  # noqa: E402
from neuroroute.multimodal.ingest import Limits  # noqa: E402
from neuroroute.multimodal.tools.asr import AsrResult  # noqa: E402
from test_pipeline import system  # noqa: E402
from test_tools import FakeAsr, seg  # noqa: E402

H = {"X-NeuroRoute": "1"}


@pytest.fixture()
def web(tmp_path):
    s = system(FakeAsr([AsrResult("hello world", "en", 1.0, [seg(-0.1)])]))
    app = srv.App(s, jobs_dir=tmp_path / "jobs")
    httpd = srv.make_server(app, "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]

    def call(method, path, body=None, headers=None, host=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        h = dict(headers or {})
        if host:
            h["Host"] = host
        c.request(method, path, body=body, headers=h)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, dict(r.getheaders()), data

    def jcall(method, path, obj=None, headers=None, host=None):
        body = None if obj is None else json.dumps(obj).encode()
        st, hd, data = call(method, path, body, {**H, "Content-Type": "application/json", **(headers or {})}, host)
        return st, json.loads(data or b"{}")

    def upload(name, content: bytes):
        from urllib.parse import quote
        st, _, data = call("PUT", f"/api/upload?name={quote(name)}", content, H)
        return st, json.loads(data)

    def wait(job, timeout=15):
        t = time.time()
        while time.time() - t < timeout:
            st, view = jcall("GET", f"/api/job/{job}")
            if view.get("state") != "running":
                return view
            time.sleep(0.05)
        raise AssertionError("the job did not finish")

    yield type("Web", (), dict(app=app, call=call, jcall=jcall, upload=upload, wait=wait))
    httpd.shutdown()


# ---- pages and the local-only guards -------------------------------------------------------------------------------------------
def test_pages_and_static_files_are_served_with_a_strict_content_policy(web):
    for path in ("/", "/app"):
        st, hd, body = web.call("GET", path)
        assert st == 200 and b"<html" in body.lower() and "text/html" in hd["Content-Type"]
        assert "default-src 'self'" in hd["Content-Security-Policy"] and hd["X-Content-Type-Options"] == "nosniff"
    st, hd, body = web.call("GET", "/static/fonts/nr-pixel.ttf")
    assert st == 200 and len(body) > 1000 and "font" in hd["Content-Type"]


def test_nothing_outside_the_web_folder_can_be_read(web):
    for bad in ("/static/../app/server.py", "/static/%2e%2e/app/server.py", "/static/../../etc/passwd", "/static//etc/passwd", "/static/fonts", "/static/nope.js"):
        assert web.call("GET", bad)[0] == 404, bad


def test_a_request_whose_host_is_not_localhost_is_refused_so_dns_rebinding_cannot_reach_it(web):
    assert web.call("GET", "/api/health", host="evil.example:8765")[0] == 403
    assert web.call("GET", "/api/health", host="localhost:8765")[0] == 200
    assert web.call("GET", "/api/health", host="[::1]:8765")[0] == 200


def test_uploads_and_runs_need_the_pages_own_header_and_a_matching_origin(web):
    assert web.call("PUT", "/api/upload?name=a.txt", b"x")[0] == 403
    assert web.call("POST", "/api/run", b'{"text":"hi"}')[0] == 403
    st, _, _ = web.call("POST", "/api/run", b'{"text":"hi"}', {**H, "Origin": "http://evil.example"})
    assert st == 403


# ---- uploads -------------------------------------------------------------------------------------------------------------------
def test_an_upload_is_stored_under_a_safe_name_and_reported(web):
    st, info = web.upload("../../etc/pass wd.txt", b"hello")
    assert st == 200 and info["name"] == "pass wd.txt" and info["size"] == 5
    path = web.app.uploads[info["id"]][1]
    assert path.read_bytes() == b"hello" and web.app.uploads_dir in path.parents


def test_upload_limits_are_enforced_before_the_body_is_read(web):
    web.app.limits = Limits(max_file_bytes=10)
    st, info = web.upload("big.bin", b"x" * 11)
    assert st == 413 and "too big" in info["error"]
    assert web.upload("empty.bin", b"")[0] == 400
    st, _, _ = web.call("PUT", "/api/upload?name=a", None, H)                      # no body and no length
    assert st in (400, 411)


# ---- running -------------------------------------------------------------------------------------------------------------------
def test_a_text_question_about_an_uploaded_file_comes_back_as_text_with_numbers(web):
    st, up = web.upload("notes.txt", b"The vault code is 4417.")
    st, r = web.jcall("POST", "/api/run", {"text": "What is the code?", "uploads": [up["id"]], "budget_s": 60})
    assert st == 200
    view = web.wait(r["job"])
    res = view["result"]
    assert view["state"] == "done" and res["ok"] and res["status"] == "success"
    assert res["outputs"] == [{"kind": "text", "name": "answer_1.txt", "text": "The answer."}]
    assert res["metrics"]["steps"] == len(res["steps"]) >= 1 and res["steps"][-1]["tool"] == "answer_text" and res["files"][0]["name"] == "notes.txt"
    assert res["metrics"]["latency_s"] >= 0 and res["step_rows"][-1]["status"] == "passed"
    assert str(web.app.jobs_dir) not in json.dumps(res)                              # no server path ever reaches the page


def test_speaking_returns_an_audio_file_that_can_be_fetched_downloaded_and_range_requested(web):
    st, r = web.jcall("POST", "/api/run", {"text": "Say hello world in a girl voice"})
    res = web.wait(r["job"])["result"]
    out = res["outputs"][0]
    assert out["kind"] == "audio" and out["url"].startswith("/api/file/") and out["mime"] == "audio/x-wav" or out["mime"] == "audio/wav"
    st, hd, body = web.call("GET", out["url"])
    assert st == 200 and body[:4] == b"RIFF" and hd["Accept-Ranges"] == "bytes" and "attachment" not in hd.get("Content-Disposition", "")
    st, hd, part = web.call("GET", out["url"], headers={"Range": "bytes=0-9"})
    assert st == 206 and part == body[:10] and hd["Content-Range"] == f"bytes 0-9/{len(body)}"
    st, hd, part = web.call("GET", out["url"], headers={"Range": "bytes=-4"})
    assert st == 206 and part == body[-4:]
    assert web.call("GET", out["url"], headers={"Range": "bytes=999999999-"})[0] == 416
    assert web.call("GET", out["url"], headers={"Range": "bytes=zzz"})[0] == 416
    st, hd, _ = web.call("GET", out["url"] + "?download=1")
    assert "attachment" in hd["Content-Disposition"]


def test_files_of_other_jobs_and_bad_indexes_are_not_served(web):
    st, r = web.jcall("POST", "/api/run", {"text": "Say hello world in a girl voice"})
    web.wait(r["job"])
    assert web.call("GET", f"/api/file/{r['job']}/7")[0] == 404
    assert web.call("GET", "/api/file/000000000000/0")[0] == 404
    assert web.call("GET", f"/api/file/{r['job']}/../0")[0] == 404
    assert web.jcall("GET", "/api/job/000000000000")[0] == 404


def test_a_request_the_system_cannot_do_is_a_warning_with_the_reason_and_no_output(web):
    from test_ingest import png
    up = web.upload("pic.png", png())[1]
    st, r = web.jcall("POST", "/api/run", {"text": "enhance this image and make it sharper", "uploads": [up["id"]]})
    res = web.wait(r["job"])["result"]
    assert res["status"] == "warning" and not res["ok"] and res["message"] and res["outputs"] == []
    assert "not implemented" in json.dumps(res).lower() or "enhance" in res["message"].lower()


def test_only_one_job_runs_at_a_time_and_the_second_is_told_to_wait(web, monkeypatch):
    gate = threading.Event()
    real = srv.run_request
    monkeypatch.setattr(srv, "run_request", lambda *a, **k: (gate.wait(10), real(*a, **k))[1])
    st, r1 = web.jcall("POST", "/api/run", {"text": "Say hello world in a girl voice"})
    assert st == 200
    st, r2 = web.jcall("POST", "/api/run", {"text": "Say hello world in a girl voice"})
    assert st == 409 and "still running" in r2["error"]
    assert web.jcall("GET", "/api/job/" + r1["job"])[1]["state"] == "running" and web.jcall("GET", "/api/health")[1]["busy"]
    gate.set()
    assert web.wait(r1["job"])["state"] == "done"
    assert web.jcall("POST", "/api/run", {"text": "Say hello world in a girl voice"})[0] == 200          # free again


def test_a_crashing_job_reports_a_short_message_not_a_traceback_and_frees_the_slot(web, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("the GPU caught fire " + "x" * 500)
    monkeypatch.setattr(srv, "run_request", boom)
    st, r = web.jcall("POST", "/api/run", {"text": "hi"})
    view = web.wait(r["job"])
    assert view["state"] == "error" and view["error"].startswith("RuntimeError: the GPU caught fire") and len(view["error"]) < 260
    assert "Traceback" not in json.dumps(view)
    monkeypatch.undo()
    assert web.jcall("POST", "/api/run", {"text": "Say hello world in a girl voice"})[0] == 200


def test_bad_run_requests_get_a_plain_reason(web):
    assert web.jcall("POST", "/api/run", {"text": "  ", "uploads": []})[0] == 400
    st, r = web.jcall("POST", "/api/run", {"text": "hi", "uploads": ["nope"]})
    assert st == 400 and "attach it again" in r["error"]
    assert web.call("POST", "/api/run", b"not json", {**H})[0] == 400
    web.app.limits = Limits(max_files=1)
    ids = [web.upload(f"{i}.txt", b"x")[1]["id"] for i in range(2)]
    st, r = web.jcall("POST", "/api/run", {"text": "hi", "uploads": ids})
    assert st == 400 and "too many" in r["error"]
    assert web.jcall("POST", "/api/run", {"text": "x" * 10})[0] == 200


def test_without_a_working_system_the_pages_still_open_and_a_run_says_why(tmp_path):
    app = srv.App(None, "ConnectionError: Ollama is not running", jobs_dir=tmp_path, mm={"models_dir": tmp_path})
    httpd = srv.make_server(app, "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
        c.request("POST", "/api/run", json.dumps({"text": "hi"}), {**H, "Content-Type": "application/json"})
        r = c.getresponse()
        body = json.loads(r.read())
        assert r.status == 503 and "Ollama is not running" in body["error"]
        c.request("GET", "/")
        assert c.getresponse().status == 200
    finally:
        httpd.shutdown()


# ---- the pure helpers ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("raw,want", [("../../etc/passwd", "passwd"), ("C:\\Users\\x\\a b.png", "a b.png"), (".hidden", "hidden"), ("", "file"),
                                      ("nul\x00x.txt", "nul_x.txt"), ("x<script>.txt", "x_script_.txt"), ("日本語.png", "日本語.png")])
def test_safe_name(raw, want):
    assert wl.safe_name(raw) == want


def test_a_very_long_name_is_cut_but_keeps_its_extension():
    n = wl.safe_name("a" * 300 + ".png")
    assert len(n) <= 120 and n.endswith(".png")


# ---- the plan graph and the live comparison ------------------------------------------------------------------------------------
def test_the_result_carries_the_plan_as_a_graph_with_files_tools_edges_and_per_step_numbers(web):
    st, up = web.upload("notes.txt", b"The vault code is 4417.")
    st, r = web.jcall("POST", "/api/run", {"text": "What is the code?", "uploads": [up["id"]]})
    res = web.wait(r["job"])["result"]
    g = res["graph"]
    kinds = [n["kind"] for n in g["nodes"]]
    assert kinds[0] == "file" and g["nodes"][0]["label"] == "notes.txt" and kinds.count("tool") == res["metrics"]["steps"]
    last = [n for n in g["nodes"] if n["kind"] == "tool"][-1]
    assert last["label"] == "answer_text" and last["out"] is True and last["status"] == "passed" and last["ms"] >= 0 and last["tries"] >= 1
    ids = {n["id"] for n in g["nodes"]}
    assert g["edges"] and all(a in ids and b in ids for a, b in g["edges"])
    assert res["metrics"]["wall_s"] >= 0


def test_a_request_that_cannot_run_still_shows_what_was_planned_but_cannot_be_compared(web):
    st, up = web.upload("p.png", __import__("test_ingest").png())
    st, r = web.jcall("POST", "/api/run", {"text": "enhance this image to 4k and sharpen it", "uploads": [up["id"]]})
    res = web.wait(r["job"])["result"]
    tools = [n for n in res["graph"]["nodes"] if n["kind"] == "tool"]
    assert res["ok"] is False and res["compare"]["ok"] is False
    assert all(n["status"] == "" and n["ms"] is None for n in tools)                  # planned, never run: no status, no time
    st, out = web.jcall("POST", "/api/compare", {"job": r["job"]})
    assert st == 400 and out["error"]


def test_speech_cannot_be_compared_because_the_fixed_pipeline_has_no_stage_that_makes_sound(web):
    st, r = web.jcall("POST", "/api/run", {"text": "Say hello world in a girl voice"})
    res = web.wait(r["job"])["result"]
    assert res["compare"]["ok"] is False and "speech, sound or pictures" in res["compare"]["why"]


def test_the_same_request_can_be_run_through_the_fixed_pipeline_and_timed(web):
    st, up = web.upload("notes.txt", b"The vault code is 4417.")
    st, r = web.jcall("POST", "/api/run", {"text": "What is the code?", "uploads": [up["id"]]})
    res = web.wait(r["job"])["result"]
    assert res["compare"] == {"ok": True, "why": ""}
    st, out = web.jcall("POST", "/api/compare", {"job": r["job"]})
    assert st == 200
    for _ in range(100):
        view = web.jcall("GET", f"/api/job/{r['job']}")[1]
        if view["compare"]["state"] != "running":
            break
        time.sleep(0.05)
    f = view["compare"]["result"]
    assert view["compare"]["state"] == "done" and f["ok"] and f["tools"] == ["extract_document", "answer_text"] and f["answer"] == "The answer."
    assert f["wall_s"] >= 0 and f["steps"] == 2 and [n["kind"] for n in f["graph"]["nodes"]] == ["file", "tool", "tool"]
    assert str(web.app.jobs_dir) not in json.dumps(f)


def test_a_comparison_needs_a_finished_job_the_pages_header_and_a_free_gpu(web):
    assert web.call("POST", "/api/compare", b'{"job":"0123456789ab"}')[0] == 403
    assert web.jcall("POST", "/api/compare", {"job": "nope"})[0] == 400
    assert web.jcall("POST", "/api/compare", {"job": "0123456789ab"})[0] == 404
    st, r = web.jcall("POST", "/api/run", {"text": "What is the capital of France?"})
    web.wait(r["job"])
    web.app._busy.acquire()
    try:
        assert web.jcall("POST", "/api/compare", {"job": r["job"]})[0] == 409
    finally:
        web.app._busy.release()


def test_the_rounds_of_a_picture_edit_reach_the_page_with_what_the_critic_said(tmp_path):
    from test_imageedit import FakeEdit, Judge, judged_run
    res = judged_run(FakeEdit(), Judge("VERDICT: NO\nFIX: Add a third monkey on the right branch", "VERDICT: YES\nFIX: NONE"), tmp_path)
    rows = wl.edit_rounds(res)
    assert [r["n"] for r in rows] == [1, 2] and [r["check"] for r in rows] == ["not as asked", "ok"]
    assert rows[0]["fix"] == "Add a third monkey on the right branch" and "Add a third monkey" in rows[1]["instruction"] and rows[0]["critic"].startswith("VERDICT: NO")
    assert wl.edit_rounds(None) == []


def test_a_picture_edit_gets_the_one_plain_caveat_and_a_warning_on_the_picture_only_when_the_check_failed(tmp_path):
    from test_imageedit import FakeEdit, Judge, judged_run
    for d in "abc":
        (tmp_path / d).mkdir()
    once = judged_run(FakeEdit(), Judge("VERDICT: YES"), tmp_path / "a")
    twice = judged_run(FakeEdit(), Judge("VERDICT: NO", "VERDICT: YES"), tmp_path / "b")
    never = judged_run(FakeEdit(), Judge("VERDICT: NO"), tmp_path / "c")
    line = "Picture edits are checked automatically, but no check is perfect. Look at the result before you rely on it."
    assert wl.edit_caveats(once) == wl.edit_caveats(twice) == wl.edit_caveats(never) == [line]          # retries are in DETAILS, not in this line
    assert "note" in never.values["n1"].meta and "note" not in twice.values["n1"].meta
    assert wl.edit_caveats(None) == []