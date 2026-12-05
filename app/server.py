"""NeuroRoute pixel web app: the pages in web/ plus a small local server around the same pipeline the Streamlit app uses.

    python app/server.py                  # http://127.0.0.1:8765  (opens your browser)
    python app/server.py --port 9000 --no-browser

Only the Python standard library is used. The server listens on 127.0.0.1 only (not the network), refuses requests whose Host is not
localhost, and refuses changes (uploads, runs) that do not carry the page's own header, so another website open in your browser cannot
drive it. Uploads are streamed to disk, then go through the same safe-ingest layer as everywhere else. One job runs at a time (one GPU).
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import shutil
import sys
import threading
import time
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mm_logic as ml  # noqa: E402  (also puts the repo root on sys.path)
import web_logic as wl  # noqa: E402
from neuroroute.multimodal.config import ROOT, load_mm_config  # noqa: E402
from neuroroute.multimodal.ingest import Limits  # noqa: E402
from neuroroute.multimodal.baseline import run_fixed  # noqa: E402

# The page's own files get fixed types: the system's MIME table differs between machines (some give .ttf "application/octet-stream" or .js "text/plain",
# and with nosniff on, a wrong type makes the browser refuse the script or font).
STATIC_TYPES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".ttf": "font/ttf", ".woff": "font/woff",
                ".svg": "image/svg+xml", ".png": "image/png", ".txt": "text/plain", ".md": "text/markdown"}
from neuroroute.multimodal.pipeline import build_system, run_request  # noqa: E402

WEB = ROOT / "web"
JOBS = ROOT / "mm_jobs"
HEADER = "X-NeuroRoute"                      # the page sends this on every change; a foreign site cannot add it without a CORS preflight
LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]", "::1"}
MAX_JSON = 1_000_000
CSP = ("default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; script-src 'self'; "
       "connect-src 'self'; font-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")


class JobBusy(Exception):
    pass


class App:
    """Holds the system, the uploads and the one running job. The HTTP handler below only translates."""

    def __init__(self, system: Any = None, error: str = "", jobs_dir: Path = JOBS, mm: dict | None = None, limits: Limits | None = None):
        self.system, self.error = system, error
        self.mm = mm or (system.mm if system is not None else load_mm_config())
        self.limits = limits or (system.limits if system is not None else Limits())
        self.jobs_dir = Path(jobs_dir)
        self.uploads_dir = self.jobs_dir / "_uploads"
        self.uploads: dict[str, tuple[str, Path, int]] = {}      # id -> (name, path, size)
        self.jobs: dict[str, dict[str, Any]] = {}
        self._busy = threading.Lock()
        self._lock = threading.Lock()
        self._health: tuple[float, list] = (0.0, [])

    # -- uploads ------------------------------------------------------------------------------------------------------------
    def save_upload(self, name: str, stream, length: int) -> dict[str, Any]:
        name = wl.safe_name(name)
        uid = uuid.uuid4().hex[:12]
        d = self.uploads_dir / uid
        d.mkdir(parents=True, exist_ok=True)
        path, left = d / name, length
        try:
            with open(path, "wb") as f:
                while left > 0:
                    chunk = stream.read(min(1 << 20, left))
                    if not chunk:
                        raise ConnectionError("upload cut short")
                    f.write(chunk)
                    left -= len(chunk)
        except Exception:
            shutil.rmtree(d, ignore_errors=True)
            raise
        with self._lock:
            self.uploads[uid] = (name, path, length)
        self._prune_uploads()
        return {"id": uid, "name": name, "size": length}

    def _prune_uploads(self, keep: int = 40) -> None:
        with self._lock:
            old = list(self.uploads)[:-keep]
            for uid in old:
                self.uploads.pop(uid, None)
                shutil.rmtree(self.uploads_dir / uid, ignore_errors=True)

    # -- jobs ---------------------------------------------------------------------------------------------------------------
    def start(self, text: str, upload_ids: list[str], budget_s: float, follow: bool) -> str:
        if self.system is None:
            raise RuntimeError(self.error or "the system did not start")
        picked = []
        for uid in upload_ids:
            if uid not in self.uploads:
                raise KeyError(uid)
            picked.append(self.uploads[uid])
        if len(picked) > self.limits.max_files:
            raise ValueError(f"too many files (at most {self.limits.max_files})")
        if sum(p[2] for p in picked) > self.limits.max_upload_bytes:
            raise ValueError(f"the files are too big together (at most {self.limits.max_upload_bytes // (1 << 20)} MB)")
        if not self._busy.acquire(blocking=False):
            raise JobBusy()
        job_id = uuid.uuid4().hex[:12]
        self.jobs[job_id] = {"state": "running", "t0": time.time(), "files": [], "req": {"text": text, "picked": picked, "budget_s": budget_s}}
        threading.Thread(target=self._run, args=(job_id, text, picked, budget_s, follow), daemon=True).start()
        return job_id

    def _run(self, job_id: str, text: str, picked: list, budget_s: float, follow: bool) -> None:
        job = self.jobs[job_id]
        try:
            work = ml.new_workdir(self.jobs_dir)
            t0 = time.perf_counter()
            outcome = run_request(self.system, text, [(name, path) for name, path, _ in picked], work, budget_ms=budget_s * 1000,
                                  job_id=work.name, follow_file_instructions=follow)
            data, files = wl.payload(outcome, self.system, job_id, wall_s=time.perf_counter() - t0)
            job.update(state="done", result=data, files=files)
            ml.prune_old_jobs(self.jobs_dir, keep=10)
        except Exception as e:  # noqa: BLE001  never a traceback in the page; the terminal gets it
            import traceback
            traceback.print_exc()
            job.update(state="error", error=f"{type(e).__name__}: {str(e)[:200]}")
        finally:
            job["t1"] = time.time()
            self._busy.release()
            for old in list(self.jobs)[:-20]:
                self.jobs.pop(old, None)

    def start_compare(self, job_id: str) -> None:
        """Run the SAME request and files through the fixed pipeline (every stage, always the large model, no retries), timed the same way."""
        job = self.jobs.get(job_id)
        if job is None or job.get("state") != "done":
            raise KeyError(job_id)
        cmp = job["result"].get("compare", {})
        if not cmp.get("ok"):
            raise ValueError(cmp.get("why") or "this request cannot be compared")
        if not self._busy.acquire(blocking=False):
            raise JobBusy()
        job["compare"] = {"state": "running"}
        threading.Thread(target=self._run_compare, args=(job,), daemon=True).start()

    def _run_compare(self, job: dict[str, Any]) -> None:
        try:
            req = job["req"]
            work = ml.new_workdir(self.jobs_dir)
            t0 = time.perf_counter()
            fo = run_fixed(self.system, req["text"], [(name, path) for name, path, _ in req["picked"]], work,
                           budget_ms=req["budget_s"] * 1000, job_id=work.name + "-fixed")
            job["compare"] = {"state": "done", "result": wl.fixed_payload(fo, time.perf_counter() - t0)}
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            job["compare"] = {"state": "error", "error": f"{type(e).__name__}: {str(e)[:200]}"}
        finally:
            self._busy.release()

    def job_view(self, job_id: str) -> dict[str, Any] | None:
        job = self.jobs.get(job_id)
        if job is None:
            return None
        view = {"state": job["state"], "elapsed_s": round(job.get("t1", time.time()) - job["t0"], 1)}
        if job["state"] == "done":
            view["result"] = job["result"]
        elif job["state"] == "error":
            view["error"] = job["error"]
        if "compare" in job:
            view["compare"] = job["compare"]
        return view

    def job_file(self, job_id: str, index: int) -> Path | None:
        job = self.jobs.get(job_id)
        if job is None or not 0 <= index < len(job.get("files", [])):
            return None
        p = Path(job["files"][index])
        return p if p.is_file() else None

    def health(self) -> dict[str, Any]:
        now = time.time()
        if now - self._health[0] > 15:                           # readiness asks Ollama; not on every poll
            self._health = (now, [{"name": c.name, "ok": c.ok, "fix": c.fix} for c in ml.readiness(self.mm)])
        lim = self.limits
        return {"ready": self.system is not None, "error": self.error, "busy": self._busy.locked(), "checks": self._health[1],
                "limits": {"max_files": lim.max_files, "max_file_mb": lim.max_file_bytes // (1 << 20), "max_upload_mb": lim.max_upload_bytes // (1 << 20)}}


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "NeuroRoute"
        sys_version = ""

        def log_message(self, fmt, *args):                # quiet: the terminal stays readable
            pass

        # -- helpers --------------------------------------------------------------------------------------------------------
        def _send(self, code: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("Referrer-Policy", "no-referrer")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: Any) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json; charset=utf-8")

        def _fail(self, code: int, msg: str) -> None:
            self._json(code, {"error": msg})

        def _host_ok(self) -> bool:
            host = (self.headers.get("Host") or "").strip().lower()
            name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
            return name in LOCAL_HOSTS

        def _change_ok(self) -> bool:
            if self.headers.get(HEADER) != "1":
                return False
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc.lower() != (self.headers.get("Host") or "").lower():
                return False
            return True

        def _file(self, path: Path, download_name: str | None = None) -> None:
            size = path.stat().st_size
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            start, end, code = 0, size - 1, HTTPStatus.OK
            rng = self.headers.get("Range")
            if rng:
                m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
                if not m or (not m[1] and not m[2]):
                    return self._fail(416, "bad range")
                if m[1]:
                    start, end = int(m[1]), min(int(m[2]) if m[2] else size - 1, size - 1)
                else:
                    start = max(0, size - int(m[2]))
                if start > end or start >= size:
                    return self._send(416, b"", "text/plain", {"Content-Range": f"bytes */{size}"})
                code = HTTPStatus.PARTIAL_CONTENT
            length = end - start + 1
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(length))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "sandbox")
            if code == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            if download_name:
                self.send_header("Content-Disposition", f'attachment; filename="{wl.safe_name(download_name)}"')
            self.end_headers()
            with open(path, "rb") as f:
                f.seek(start)
                left = length
                while left > 0:
                    chunk = f.read(min(1 << 16, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)

        def _static(self, rel: str) -> None:
            target = (WEB / rel).resolve()
            if WEB.resolve() not in target.parents or not target.is_file() or target.suffix not in {".html", ".css", ".js", ".ttf", ".woff", ".svg", ".png", ".txt", ".md"}:
                return self._fail(404, "not found")
            ctype = STATIC_TYPES.get(target.suffix) or mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            if target.suffix in {".html", ".css", ".js", ".svg", ".txt", ".md"}:
                ctype += "; charset=utf-8"
            self._send(200, target.read_bytes(), ctype)

        # -- routes ---------------------------------------------------------------------------------------------------------
        def do_GET(self):  # noqa: N802
            if not self._host_ok():
                return self._fail(403, "this server only answers localhost")
            url = urlparse(self.path)
            path = unquote(url.path)
            if path in ("/", "/index.html"):
                return self._static("index.html")
            if path in ("/app", "/app.html"):
                return self._static("app.html")
            if path.startswith("/static/"):
                return self._static(path[len("/static/"):])
            if path == "/api/health":
                return self._json(200, app.health())
            m = re.fullmatch(r"/api/job/([0-9a-f]{12})", path)
            if m:
                view = app.job_view(m[1])
                return self._json(200, view) if view else self._fail(404, "no such job")
            m = re.fullmatch(r"/api/file/([0-9a-f]{12})/(\d{1,3})", path)
            if m:
                p = app.job_file(m[1], int(m[2]))
                if p is None:
                    return self._fail(404, "no such file")
                name = p.name if parse_qs(url.query).get("download") else None
                return self._file(p, name)
            return self._fail(404, "not found")

        def do_PUT(self):  # noqa: N802
            if not self._host_ok():
                return self._fail(403, "this server only answers localhost")
            if not self._change_ok():
                return self._fail(403, "request not allowed")
            url = urlparse(self.path)
            if url.path != "/api/upload":
                return self._fail(404, "not found")
            raw = self.headers.get("Content-Length")
            if raw is None or not raw.isdigit():
                return self._fail(411, "a length is required")
            length = int(raw)
            if length <= 0:
                return self._fail(400, "that file is empty")
            if length > app.limits.max_file_bytes:
                return self._fail(413, f"that file is too big (at most {app.limits.max_file_bytes // (1 << 20)} MB)")
            name = parse_qs(url.query).get("name", ["file"])[0]
            try:
                self._json(200, app.save_upload(name, self.rfile, length))
            except (ConnectionError, OSError):
                self._fail(400, "the upload did not finish")

        def do_POST(self):  # noqa: N802
            if not self._host_ok():
                return self._fail(403, "this server only answers localhost")
            if not self._change_ok():
                return self._fail(403, "request not allowed")
            route = urlparse(self.path).path
            if route not in ("/api/run", "/api/compare"):
                return self._fail(404, "not found")
            raw = self.headers.get("Content-Length", "")
            if not raw.isdigit() or int(raw) > MAX_JSON:
                return self._fail(400, "bad request")
            if route == "/api/compare":
                try:
                    jid = str(json.loads(self.rfile.read(int(raw)) or b"{}").get("job", ""))
                    if not re.fullmatch(r"[0-9a-f]{12}", jid):
                        raise ValueError
                except (ValueError, TypeError, AttributeError):
                    return self._fail(400, "bad request")
                try:
                    app.start_compare(jid)
                except JobBusy:
                    return self._fail(409, "another job is still running")
                except KeyError:
                    return self._fail(404, "no such job")
                except ValueError as e:
                    return self._fail(400, str(e))
                return self._json(200, {"job": jid})
            try:
                body = json.loads(self.rfile.read(int(raw)) or b"{}")
                text = str(body.get("text", "")).strip()[:4000]
                ids = [str(i) for i in body.get("uploads", [])][:50]
                budget = min(300.0, max(10.0, float(body.get("budget_s", 120))))
                follow = bool(body.get("follow", False))
            except (ValueError, TypeError, AttributeError):
                return self._fail(400, "bad request")
            if not text and not ids:
                return self._fail(400, "type a request or attach a file first")
            try:
                job_id = app.start(text, ids, budget, follow)
            except JobBusy:
                return self._fail(409, "another job is still running")
            except KeyError:
                return self._fail(400, "one of the files is no longer on the server; attach it again")
            except ValueError as e:
                return self._fail(400, str(e))
            except RuntimeError as e:
                return self._fail(503, str(e))
            self._json(200, {"job": job_id})

    return Handler


def make_server(app: App, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), make_handler(app))
    srv.daemon_threads = True
    return srv


def main() -> int:
    ap = argparse.ArgumentParser(description="NeuroRoute pixel web app")
    ap.add_argument("--host", default="127.0.0.1", help="leave this alone unless you know why: the app can read the files you give it")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    system, error = None, ""
    print("starting the tools and connecting to Ollama...")
    try:
        system = build_system(load_mm_config(), with_llm=True, planner=True)
    except Exception as e:  # noqa: BLE001
        error = f"{type(e).__name__}: {e}"
        print(f"WARNING: the system did not start ({error}). The pages still open and will say so.")
    app = App(system, error)
    srv = make_server(app, args.host, args.port)
    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{srv.server_address[1]}/"
    print(f"NeuroRoute is running at {url}   (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())