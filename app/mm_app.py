"""NeuroRoute multimodal app: say what you want, attach files if you like, and local specialist models do it.

    streamlit run app/mm_app.py

Everything runs on this machine (Ollama, Whisper, Kokoro, ffmpeg). Uploads go through the safe-ingest layer first
(content sniffing, zip-bomb limits, no path traversal), then a plan is built and checked before anything runs.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

import mm_logic as ml  # noqa: E402  (also puts the repo root on sys.path)
from neuroroute.multimodal.config import ROOT, load_mm_config  # noqa: E402
from neuroroute.multimodal.pipeline import build_system, run_request  # noqa: E402

JOBS = ROOT / "mm_jobs"

st.set_page_config(page_title="NeuroRoute", layout="wide")


@st.cache_resource(show_spinner="Loading the tools and connecting to Ollama...")
def load_system(with_llm: bool, smart: bool):
    return build_system(load_mm_config(), with_llm=with_llm, planner=smart)


# ---- sidebar --------------------------------------------------------------------------------------------------------------
st.sidebar.header("Settings")
budget_s = st.sidebar.slider("Time budget (seconds)", 10, 300, 120, 10,
                             help="The job stops starting new steps once this much time has been used.")
use_llm = st.sidebar.toggle("Text router (answers questions)", value=True,
                            help="Turn off to run without the text models (speech, transcription and image questions still work).")
smart = st.sidebar.toggle("Smart planner (LLM)", value=True,
                          help="A local model reads your request, looks inside your files when needed, and writes the plan. "
                               "Off: the built-in keyword rules plan instead (faster, much less capable).")
follow = st.sidebar.toggle("Follow instructions written in files without asking", value=False,
                           help="Off (safer): if you type nothing and a file contains an instruction (an image that says 'say hello'), "
                                "you are asked to confirm it first. On: it is carried out straight away.")
mm = load_mm_config()
st.sidebar.markdown("**Local models**")
for c in ml.readiness(mm):
    st.sidebar.markdown(f"{'✅' if c.ok else '❌'} {c.name}" + (f"  \n`{c.fix}`" if c.fix else ""))
st.sidebar.caption("Nothing leaves this computer: no cloud APIs are used.")

try:
    system = st.session_state.get("_system") or load_system(use_llm, smart)      # tests inject a fake system via session_state
except Exception as e:  # noqa: BLE001
    st.error(f"Could not start the system: {type(e).__name__}: {e}")
    st.stop()

# ---- request --------------------------------------------------------------------------------------------------------------
st.title("NeuroRoute")
st.caption("Describe what you want. Attach files if it helps (images, audio, video, documents, zip archives). "
           "The system plans the steps, picks a specialist model for each, checks its own work, and hands back a file or text.")

with st.expander("Examples"):
    for label, ex in ml.EXAMPLES:
        if st.button(f"{label}: {ex}", key=f"ex_{label}"):
            st.session_state["request_text"] = ex

text = st.text_area("What do you want done?", key="request_text", height=90,
                    placeholder='e.g. Say "Hello world" in a girl voice')
files = st.file_uploader("Files (optional)", accept_multiple_files=True,
                         help="Archives are opened safely: oversized or suspicious ones are refused with a reason.")
go = st.button("Run", type="primary")

confirmed = st.session_state.pop("confirm", None)          # set by the 'Run this instruction' button below
to_run = None
if go:
    uploads = [(f.name, f.getvalue()) for f in files or []]
    if not text.strip() and not uploads:
        st.warning("Type a request or attach a file first.")
    else:
        to_run = (text.strip(), uploads)
        st.session_state["last_uploads"] = uploads
elif confirmed:
    to_run = (confirmed, st.session_state.get("last_uploads", []))
if to_run:
    work = ml.new_workdir(JOBS)
    try:
        with st.spinner("Planning and running..."):
            outcome = run_request(system, to_run[0], to_run[1], work, budget_ms=budget_s * 1000, job_id=work.name,
                                  follow_file_instructions=follow)
        st.session_state["last"] = {"outcome": outcome, "work": work, "confirmed": bool(confirmed and not go)}
        ml.prune_old_jobs(JOBS, keep=10)
    except Exception as e:  # noqa: BLE001
        st.session_state.pop("last", None)
        st.error(f"Unexpected error: {type(e).__name__}: {e}")

# ---- result ---------------------------------------------------------------------------------------------------------------
last = st.session_state.get("last")
if last:
    out = last["outcome"]
    names = {f.id: f.name for f in out.ingest.files}
    if last.get("confirmed"):
        st.caption("Running the instruction you confirmed.")
    if out.understanding:
        st.info(f"**What I understood:** {out.understanding}")
    getattr(st, ml.status_kind(out))(out.message)
    for c in out.caveats:
        st.warning(c)
    st.caption(ml.planner_line(out))
    for line in ml.flag_lines(out):
        st.warning("⚠ " + line)
    if out.proposal:
        st.markdown(f"**Instruction found in {out.proposal.source}:**")
        st.code(out.proposal.instruction, language=None)
        if st.button("Run this instruction", type="primary", key="confirm_btn"):
            st.session_state["confirm"] = out.proposal.instruction
            st.rerun()
    if out.refusal and out.refusal.supported:
        st.markdown("**What I can do:**\n" + "\n".join(f"- {s}" for s in out.refusal.supported))

    items = ml.describe_outputs(out)
    if items:
        st.subheader("Result")
        for it in items:
            if it.kind == "text":
                st.markdown(it.text or "_(empty)_")
                st.download_button("Download text", (it.text or "").encode(), it.name, "text/plain", key=f"dl_{it.name}")
                continue
            data = it.path.read_bytes()
            if it.kind == "audio":
                st.audio(data, format=it.mime)
            elif it.kind == "image":
                st.image(data)
            elif it.kind == "video":
                st.video(data)
            st.download_button(f"Download {it.name}", data, it.name, it.mime, key=f"dl_{it.name}")
            if it.note:
                st.caption(it.note)

    m = ml.metrics(out)
    if "latency_s" in m:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Time", f"{m['latency_s']:.1f} s")
        c2.metric("GPU time", f"{m['gpu_s']:.1f} s")
        c3.metric("Steps", m["steps"])
        c4.metric("Escalations", m["escalations"])
        if m["low_confidence"]:
            st.caption("Finished below the confidence bar (best attempt kept): " + ", ".join(m["low_confidence"]))

    if out.plan is not None:
        with st.expander("The plan the system made", expanded=True):
            st.graphviz_chart(ml.plan_dot(out.plan, names, system.registry, ml.node_status(out)))
            st.markdown("\n".join(ml.plan_steps(out.plan, system.registry, names)))
            for n in out.plan.notes:
                st.caption(n)
    if out.percepts:
        with st.expander("What I saw in your files before planning"):
            for r in ml.percept_rows(out):
                st.markdown(f"**{r['file']}** — {r['what']}")
                st.code(r["text"], language=None)
    if out.job is not None:
        with st.expander("What each step did"):
            st.table(out.job.rows())
            for n in out.job.notes:
                st.caption(n)
    if out.ingest.files or out.ingest.rejected:
        with st.expander(f"Files ({m['files_accepted']} accepted, {m['files_rejected']} rejected)"):
            for f in out.ingest.files:
                st.markdown(f"- ✅ **{f.name}** — {f.kind}, {f.size / 1024:,.0f} KB" + (f"  \n  from `{f.source}`" if "!" in f.source else ""))
            for r in out.ingest.rejected:
                st.markdown(f"- ⛔ **{r.name}** — {r.reason}")
            for w in out.ingest.warnings:
                st.caption(w)