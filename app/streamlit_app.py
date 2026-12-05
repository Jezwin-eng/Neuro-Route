"""NeuroRoute demo: one question, answered by the router and by a fixed pipeline, side by side.

    streamlit run app/streamlit_app.py

Needs Ollama running with the models in models.yaml. Dev-set examples replay from the response cache when it has them
(instant, with the originally measured latencies); free-text questions, and everything in Live mode, call the models.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

import demo_logic as dl  # noqa: E402  (also puts the repo root on sys.path)
from neuroroute.clients import BackendError, load_config, make_client  # noqa: E402
from neuroroute.components.retriever import Retriever  # noqa: E402
from neuroroute.planner.plan import load_policy  # noqa: E402
from neuroroute.router import NeuroRouter  # noqa: E402

st.set_page_config(page_title="NeuroRoute demo", layout="wide")


@st.cache_resource(show_spinner="Loading the router and connecting to Ollama...")
def load_system(live: bool):
    cfg = load_config()
    policy = load_policy()
    policy.validate(set(cfg.slots))
    client = make_client(cfg, use_disk_cache=not live)
    retriever = Retriever.from_config(cfg, client.backend)
    router = NeuroRouter(client, retriever, policy, use_cache=not live)
    return cfg, policy, client, retriever, router


@st.cache_data
def examples():
    return dl.load_dev_examples()


# ---- sidebar -------------------------------------------------------------------------------------------------
st.sidebar.header("Settings")
mode = st.sidebar.radio("Model calls", ["Replay cached when available", "Live: every call runs the models"], index=0,
                        help="Replay returns stored answers with their originally measured latency. Live is uncached: it "
                             "includes real model loads and medium-to-large swaps.")
live = mode.startswith("Live")
fixed_name = st.sidebar.selectbox("Compare against the fixed pipeline", list(dl.FIXED), index=0)
st.sidebar.caption("The router and the fixed pipeline run one after the other, never at the same time, so the latencies "
                   "are not distorted. In Live mode the second one can pay for swapping models back.")

try:
    cfg, policy, client, retriever, router = load_system(live)
except BackendError as e:
    st.error(f"Cannot reach Ollama: {e}\n\nStart it (`sudo systemctl start ollama`) and pull the models in models.yaml, "
             "then reload this page.")
    st.stop()
except Exception as e:  # noqa: BLE001
    st.error(f"Could not start the system: {type(e).__name__}: {e}")
    st.stop()

st.sidebar.markdown("**Routing policy**")
st.sidebar.caption(f"Escalation ladder: {' -> '.join(policy.ladder)}  \n"
                   f"Max escalations: {policy.confidence.max_escalations}  \n"
                   f"Confidence bars: {policy.confidence.thresholds}")

# ---- header --------------------------------------------------------------------------------------------------
st.title("NeuroRoute")
st.caption("Each question gets its own computational path: which model, whether to retrieve, how much budget, "
           "when to escalate. Compare it with a fixed pipeline on the same question.")

tab_ex, tab_free = st.tabs(["Examples (dev set)", "Your own question"])
request = None

with tab_ex:
    qs = examples()
    labels = {q.id: f"{q.id}  [{q.bucket}]  {dl.FEATURED.get(q.id, '')}".rstrip() for q in qs}
    qid = st.selectbox("Example", [q.id for q in qs], format_func=lambda i: labels[i])
    ref = next(q for q in qs if q.id == qid)
    st.text_area("Question", ref.question, height=100, disabled=True, key=f"q_{qid}")
    st.caption("The router never sees the bucket label; it decides from the question alone. "
               "The fixed pipeline gets the labelled bucket's prompt style.")
    if st.button("Run", type="primary", key="run_ex"):
        request = {"question": ref.question, "reference": ref, "fixed_q": ref}

with tab_free:
    text = st.text_area("Ask anything", "", height=100, placeholder="e.g. Should I take ibuprofen with my blood pressure pills?",
                        key="free_text")
    if st.button("Run", type="primary", key="run_free"):
        if not text.strip():
            st.warning("Type a question first.")
        else:
            request = {"question": text.strip(), "reference": None, "fixed_q": None}

if request is not None:
    try:
        with st.spinner("Running NeuroRoute..."):
            router_side, res = dl.run_router_side(router, request["question"], request["reference"])
        fq = request["fixed_q"] or dl.fixed_query_for(request["question"], res.gate.bucket)
        with st.spinner(f"Running {fixed_name}..."):
            fixed_side = dl.run_fixed_side(client, retriever, fixed_name, fq)
        st.session_state["last"] = {"router": router_side, "fixed": fixed_side, "live": live, "scored": request["reference"] is not None}
    except BackendError as e:
        st.error(f"A model call failed: {e}")
    except Exception as e:  # noqa: BLE001
        st.error(f"{type(e).__name__}: {e}")


def mark(correct: bool | None) -> str:
    return "no reference answer" if correct is None else ("matches the reference" if correct else "does NOT match the reference")


def render_side(side: dl.Side, scored: bool) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric("Latency", f"{side.latency_ms:,.0f} ms")
    c2.metric("Cost proxy", f"{side.cost:,.0f}")
    c3.metric("Model calls", len([n for n in side.nodes if n["slot"] not in ("retriever", "tool", "preprocess")]))
    if scored:
        (st.success if side.correct else st.error)(mark(side.correct))
    st.markdown("**Answer**")
    st.write(side.answer or "(empty)")
    with st.expander("Per-node trace"):
        st.table(side.nodes)


last = st.session_state.get("last")
if last:
    r, f = last["router"], last["fixed"]
    lat, cost = dl.ratio(r.latency_ms, f.latency_ms), dl.ratio(r.cost, f.cost)
    if lat is not None and cost is not None:
        st.subheader(f"NeuroRoute used {lat:.0%} of the latency and {cost:.0%} of the cost proxy of {f.label}")
    if not last["live"]:
        st.caption("Replay mode: calls that were cached show their originally measured latency. Free-text questions are "
                   "always run live the first time.")
    left, right = st.columns(2)
    with left:
        st.header("NeuroRoute")
        d = r.detail
        st.markdown(f"**Gate:** `{d['bucket']}`  \n**Plan:** `{d['plan']}`")
        render_side(r, last["scored"])
        st.markdown(f"**Confidence:** {d['confidence'] if d['confidence'] is not None else '-'} "
                    f"(bar {d['bar']})  \n**Escalations:** {d['escalations']}  \n**Stopped because:** `{d['stop_reason']}`  \n"
                    f"**Answered by:** `{d['answered_by']}`")
        with st.expander("Why this path"):
            st.write("Gate: " + "; ".join(d["gate_reasons"]))
            st.write("Plan: " + "; ".join(d["plan_why"]) if d["plan_why"] else "Plan: policy defaults for this bucket.")
            st.table([{k: v for k, v in d["gate"].items() if k in ("risk_sim", "easy_sim", "top_sim", "math_score", "risk_flags")}])
        if len(d["attempts"]) > 0:
            with st.expander("Confidence per attempt (escalation ladder)"):
                st.table(d["attempts"])
    with right:
        st.header(f.label)
        render_side(f, last["scored"])
        if f.detail.get("verifier_agrees") is not None:
            st.caption(f"Verifier verdict: {'agrees' if f.detail['verifier_agrees'] else 'disagrees'} "
                       f"(score {f.detail.get('verifier_score')}); it is logged but does not change the answer.")
    st.divider()
    st.caption("One question is an anecdote. The evidence is the 46-query held-out test in the README: matches the full "
               "pipeline's accuracy at about 30% of its latency, and is far more accurate than a single fixed model.")
else:
    st.info("Pick an example or type a question, then press Run.")