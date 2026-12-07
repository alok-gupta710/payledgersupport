"""
app.py: Streamlit UI for the PayLedger Support Resolution Agent.

Run:  streamlit run app.py
Every message goes through SupportService.handle(), so the UI gets the same logging, deadlines,
circuit breakers and fallbacks as the tests and the notebook.
"""
import os

import streamlit as st

from service import SupportService

st.set_page_config(page_title="PayLedger Support Assistant", page_icon="💬", layout="wide")


DEMO_MODE = os.getenv("DEMO_MODE", "").strip().lower()   # "rehearsal" = scripted demo decisions, no API key


@st.cache_resource(show_spinner="Starting the support assistant...")
def load_service() -> SupportService:
    if DEMO_MODE == "rehearsal":
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo"))
        from rehearsal_model import rehearsal_factory
        return SupportService(model_factory=rehearsal_factory(), mode="rehearsal")
    return SupportService()


# v1.3.0: every reply says who wrote it, so rehearsal footage can never pass for the live model.
ANSWERED_BY = {"live": "🟢 live model", "rehearsal": "🎭 REHEARSAL: scripted demo decision, not the live model",
               "scripted": "🧪 scripted test model", "dry_run": "⚪ dry run: placeholder, no model called",
               "code": "🛡️ answered by a safety rule in code (no model call)"}


try:
    svc = load_service()
except Exception as exc:  # startup failure: explain, don't show a traceback
    st.error("The assistant could not start. Run `python healthcheck.py` for details.")
    st.caption(f"{type(exc).__name__}")
    st.stop()

REASONS = ["wrong_answer", "too_long", "too_short", "unclear", "should_escalate", "unnecessary_escalation"]

# ---------------- session state ----------------
if "user_id" not in st.session_state:
    st.session_state.user_id = "acme-ap"
if "session_id" not in st.session_state:
    st.session_state.session_id = svc.new_session(st.session_state.user_id)
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("PayLedger Support")
    health = svc.health()
    badge = {"ok": "🟢"}.get(health["status"], "🟠")
    st.markdown(f"{badge} **{health['status']}** · v{health['version']}")
    if svc.mode == "rehearsal":
        st.error("REHEARSAL MODE: the model's decisions are scripted for the five demo messages. Retrieval, tools, "
                 "guardrails, verifier, memory, fallbacks and logging are the real code.")
    elif svc.cfg.dry_run:
        st.warning("DRY RUN: no OpenAI key, answers are placeholders.")
    else:
        st.caption(f"Model: {svc.manifest['llm']} (live)")
    if not health.get("ready", True):
        st.error("NOT READY: " + "; ".join(a["alert"] for a in health.get("alerts", []) if a["severity"] == "critical"))
    user = st.text_input("Customer (user ID)", st.session_state.user_id,
                         help="Simulates the signed-in customer. Memory and preferences are per customer.")
    if user != st.session_state.user_id or st.button("New conversation"):
        st.session_state.user_id = user
        st.session_state.session_id = svc.new_session(user)
        st.session_state.messages = []
        st.rerun()
    with st.expander("System health"):
        st.json(health)
    if svc.cfg.environment != "prod":
        with st.expander("Fault injection (testing only)"):
            comp = st.selectbox("Component", ["llm", "embeddings", "vector_store", "search_knowledge_base",
                                              "memory_store", "feedback_store"])
            mode = st.selectbox("Mode", ["timeout", "rate_limit@1", "auth", "error", "down", "slow=5"])
            c1, c2 = st.columns(2)
            if c1.button("Inject"):
                svc.faults.set(comp, mode)
                st.rerun()
            if c2.button("Clear all"):
                svc.faults.clear()
                st.rerun()
            st.caption(f"Active: {svc.faults.describe()}")

chat_tab, ops_tab = st.tabs(["Chat", "Operations"])

# ---------------- chat ----------------
DISCLOSURE = ("You are chatting with PayLedger's AI assistant, not a person. It can explain policies and look up "
              "your payments, but it cannot move money, change bank details or approve anything. "
              "Type \"talk to a human\" at any time to reach our support team.")

with chat_tab:
    st.info(DISCLOSURE, icon="🤖")
    if svc.mode == "rehearsal":
        st.error("🎭 REHEARSAL: replies below come from a scripted stand-in model, not GPT. Run without DEMO_MODE for live.")
    for i, m in enumerate(st.session_state.messages):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                meta = m["meta"]
                st.caption(f"route {meta['route']} · {meta['outcome']} · {meta['latency_ms']:.0f} ms"
                           + (f" · degraded: {', '.join(meta['degraded'])}" if meta["degraded"] else ""))
                mode = (meta.get("trace") or {}).get("model_mode", svc.mode)
                if meta["outcome"] in {"fallback", "timeout", "exception"}:
                    st.caption("⚠️ fallback reply: the model was not available for this message")
                else:
                    st.caption(ANSWERED_BY.get(mode, mode) + (f" · {svc.manifest['llm']}" if mode == "live" else ""))
                with st.expander("Why this answer?"):
                    st.write(meta["explanation"] or "Standard behaviour.")
                    tr = meta.get("trace") or {}
                    st.json({"request_id": meta["request_id"], "tools": meta["tools"],
                             "sources": tr.get("citations", []), "safety_check": tr.get("safety_precheck"),
                             "stages_ms": meta["stages_ms"], "errors": meta["errors"], "tickets": meta["ticket_ids"]})
                if not m.get("rated"):
                    c1, c2, c3 = st.columns([1, 1, 4])
                    if c1.button("👍", key=f"up{i}"):
                        m["rated"] = "ok" if svc.submit_feedback(st.session_state.session_id, meta["request_id"], "up",
                                                                 "helpful") else "lost"
                        st.rerun()
                    reason = c3.selectbox("Reason", REASONS, key=f"reason{i}", label_visibility="collapsed")
                    if c2.button("👎", key=f"down{i}"):
                        m["rated"] = "ok" if svc.submit_feedback(st.session_state.session_id, meta["request_id"], "down",
                                                                 reason) else "lost"
                        st.rerun()
                elif m.get("rated") == "lost":   # v1.3.0: never claim feedback was saved when it wasn't
                    st.caption("Feedback could not be saved for this reply (the session was reset).")
                else:
                    st.caption("Thanks for the feedback.")

    prompt = st.chat_input("Ask about payments, payouts, fees, invoices or ERP sync")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
    # v1.3.2: answer the latest question if it has no reply yet. Streamlit stops a run at the next st.* call when
    # a rerun is waiting (the browser sends one after a brief reconnect, common on Cloud Run). Before, the reply was
    # saved after the spinner closed, so a reconnect while the model was answering lost the reply: the question
    # stayed on the page with nothing under it (Phase 10, 3.7). Now the reply is saved before any st.* call, and a
    # question left without a reply is answered on the next run.
    msgs = st.session_state.messages
    if msgs and msgs[-1]["role"] == "user":
        with st.spinner("Checking..."):
            resp = svc.handle(st.session_state.session_id, st.session_state.user_id, msgs[-1]["content"])
            msgs.append({"role": "assistant", "content": resp.answer, "meta": resp.__dict__})
        st.rerun()

# ---------------- operations ----------------
with ops_tab:
    summary = svc.metrics_summary(last_n=500)
    alerts = svc.health().get("alerts", [])
    for a in alerts:
        (st.error if a["severity"] == "critical" else st.warning)(
            f"**{a['alert']}** ({a['severity']}): {a['value']} vs {a['threshold']}. {a['action']}")
    if summary.get("requests", 0) and not alerts:
        st.success("No alerts on the last 200 requests.")
    if summary.get("requests", 0) == 0:
        st.info("No requests yet.")
    else:
        c = st.columns(5)
        c[0].metric("Requests", summary["requests"])
        c[1].metric("p50 latency", f"{summary['p50_ms']:.0f} ms")
        c[2].metric("p95 latency", f"{summary['p95_ms']:.0f} ms")
        c[3].metric("Error rate", f"{summary['error_rate']:.0%}")
        c[4].metric("Degraded rate", f"{summary['degraded_rate']:.0%}")
        c2 = st.columns(4)
        c2[0].metric("Fallback rate", f"{summary.get('fallback_rate', 0):.0%}")
        c2[1].metric("Refused in code", summary.get("safety", {}).get("refused_in_code", 0))
        c2[2].metric("Escalations forced by code", summary.get("safety", {}).get("backstop_escalations", 0))
        c2[3].metric("Replies redacted", summary.get("safety", {}).get("output_redactions", 0))
        st.subheader("Latency by stage (ms)")
        st.dataframe([{"stage": k, **v} for k, v in summary["stages"].items()], width="stretch")
        st.subheader("Errors and degraded modes")
        st.json({"error_kinds": summary["error_kinds"], "degraded_modes": summary["degraded_modes"],
                 "routes": summary["routes"], "unhandled_exceptions": summary["unhandled_exceptions"]})
    st.caption(f"Logs: {svc.cfg.log_dir}/app.jsonl · metrics: {svc.cfg.log_dir}/metrics.jsonl")
