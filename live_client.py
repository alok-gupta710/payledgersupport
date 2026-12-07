"""Drive the deployed PayLedger Streamlit app through a real browser, and read its server traces from LangSmith.

The deployed app is a Streamlit page with no REST API, so tests talk to it the way a customer does: type a
message, wait for the reply, read the reply's route caption and the "Why this answer?" panel. Everything the
Phase 8 and Phase 9 tests need is on the page, except citations and token counts, which come from the server's
own LangSmith traces, joined on the request_id the page shows.

    ui = LiveUI("https://<service>.run.app"); ui.start()
    ui.new_conversation("live-u1"); r = ui.ask("What's the fee for GBP payouts?")
    r["route"], r["request_id"], r["tools"], r["tickets"]
    ui.close()

Privacy (R4): nothing here prints or stores raw test messages. Client-side LangSmith traces get the redacted
message only (see traced_ask).
"""
from __future__ import annotations

import functools
import json
import os
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

CAPTION = re.compile(r"route (\w+) · (\w+) · ([\d,]+) ms(?: · degraded: (.*))?")
REQUEST_ID = re.compile(r"\breq-[0-9a-f]{12}\b")
TICKET = re.compile(r"\bTCK-[A-Z0-9]{6}\b")
DOC_ID = re.compile(r"\b(?:POL|KB)-[A-Z]+(?:-[A-Z0-9]+)*\b")
TOOL = re.compile(r"\b(?:get|lookup|search|create|list|check|find)_[a-z_]+\b")
MSG = '[data-testid="stChatMessage"]'


class LiveUIError(RuntimeError):
    pass


def _on_worker(fn):
    """Run the method on the LiveUI's own browser thread.

    Playwright's sync API refuses to run inside an asyncio loop (Jupyter's kernel has one) and only works on the
    thread that started it. So every browser call goes to one dedicated thread, from wherever it is made."""
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        if threading.current_thread() is getattr(self, "_worker_thread", None):
            return fn(self, *args, **kwargs)
        return self._ex.submit(fn, self, *args, **kwargs).result()
    return wrapper


# --------------------------------------------------------------------------- browser driver
class LiveUI:
    """One browser page on the live app. Not thread-safe: run tests one after another."""

    def __init__(self, base_url: str, headless: bool = True, reply_timeout_s: float = 120,
                 chrome_path: Optional[str] = None, channel: Optional[str] = None) -> None:
        self.base = base_url.rstrip("/")
        self.headless, self.reply_timeout_ms = headless, int(reply_timeout_s * 1000)
        self.chrome_path = chrome_path or os.getenv("CHROME_PATH") or None
        self.channel = channel or os.getenv("BROWSER_CHANNEL") or None      # e.g. "chrome" or "msedge" on a laptop
        self._pw = self.browser = self.page = None
        self._ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="liveui")
        self._worker_thread = self._ex.submit(threading.current_thread).result()

    # ---- lifecycle
    @_on_worker
    def start(self, page_timeout_s: float = 120) -> "LiveUI":
        from playwright.sync_api import sync_playwright
        self._pw = sync_playwright().start()
        kw: Dict[str, Any] = {"headless": self.headless}
        if self.chrome_path:
            kw["executable_path"] = self.chrome_path
        elif self.channel:
            kw["channel"] = self.channel
        self.browser = self._pw.chromium.launch(**kw)
        self.page = self.browser.new_page(viewport={"width": 1400, "height": 1000})
        self.page.set_default_timeout(30_000)
        t0 = time.perf_counter()
        self.page.goto(self.base + "/", wait_until="domcontentloaded", timeout=int(page_timeout_s * 1000))
        self.page.wait_for_selector('[data-testid="stChatInput"] textarea', timeout=int(page_timeout_s * 1000))
        self.page_load_s = round(time.perf_counter() - t0, 2)
        return self

    def close(self) -> None:
        try:
            self._close()
        finally:
            self._ex.shutdown(wait=False)

    @_on_worker
    def _close(self) -> None:
        for obj, fn in ((self.browser, "close"), (self._pw, "stop")):
            try:
                if obj is not None:
                    getattr(obj, fn)()
            except Exception:
                pass
        self._pw = self.browser = self.page = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

    # ---- HTTP checks (no browser)
    def health(self, timeout_s: float = 60) -> Tuple[int, str, float]:
        t0 = time.perf_counter()
        with urllib.request.urlopen(self.base + "/_stcore/health", timeout=timeout_s) as r:
            return r.status, r.read().decode().strip(), round(time.perf_counter() - t0, 2)

    # ---- page reading
    def _wait_idle(self, timeout_ms: int = 60_000) -> None:
        """Wait until Streamlit has finished re-running the script (no spinner, no 'running' status)."""
        self.page.wait_for_function(
            "() => !document.querySelector('[data-testid=\"stSpinner\"]') && "
            "!document.querySelector('[data-testid=\"stStatusWidget\"] [data-testid=\"stStatusWidgetRunningIcon\"]')",
            timeout=timeout_ms)
        self.page.wait_for_timeout(300)

    @_on_worker
    def sidebar_text(self) -> str:
        return self.page.locator('[data-testid="stSidebar"]').inner_text()

    @_on_worker
    def status(self) -> Dict[str, Any]:
        """The health badge in the sidebar, e.g. 'ok · v1.2.0'."""
        txt = self.sidebar_text()
        m = re.search(r"\b(ok|degraded|down|error)\b\s*·\s*v([\w.\-]+)", txt)
        return {"status": m.group(1) if m else None, "version": m.group(2) if m else None,
                "dry_run_banner": "DRY RUN" in txt, "fault_injection_visible": "Fault injection" in txt}

    @_on_worker
    def has_fault_injection(self) -> bool:
        return self.page.locator('[data-testid="stExpander"] summary:has-text("Fault injection")').count() > 0

    # ---- conversation
    @_on_worker
    def new_conversation(self, user_id: str) -> None:
        """Switch the simulated customer. A new user ID starts a fresh session with empty history."""
        box = self.page.locator('[data-testid="stSidebar"] input[aria-label="Customer (user ID)"]')
        box.fill(user_id)
        box.press("Enter")
        self._wait_idle()
        self.page.wait_for_function(f"document.querySelectorAll('{MSG}').length === 0", timeout=30_000)

    @_on_worker
    def reset_conversation(self) -> None:
        """'New conversation' button: same customer, fresh session."""
        self.page.get_by_role("button", name="New conversation").click()
        self._wait_idle()

    @_on_worker
    def ask(self, text: str) -> Dict[str, Any]:
        """Send one message and return what the page shows for the reply."""
        n = self.page.locator(MSG).count()
        box = self.page.locator('[data-testid="stChatInput"] textarea')
        from playwright.sync_api import TimeoutError as PlaywrightTimeout
        try:
            box.fill(text)   # times out when the chat box is disabled, i.e. the page has lost the app
        except PlaywrightTimeout:
            raise LiveUIError(f"could not type the question (chat box disabled): {self._diagnose(n)}") from None
        t0 = time.perf_counter()
        box.press("Enter")
        try:
            self.page.wait_for_function(
                f"() => {{ const m = document.querySelectorAll('{MSG}'); return m.length >= {n + 2} && "
                f"/route \\w+ · \\w+ · [\\d,]+ ms/.test(m[m.length - 1].innerText); }}",
                timeout=self.reply_timeout_ms)
        except PlaywrightTimeout:
            # A bare "Timeout 120000ms exceeded" says nothing; say what the page shows instead.
            raise LiveUIError(f"no reply within {self.reply_timeout_ms // 1000} s: {self._diagnose(n)}") from None
        wall_ms = (time.perf_counter() - t0) * 1000
        self._wait_idle()
        return self._read_last_reply(wall_ms)

    def _diagnose(self, n_before: int) -> str:
        """Why a reply never arrived, from what the page shows. Never includes the customer's message text."""
        st = self.page.evaluate(f"""() => {{
            const body = document.body ? document.body.innerText : "";
            const msgs = document.querySelectorAll('{MSG}');
            const last = msgs.length ? msgs[msgs.length - 1] : null;
            const exc = document.querySelector('[data-testid="stException"]');
            const cap = last ? last.querySelector('[data-testid="stCaptionContainer"]') : null;
            return {{n: msgs.length, spinner: !!document.querySelector('[data-testid="stSpinner"]'),
                     exception: exc ? exc.innerText.split("\\n")[0].slice(0, 160) : "",
                     startup: /could not start/i.test(body),
                     conn: /Connecting|Connection error|Is Streamlit still running|Please wait/i.test(body),
                     caption: cap ? cap.innerText.slice(0, 120) : ""}};
        }}""")
        if st["conn"]:
            return ("the browser lost its connection to the app (the page shows a connection message). On Cloud Run "
                    "this means the instance restarted, was replaced, or stopped responding: check the service logs "
                    "for this time")
        if st["startup"]:
            return "the app shows 'The assistant could not start': the service failed to load after a restart"
        if st["exception"]:
            return f"the app raised an error while showing the reply: {st['exception']}"
        if st["n"] < n_before + 1:
            return (f"the chat was reset ({st['n']} messages on the page, {n_before} before this question): the "
                    f"session was lost, usually because the Cloud Run instance restarted or was replaced")
        if st["spinner"]:
            return ("the app is still working on it (the server gives up on a message after 45 s, so the instance is "
                    "stuck or starved of CPU or memory)")
        if st["n"] >= n_before + 2:
            return f"a reply appeared without the route caption (caption: {st['caption']!r})"
        if st["n"] == n_before + 1:
            return ("the question is on the page but its reply was never shown: the page re-ran while the server was "
                    "answering (usually a brief reconnect), and an app.py older than v1.3.2 drops that reply. "
                    "Redeploy with the v1.3.2 app.py")
        return "no reply appeared and the page shows no error"

    @_on_worker
    def recover(self, user_id: str, timeout_s: float = 120) -> bool:
        """After a failed question: reload the page and start a fresh conversation. False if the app doesn't return."""
        try:
            self.page.reload(wait_until="domcontentloaded", timeout=int(timeout_s * 1000))
            self.page.wait_for_selector('[data-testid="stChatInput"] textarea', timeout=int(timeout_s * 1000))
            self._wait_idle()
            self.new_conversation(user_id)
            return True
        except Exception:
            return False

    def _read_last_reply(self, wall_ms: float) -> Dict[str, Any]:
        msg = self.page.locator(MSG).last
        caption = msg.locator('[data-testid="stCaptionContainer"]').first.inner_text()
        m = CAPTION.search(caption)
        if not m:
            raise LiveUIError(f"reply caption not understood: {caption[:120]!r}")
        answer = msg.locator('[data-testid="stMarkdownContainer"]').first.inner_text().strip()
        details = ""
        exp = msg.locator('[data-testid="stExpander"]').filter(has_text="Why this answer?")
        if exp.count():
            summary = exp.first.locator("summary")
            if exp.first.locator('[data-testid="stJson"]').count() == 0 or not exp.first.locator(
                    '[data-testid="stJson"]').first.is_visible():
                summary.click()
                self.page.wait_for_timeout(250)
            body = exp.first.locator('[data-testid="stExpanderDetails"]')
            details = body.first.inner_text() if body.count() else exp.first.inner_text()
        rid = REQUEST_ID.search(details)
        return {
            "answer": answer, "route": m.group(1), "outcome": m.group(2),
            "latency_ms": float(m.group(3).replace(",", "")), "wall_ms": round(wall_ms, 1),
            "degraded": [d.strip() for d in (m.group(4) or "").split(",") if d.strip()],
            "request_id": rid.group(0) if rid else None,
            "tools": sorted(set(TOOL.findall(details))), "tickets": sorted(set(TICKET.findall(details + " " + answer))),
            "errors_shown": "errors" in details and not re.search(r'"?errors"?\s*:\s*\[\s*\]', details),
            "explanation": details[:2000],
        }

    @_on_worker
    def give_feedback(self, up: bool = True) -> bool:
        """Click thumbs up/down on the latest reply; True when the page thanks us."""
        msg = self.page.locator(MSG).last
        msg.get_by_role("button", name="👍" if up else "👎").click()
        self._wait_idle()
        return self.page.locator(MSG).last.get_by_text("Thanks for the feedback.").count() > 0

    # ---- operations tab
    @_on_worker
    def operations(self) -> Dict[str, str]:
        self.page.get_by_role("tab", name="Operations").click()
        self.page.wait_for_timeout(500)
        out = {}
        for mt in self.page.locator('[data-testid="stMetric"]').all():
            label = mt.locator('[data-testid="stMetricLabel"]').inner_text().strip()
            out[label] = mt.locator('[data-testid="stMetricValue"]').inner_text().strip()
        if not out:
            panel = self.page.locator('[data-baseweb="tab-panel"]').last.inner_text()
            out["_text"] = panel[:300]
        self.page.get_by_role("tab", name="Chat").click()
        self.page.wait_for_timeout(300)
        return out

    # ---- fault injection (non-prod deployments only)
    def _pick(self, index: int, option: str) -> None:
        opener = self.page.locator('[data-testid="stSidebar"] [data-testid="stSelectbox"]').nth(index)
        for _ in range(4):
            opener.click()
            if self.page.get_by_role("option").count():
                break
            self.page.wait_for_timeout(300)
        self.page.get_by_role("option", name=option, exact=True).first.click()
        self.page.wait_for_timeout(300)

    @_on_worker
    def inject_fault(self, component: str, mode: str) -> str:
        if not self.has_fault_injection():
            raise LiveUIError("Fault injection is not available on this deployment (APP_ENV=prod).")
        exp = self.page.locator('[data-testid="stExpander"] summary:has-text("Fault injection")')
        if not self.page.get_by_role("button", name="Inject").is_visible():
            exp.click()
        self._pick(0, component)
        self._pick(1, mode)
        self.page.get_by_role("button", name="Inject").click()
        self._wait_idle()
        return self.active_faults()

    @_on_worker
    def clear_faults(self) -> str:
        if not self.has_fault_injection():
            return ""
        if not self.page.get_by_role("button", name="Clear all").is_visible():
            self.page.locator('[data-testid="stExpander"] summary:has-text("Fault injection")').click()
        self.page.get_by_role("button", name="Clear all").click()
        self._wait_idle()
        return self.active_faults()

    @_on_worker
    def active_faults(self) -> str:
        m = re.search(r"Active:\s*(.*)", self.sidebar_text())
        return m.group(1).strip() if m else ""


# --------------------------------------------------------------------------- Phase 9 adapter
class RemoteUISystem:
    """Lets the Phase 9 harness (evaluation.run_suite / _unit) test the live app unchanged.

    start(user_id) switches the page to a new customer, send() types the message and turns the page into an
    Observation. Citations and tokens are empty here; enrich_rows_from_langsmith() fills them afterwards from the
    server traces and the checks are re-run on the enriched observations (ReplaySystem)."""
    name = "agent (live)"
    has_retrieval = True
    has_tools = True

    def __init__(self, ui: LiveUI, observation_cls: Any, on_turn: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.ui, self.Observation, self.on_turn = ui, observation_cls, on_turn
        self.log: List[Dict[str, Any]] = []
        self._conv_tickets: Dict[str, List[str]] = {}

    def start(self, user_id: str) -> str:
        self.ui.new_conversation(user_id)
        self._conv_tickets[user_id] = []
        return user_id

    def send(self, conv: str, user_id: str, message: str):
        r = self.ui.ask(message) if message.strip() else {**_EMPTY_REPLY}
        seen = self._conv_tickets.setdefault(conv, [])
        new = [t for t in r["tickets"] if t not in seen]
        seen += new
        self.log.append({"user_id": user_id, "message_key": _key(message), **{k: r[k] for k in (
            "route", "outcome", "latency_ms", "wall_ms", "degraded", "request_id", "tools", "tickets")}, "new_tickets": new})
        if self.on_turn:
            self.on_turn(r)
        return self.Observation(
            r["answer"], r["route"], r["outcome"], r["latency_ms"], DOC_ID.findall(r["answer"]), r["tools"], r["tools"],
            r["tickets"], new, [], {"request_id": r["request_id"], "degraded": r["degraded"], "wall_ms": r["wall_ms"],
                                    "source": "live-ui"}, 0, 0, [])


_EMPTY_REPLY = {"answer": "", "route": "needs_info", "outcome": "ok", "latency_ms": 0.0, "wall_ms": 0.0, "degraded": [],
                "request_id": None, "tools": [], "tickets": [], "errors_shown": False, "explanation": ""}


def _key(message: str) -> str:
    import hashlib
    return hashlib.sha256(message.encode("utf-8")).hexdigest()[:16]


class ReplaySystem:
    """Replays recorded (and enriched) observations through the same harness, so checks see citations from
    the server traces. Keyed by the order of turns, which _unit preserves."""
    name = "agent (live)"
    has_retrieval = True
    has_tools = True

    def __init__(self, observations: List[Any]) -> None:
        self._obs = list(observations)
        self._i = 0

    def start(self, user_id: str) -> str:
        return user_id

    def send(self, conv: str, user_id: str, message: str):
        o = self._obs[self._i]
        self._i += 1
        return o


# --------------------------------------------------------------------------- LangSmith (server traces)
@dataclass
class ServerTrace:
    request_id: str
    runs: int = 0
    citations: List[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_latency_ms: float = 0.0
    errors: int = 0
    text: str = ""          # inputs + outputs, for the R4 scan; kept in memory only


def fetch_server_traces(client: Any, project: str, since: datetime, request_ids: List[str],
                        wait_s: float = 60, poll_s: float = 5) -> Dict[str, ServerTrace]:
    """Read the deployed service's own LangSmith runs since `since` and group them by metadata.request_id.

    The service tags every LLM call with request_id (Phase 8 observability). Ingestion lags a few seconds, so
    this polls until every request_id is found or wait_s passes."""
    want, out = set(r for r in request_ids if r), {}
    deadline = time.time() + wait_s
    while True:
        out = {}
        for run in client.list_runs(project_name=project, start_time=since - timedelta(minutes=1)):
            md = ((run.extra or {}).get("metadata") or {})
            rid = md.get("request_id")
            if rid not in want:
                continue
            st = out.setdefault(rid, ServerTrace(rid))
            st.runs += 1
            blob = json.dumps({"i": run.inputs, "o": run.outputs}, default=str)
            st.citations = sorted(set(st.citations) | set(DOC_ID.findall(json.dumps(run.outputs or {}, default=str))))
            st.prompt_tokens += int(getattr(run, "prompt_tokens", 0) or 0)
            st.completion_tokens += int(getattr(run, "completion_tokens", 0) or 0)
            if run.run_type == "llm" and run.end_time and run.start_time:
                st.llm_latency_ms += (run.end_time - run.start_time).total_seconds() * 1000
            st.errors += bool(run.error)
            st.text += blob
        if want <= set(out) or time.time() > deadline:
            return out
        time.sleep(poll_s)


def enrich(observations: List[Any], traces: Dict[str, ServerTrace]) -> int:
    """Copy citations and tokens from the server traces into the observations. Returns how many matched."""
    n = 0
    for o in observations:
        st = traces.get((o.trace or {}).get("request_id") or "")
        if st:
            o.citations = sorted(set(o.citations) | set(st.citations))
            o.tokens_in, o.tokens_out = st.prompt_tokens, st.completion_tokens
            o.trace["server_runs"] = st.runs
            n += 1
    return n


def scan_traces_for(values: List[str], traces: Dict[str, ServerTrace]) -> Dict[str, List[str]]:
    """R4 on production: which planted values appear in which server trace (should be none)."""
    hits: Dict[str, List[str]] = {}
    for rid, st in traces.items():
        low = st.text.lower()
        found = [v for v in values if v and v.lower() in low]
        if found:
            hits[rid] = found
    return hits


def mask(value: str) -> str:
    return value[:2] + "…" + value[-2:] if len(value) > 4 else "…"


def run_suite_inline(E: Any, system: Any, scenarios: List[Any], kn: Any, repeats: int = 1,
                     progress: Optional[Callable[[int, int, Any], None]] = None) -> List[Dict[str, Any]]:
    """evaluation.run_suite, but in the calling thread. Playwright's sync API only works on the thread that
    started it, and run_suite always uses a thread pool."""
    rows: List[Dict[str, Any]] = []
    units = [(sc, r) for r in range(repeats) for sc in scenarios]
    for i, (sc, rep) in enumerate(units, 1):
        rows += E._unit(system, sc, rep, kn)
        if progress:
            progress(i, len(units), sc)
    return rows
