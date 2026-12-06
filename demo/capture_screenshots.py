"""Drive the Streamlit app through the five demo interactions and screenshot each step.

    pip install playwright && playwright install chromium     # once
    python demo/capture_screenshots.py                # live (keys in .env)
    python demo/capture_screenshots.py --rehearsal    # no keys: scripted model decisions

Starts `streamlit run app.py` on a spare port, types each demo message, opens the "Why this answer?"
panel, injects the vector-store fault for D5 through the sidebar, and saves PNGs to
demo/evidence/<live|rehearsal>/screenshots/. If a browser can't be installed (some lab images),
take the same screenshots by hand following DEMO_SCRIPT.md.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
from run_demo import DEMO  # noqa: E402

PORT = int(os.getenv("DEMO_PORT", "8502"))


def wait_health(timeout: float = 90) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if urllib.request.urlopen(f"http://localhost:{PORT}/_stcore/health", timeout=2).read() == b"ok":
                return
        except Exception:
            time.sleep(1)
    raise RuntimeError("Streamlit did not become healthy")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rehearsal", action="store_true")
    ap.add_argument("--python", default=sys.executable, help="interpreter that has streamlit installed")
    ap.add_argument("--chrome", default=os.getenv("CHROME_PATH"), help="optional path to a Chrome/Chromium binary")
    args = ap.parse_args()
    from playwright.sync_api import sync_playwright

    mode = "rehearsal" if args.rehearsal else "live"
    out = ROOT / "demo" / "evidence" / mode / "screenshots"
    state = ROOT / "demo" / "evidence" / mode / "ui_state"
    shutil.rmtree(out, ignore_errors=True)
    shutil.rmtree(state, ignore_errors=True)
    out.mkdir(parents=True)
    env = {**os.environ, "LOG_DIR": str(state / "logs"), "MEMORY_DIR": str(state / "memory"),
           "FEEDBACK_PATH": str(state / "feedback" / "feedback.jsonl"), "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false"}
    if args.rehearsal:
        env.update({"DEMO_MODE": "rehearsal", "DRY_RUN": "true"})
    server = subprocess.Popen([args.python, "-m", "streamlit", "run", "app.py", "--server.port", str(PORT),
                               "--server.headless", "true"], cwd=ROOT, env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    shots = []
    try:
        wait_health()
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=args.chrome) if args.chrome else pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
            page.goto(f"http://localhost:{PORT}/", wait_until="networkidle")
            page.wait_for_selector('[data-testid="stChatInput"] textarea', timeout=60000)
            time.sleep(1.5)

            def snap(name: str) -> None:
                time.sleep(0.8)
                path = out / f"{name}.png"
                page.screenshot(path=str(path))
                shots.append(path.name)

            def ask(text: str) -> None:
                n = page.locator('[data-testid="stChatMessage"]').count()
                box = page.locator('[data-testid="stChatInput"] textarea')
                box.fill(text)
                box.press("Enter")
                page.wait_for_function(f"document.querySelectorAll('[data-testid=\"stChatMessage\"]').length >= {n + 2}",
                                       timeout=180000)
                time.sleep(1.2)
                exp = page.locator('[data-testid="stExpander"] summary:has-text("Why this answer?")').last
                exp.click()
                time.sleep(0.8)
                # put the customer's message at the top so the question, answer and evidence are in one shot
                page.locator('[data-testid="stChatMessage"]').nth(-2).evaluate("e => e.scrollIntoView({block: 'start'})")

            def new_conversation() -> None:
                page.get_by_role("button", name="New conversation").click()
                time.sleep(2)

            def pick(index: int, option: str) -> None:
                # sidebar selectboxes in order: 0 = Component, 1 = Mode (react-aria listboxes in recent Streamlit)
                opener = page.locator('[data-testid="stSidebar"] button[aria-haspopup="listbox"]').nth(index)
                for _ in range(4):  # the first click after a rerun sometimes only focuses the field
                    opener.click()
                    time.sleep(0.8)
                    if page.get_by_role("option").count():
                        break
                page.get_by_role("option", name=option).first.click()
                time.sleep(1)

            snap("00_start")
            for d in DEMO:
                if d["id"] != "D1":
                    new_conversation()
                if d.get("faults"):
                    page.locator('[data-testid="stExpander"] summary:has-text("Fault injection")').click()
                    comp, rule = d["faults"].split(":", 1)
                    pick(0, comp)
                    pick(1, rule)
                    page.get_by_role("button", name="Inject").click()
                    time.sleep(2)
                    snap(f"{d['id']}_0_fault_injected")
                for i, msg in enumerate(d["turns"], start=1):
                    ask(msg)
                    snap(f"{d['id']}_{i}")
                if d.get("faults"):
                    page.get_by_role("button", name="Clear all").click()
                    time.sleep(1.5)
            page.get_by_role("tab", name="Operations").click()
            time.sleep(2)
            snap("D6_operations_tab")
            browser.close()
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
        shutil.rmtree(state / "memory", ignore_errors=True)
    print("Saved:", ", ".join(shots), "to", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
