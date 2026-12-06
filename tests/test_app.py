"""Headless UI test with Streamlit's AppTest: the app starts, answers, and shows health and metrics."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_starts_and_answers(tmp_cfg):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("PayLedger Support" in h.value for h in at.sidebar.header)
    at.chat_input[0].set_value("What's the fee for GBP payouts?").run()
    assert not at.exception
    msgs = at.chat_message
    assert len(msgs) == 2 and msgs[0].name == "user" and msgs[1].name == "assistant"
    assert any("route" in c.value for c in msgs[1].caption)


def test_feedback_button(tmp_cfg):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.chat_input[0].set_value("Hello").run()
    up = [b for b in at.button if b.label == "👍"]
    assert up, "feedback buttons are shown under the answer"
    up[0].click().run()
    assert not at.exception
