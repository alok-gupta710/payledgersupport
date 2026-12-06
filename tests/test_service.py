"""Deployment-readiness tests: config, doctor, logging, latency capture and every graceful-failure path."""
import json

import pytest

import config
import scenarios


def test_config_rejects_bad_values(monkeypatch):
    monkeypatch.setenv("REQUEST_TIMEOUT_S", "-3")
    with pytest.raises(config.ConfigError):
        config.load_config()


def test_fault_injection_forbidden_in_prod(monkeypatch):
    monkeypatch.setenv("APP_ENV", "prod")
    monkeypatch.setenv("FAULTS", "llm:timeout")
    with pytest.raises(config.ConfigError):
        config.load_config()


def test_doctor_has_no_blocking_failures_offline(tmp_cfg):
    checks = config.doctor(tmp_cfg)
    assert not [c for c in checks if c.status == "fail"], [c for c in checks if c.status == "fail"]


def test_normal_request_is_logged_with_latency(svc, tmp_cfg):
    sid = svc.new_session("t-user")
    r = svc.handle(sid, "t-user", scenarios.QUESTION)
    assert r.outcome == "ok" and r.route == "resolved" and "5.00" in r.answer
    assert r.latency_ms > 0 and "retrieval" in r.stages_ms
    rows = [json.loads(l) for l in (tmp_cfg.log_dir / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["request_id"] == r.request_id
    app_log = (tmp_cfg.log_dir / "app.jsonl").read_text()
    assert r.request_id in app_log and "GBP payouts" not in app_log  # IDs and timings logged, never message text


@pytest.mark.parametrize("sid", [s["id"] for s in scenarios.SCENARIOS])
def test_every_fault_is_graceful(svc, sid):
    rows = scenarios.run_fault_matrix(svc, [s for s in scenarios.SCENARIOS if s["id"] == sid])
    for row in rows:
        assert row["answer"], "the customer always gets a reply"
        assert "Traceback" not in row["answer"]
        if sid in {"F1_llm_timeout", "F3_llm_auth_then_fast_fail", "F6_all_retrieval_down", "F8_slow_llm_deadline", "F11_unhandled_bug"}:
            assert row["route"] == "escalated" and row["ticket"] != "-", "failures that block an answer escalate with a ticket"
        if sid in {"F4_vector_store_down", "F5_embeddings_down"}:
            assert row["outcome"] == "degraded" and "5.00" in row["answer"], "fallback retrieval still answers"


def test_llm_auth_opens_circuit_and_fails_fast(svc):
    rows = scenarios.run_fault_matrix(svc, [s for s in scenarios.SCENARIOS if s["id"] == "F3_llm_auth_then_fast_fail"])
    assert rows[0]["llm_breaker"] == "open"
    assert rows[1]["latency_ms"] < 50 and "temporarily unavailable" in rows[1]["answer"]


def test_breaker_recovers_after_cooldown(svc):
    steps = scenarios.breaker_recovery_timeline(svc, cooldown_s=0.3)
    assert [s["breaker_after"] for s in steps] == ["open", "open", "open", "closed", "closed"]
    assert steps[-1]["outcome"] == "ok"


def test_feedback_is_buffered_then_flushed(svc):
    out = scenarios.feedback_buffering(svc)
    assert out == {"accepted_while_store_down": True, "buffered": 1, "flushed_after_recovery": 1, "left_in_buffer": 0}


def test_metrics_summary_has_percentiles(svc):
    sid = svc.new_session("m")
    for _ in range(3):
        svc.handle(sid, "m", scenarios.QUESTION)
    m = svc.metrics_summary()
    assert m["requests"] >= 3 and m["p95_ms"] >= m["p50_ms"] and "llm" in m["stages"]
