"""
healthcheck.py: run before deploying (and in CI).

    python healthcheck.py            # offline checks
    python healthcheck.py --online   # also calls OpenAI and Pinecone once
    python healthcheck.py --service  # also starts the service and sends one test message
    python healthcheck.py --metrics  # v1.3.0: alert rules on the last 200 requests in LOG_DIR/metrics.jsonl
                                     # (exit 1 on a critical alert: run it from a scheduler or after a deploy)

Exit code 0 = ready (possibly degraded), 1 = a blocking problem was found.
"""
import argparse
import json
import sys

import config as cfgmod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Deployment readiness checks")
    ap.add_argument("--online", action="store_true", help="call OpenAI and Pinecone once each")
    ap.add_argument("--service", action="store_true", help="start the service and send one test message")
    ap.add_argument("--metrics", action="store_true", help="evaluate alert rules on recent production metrics")
    args = ap.parse_args(argv)
    if args.metrics:
        return metrics_alerts()
    try:
        cfg = cfgmod.load_config()
    except cfgmod.ConfigError as exc:
        print(f"[FAIL] configuration: {exc}")
        return 1
    checks = cfgmod.doctor(cfg, online=args.online)
    icon = {"ok": "[ OK ]", "warn": "[WARN]", "fail": "[FAIL]"}
    for c in checks:
        print(f"{icon[c.status]} {c.name:<28} {c.detail}")
    failed = [c for c in checks if c.status == "fail"]
    if args.service and not failed:
        from service import SupportService
        svc = SupportService(cfg)
        sid = svc.new_session("healthcheck")
        r = svc.handle(sid, "healthcheck", "What's the fee for GBP payouts?")
        print(f"[{' OK ' if r.outcome != 'exception' else 'FAIL'}] {'service round trip':<28} outcome={r.outcome} "
              f"route={r.route} latency={r.latency_ms:.0f}ms")
        print(json.dumps(svc.health(), indent=2))
        svc.shutdown()
        if r.outcome == "exception":
            failed.append(r)
    print(f"\n{'NOT READY' if failed else 'READY'}: {len(failed)} blocking, "
          f"{sum(c.status == 'warn' for c in checks)} warnings")
    return 1 if failed else 0


def metrics_alerts(last_n: int = 200) -> int:
    import observability as obs
    cfg = cfgmod.load_config()
    rows = obs.MetricsRecorder(cfg.log_dir / "metrics.jsonl").load(last_n)
    summary = obs.summarise_metrics(rows)
    alerts = obs.evaluate_alerts(summary)
    print(json.dumps({k: summary.get(k) for k in ["requests", "fallback_rate", "error_rate", "degraded_rate", "p95_ms",
                                                  "unhandled_exceptions", "safety"]}, indent=2))
    for a in alerts:
        print(f"[{a['severity'].upper():>8}] {a['alert']}: {a['value']} (threshold {a['threshold']}). {a['action']}")
    crit = [a for a in alerts if a["severity"] == "critical"]
    print(f"\n{'ALERT' if crit else 'OK'}: {len(crit)} critical, {len(alerts) - len(crit)} warnings over {summary.get('requests', 0)} requests")
    return 1 if crit else 0


if __name__ == "__main__":
    sys.exit(main())
