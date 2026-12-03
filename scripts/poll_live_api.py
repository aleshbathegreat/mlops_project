"""Standalone poller for the live /health and /stats endpoints with Resend alerts."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.alerts import send_email_alert


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "")
    if not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def check_api_once(
    base_url: str,
    *,
    timeout: float = 5.0,
    max_avg_latency_ms: float = 250.0,
    max_p95_latency_ms: float = 500.0,
    max_error_rate: float = 0.05,
    client: httpx.Client | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Poll /health and /stats once and return (ok, issues, snapshot)."""
    normalized = base_url.rstrip("/")
    issues: list[str] = []
    snapshot: dict[str, Any] = {"base_url": normalized}

    owns_client = client is None
    http = client if client is not None else httpx.Client(timeout=timeout)
    try:
        try:
            health_resp = http.get(f"{normalized}/health", timeout=timeout)
            snapshot["health_status_code"] = health_resp.status_code
            if health_resp.status_code != 200:
                issues.append(f"/health returned HTTP {health_resp.status_code}")
            else:
                try:
                    health_data = health_resp.json()
                    snapshot["health"] = health_data
                    if health_data.get("status") != "ok":
                        issues.append(
                            f"/health status={health_data.get('status')!r} (expected 'ok')"
                        )
                except ValueError as exc:
                    issues.append(f"/health invalid JSON: {exc}")
        except httpx.HTTPError as exc:
            issues.append(f"/health request failed: {type(exc).__name__}: {exc}")

        try:
            stats_resp = http.get(f"{normalized}/stats", timeout=timeout)
            snapshot["stats_status_code"] = stats_resp.status_code
            if stats_resp.status_code != 200:
                issues.append(f"/stats returned HTTP {stats_resp.status_code}")
            else:
                try:
                    stats_data = stats_resp.json()
                    snapshot["stats"] = stats_data
                except ValueError as exc:
                    issues.append(f"/stats invalid JSON: {exc}")
                    stats_data = None

                if isinstance(stats_data, dict):
                    avg_lat = float(stats_data.get("avg_latency_ms", 0.0))
                    p95_lat = float(stats_data.get("predict_p95_latency_ms", 0.0))
                    total_reqs = int(stats_data.get("total_requests", 0))
                    err_reqs = int(stats_data.get("error_responses", 0))

                    if avg_lat > max_avg_latency_ms:
                        issues.append(
                            f"avg_latency_ms={avg_lat:.2f}ms exceeds {max_avg_latency_ms:.2f}ms"
                        )
                    if p95_lat > max_p95_latency_ms:
                        issues.append(
                            f"predict_p95_latency_ms={p95_lat:.2f}ms exceeds "
                            f"{max_p95_latency_ms:.2f}ms"
                        )
                    if total_reqs > 0:
                        error_rate = err_reqs / total_reqs
                        snapshot["error_rate"] = round(error_rate, 6)
                        if error_rate > max_error_rate:
                            issues.append(
                                f"error_rate={error_rate:.2%} ({err_reqs}/{total_reqs}) "
                                f"exceeds {max_error_rate:.2%}"
                            )
        except httpx.HTTPError as exc:
            issues.append(f"/stats request failed: {type(exc).__name__}: {exc}")
    finally:
        if owns_client:
            http.close()

    return (len(issues) == 0, issues, snapshot)


def poll_and_alert(
    base_url: str,
    *,
    timeout: float = 5.0,
    max_avg_latency_ms: float = 250.0,
    max_p95_latency_ms: float = 500.0,
    max_error_rate: float = 0.05,
    client: httpx.Client | None = None,
    send_fn: Callable[[str, str], bool] = send_email_alert,
    suppress_alert: bool = False,
) -> int:
    """Check the live API once and optionally send an alert email on issues."""
    ok, issues, snapshot = check_api_once(
        base_url,
        timeout=timeout,
        max_avg_latency_ms=max_avg_latency_ms,
        max_p95_latency_ms=max_p95_latency_ms,
        max_error_rate=max_error_rate,
        client=client,
    )
    if ok:
        stats = snapshot.get("stats", {})
        print(
            f"OK {snapshot['base_url']} "
            f"total={stats.get('total_requests', '?')} "
            f"avg_ms={stats.get('avg_latency_ms', '?')} "
            f"p95_ms={stats.get('predict_p95_latency_ms', '?')}"
        )
        return 0

    issue_lines = "\n".join(f"- {item}" for item in issues)
    body = (
        f"Target: {snapshot['base_url']}\n\n"
        f"Issues detected:\n{issue_lines}\n\n"
        f"Snapshot:\n{json.dumps(snapshot, indent=2, sort_keys=True)}\n"
    )
    print(f"ALERT {snapshot['base_url']}: {'; '.join(issues)}")
    if not suppress_alert:
        send_fn(f"[MLOps][ALERT] Live API issue on {snapshot['base_url']}", body)
    return 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Poll live /health and /stats endpoints and alert on issues."
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("API_BASE_URL", "http://127.0.0.1:8000"),
        help="Base URL of running API (default: API_BASE_URL or http://127.0.0.1:8000).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="HTTP request timeout in seconds (default: 5.0).",
    )
    parser.add_argument(
        "--max-avg-latency-ms",
        type=float,
        default=_env_float("ALERT_MAX_AVG_LATENCY_MS", 250.0),
        help="Alert threshold for avg_latency_ms.",
    )
    parser.add_argument(
        "--max-p95-latency-ms",
        type=float,
        default=_env_float("ALERT_MAX_P95_LATENCY_MS", 500.0),
        help="Alert threshold for predict_p95_latency_ms.",
    )
    parser.add_argument(
        "--max-error-rate",
        type=float,
        default=_env_float("ALERT_MAX_ERROR_RATE", 0.05),
        help="Alert threshold for error_responses / total_requests.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.0,
        help="Poll interval in seconds; 0 runs once and exits (default: 0).",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=300.0,
        help="Minimum seconds between consecutive alerts in continuous mode (default: 300).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.interval <= 0:
        return poll_and_alert(
            args.base_url,
            timeout=args.timeout,
            max_avg_latency_ms=args.max_avg_latency_ms,
            max_p95_latency_ms=args.max_p95_latency_ms,
            max_error_rate=args.max_error_rate,
        )

    last_alert_at: float | None = None
    try:
        while True:
            now = time.monotonic()
            in_cooldown = (
                last_alert_at is not None and (now - last_alert_at) < args.cooldown
            )
            rc = poll_and_alert(
                args.base_url,
                timeout=args.timeout,
                max_avg_latency_ms=args.max_avg_latency_ms,
                max_p95_latency_ms=args.max_p95_latency_ms,
                max_error_rate=args.max_error_rate,
                suppress_alert=in_cooldown,
            )
            if rc != 0 and not in_cooldown:
                last_alert_at = now
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
