import threading

import httpx
import pytest
import resend

from scripts.poll_live_api import check_api_once, parse_args, poll_and_alert
from src import alerts
from src.alerts import PeriodicHeartbeat, job_alert_lifecycle, send_email_alert


@pytest.fixture(autouse=True)
def _clean_alert_env(monkeypatch):
    for key in (
        "ALERT_EMAIL_ENABLED",
        "RESEND_API_KEY",
        "ALERT_FROM_EMAIL",
        "ALERT_TO_EMAIL",
        "ALERT_HEARTBEAT_INTERVAL_SEC",
    ):
        monkeypatch.delenv(key, raising=False)


def test_send_email_alert_disabled_by_default(monkeypatch):
    called = []
    monkeypatch.setattr(resend.Emails, "send", lambda params: called.append(params))

    assert send_email_alert("Test Subject", "Test Body") is False
    monkeypatch.setenv("ALERT_EMAIL_ENABLED", "false")
    assert send_email_alert("Test Subject", "Test Body") is False
    assert called == []


def test_send_email_alert_missing_env_returns_false(monkeypatch):
    called = []
    monkeypatch.setattr(resend.Emails, "send", lambda params: called.append(params))
    monkeypatch.setenv("ALERT_EMAIL_ENABLED", "true")
    monkeypatch.setenv("RESEND_API_KEY", "re_test_placeholder")

    # Missing ALERT_FROM_EMAIL and ALERT_TO_EMAIL
    assert send_email_alert("Subject", "Body") is False
    assert called == []


def test_send_email_alert_calls_resend_sdk(monkeypatch):
    sent = []

    def fake_send(params):
        sent.append(params)
        return {"id": "email_123"}

    monkeypatch.setattr(resend.Emails, "send", fake_send)
    monkeypatch.setenv("ALERT_EMAIL_ENABLED", "true")
    monkeypatch.setenv("RESEND_API_KEY", "re_test_placeholder")
    monkeypatch.setenv("ALERT_FROM_EMAIL", "MLOps Alerts <alerts@example.com>")
    monkeypatch.setenv("ALERT_TO_EMAIL", "one@example.com, two@example.com")

    ok = send_email_alert("Job Done", "All metrics logged", html="<p>Done</p>")

    assert ok is True
    assert resend.api_key == "re_test_placeholder"
    assert len(sent) == 1
    assert sent[0] == {
        "from": "MLOps Alerts <alerts@example.com>",
        "to": ["one@example.com", "two@example.com"],
        "subject": "Job Done",
        "text": "All metrics logged",
        "html": "<p>Done</p>",
    }


def test_send_email_alert_handles_sdk_exception(monkeypatch):
    def failing_send(_params):
        raise RuntimeError("network down")

    monkeypatch.setattr(resend.Emails, "send", failing_send)
    monkeypatch.setenv("ALERT_EMAIL_ENABLED", "1")
    monkeypatch.setenv("RESEND_API_KEY", "re_test_placeholder")
    monkeypatch.setenv("ALERT_FROM_EMAIL", "alerts@example.com")
    monkeypatch.setenv("ALERT_TO_EMAIL", "ops@example.com")

    assert send_email_alert("Alert", "Body") is False
    with pytest.raises(RuntimeError, match="network down"):
        send_email_alert("Alert", "Body", raise_on_error=True)


def test_send_email_alert_when_resend_missing(monkeypatch):
    monkeypatch.setattr(alerts, "resend", None)
    monkeypatch.setenv("ALERT_EMAIL_ENABLED", "true")
    monkeypatch.setenv("RESEND_API_KEY", "re_test_placeholder")
    monkeypatch.setenv("ALERT_FROM_EMAIL", "alerts@example.com")
    monkeypatch.setenv("ALERT_TO_EMAIL", "ops@example.com")

    assert send_email_alert("Alert", "Body") is False


def test_periodic_heartbeat_sends_and_stops():
    fired = threading.Event()
    messages = []

    def fake_send(subject, body):
        messages.append((subject, body))
        fired.set()
        return True

    hb = PeriodicHeartbeat("long_train", interval_sec=0.02, send_fn=fake_send)
    hb.set_status("seed 1/5")
    hb.start()
    try:
        assert fired.wait(timeout=2.0), "heartbeat thread did not fire in time"
    finally:
        hb.stop()

    assert hb.beat_count >= 1
    assert hb._thread is not None and not hb._thread.is_alive()
    assert "[MLOps][HEARTBEAT] long_train" in messages[0][0]
    assert "seed 1/5" in messages[0][1]


def test_job_alert_lifecycle_completed():
    fired = threading.Event()
    messages = []

    def fake_send(subject, body):
        messages.append((subject, body))
        if "[HEARTBEAT]" in subject:
            fired.set()
        return True

    with job_alert_lifecycle(
        "train_job",
        start_details="rows=2999",
        interval_sec=0.02,
        send_fn=fake_send,
    ) as hb:
        hb.set_status("running CV")
        assert fired.wait(timeout=2.0), "lifecycle heartbeat did not fire"
        hb.set_summary("Champion: svm_rbf_C10")

    subjects = [s for s, _ in messages]
    assert subjects[0] == "[MLOps][STARTED] train_job"
    assert any("[MLOps][HEARTBEAT] train_job" in s for s in subjects)
    assert subjects[-1].startswith("[MLOps][COMPLETED] train_job")
    assert "Champion: svm_rbf_C10" in messages[-1][1]
    assert hb._thread is not None and not hb._thread.is_alive()


def test_job_alert_lifecycle_failed():
    messages = []

    def fake_send(subject, body):
        messages.append((subject, body))
        return True

    with (
        pytest.raises(ValueError, match="boom"),
        job_alert_lifecycle("broken_job", interval_sec=60.0, send_fn=fake_send) as hb,
    ):
        hb.set_status("step 2/5")
        raise ValueError("boom")

    assert len(messages) == 2
    assert messages[0][0] == "[MLOps][STARTED] broken_job"
    assert messages[1][0].startswith("[MLOps][FAILED] broken_job")
    assert "ValueError: boom" in messages[1][1]
    assert "step 2/5" in messages[1][1]


def test_poll_live_api_healthy_and_breaches():
    def ok_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/stats":
            return httpx.Response(
                200,
                json={
                    "total_requests": 100,
                    "predict_requests": 80,
                    "avg_latency_ms": 12.5,
                    "predict_avg_latency_ms": 14.0,
                    "predict_p95_latency_ms": 25.0,
                    "error_responses": 1,
                    "predicted_admit_rate": 0.75,
                    "uptime_seconds": 60.0,
                },
            )
        return httpx.Response(404)

    alerts_sent = []
    with httpx.Client(transport=httpx.MockTransport(ok_handler)) as client:
        ok, issues, _ = check_api_once("http://127.0.0.1:8000", client=client)
        assert ok is True
        assert issues == []
        rc = poll_and_alert(
            "http://127.0.0.1:8000",
            client=client,
            send_fn=lambda s, b: alerts_sent.append((s, b)) or True,
        )
        assert rc == 0
        assert alerts_sent == []

    def bad_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(503, json={"status": "down"})
        if request.url.path == "/stats":
            return httpx.Response(
                200,
                json={
                    "total_requests": 100,
                    "error_responses": 12,
                    "avg_latency_ms": 310.0,
                    "predict_p95_latency_ms": 620.0,
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(bad_handler)) as client:
        rc = poll_and_alert(
            "http://127.0.0.1:8000/",
            client=client,
            send_fn=lambda s, b: alerts_sent.append((s, b)) or True,
        )
        assert rc == 1
        assert len(alerts_sent) == 1
        subject, body = alerts_sent[0]
        assert "[MLOps][ALERT] Live API issue on http://127.0.0.1:8000" == subject
        assert "/health returned HTTP 503" in body
        assert "avg_latency_ms=310.00ms" in body
        assert "predict_p95_latency_ms=620.00ms" in body
        assert "error_rate=12.00%" in body

    args = parse_args(["--base-url", "http://example.com:8000", "--interval", "30"])
    assert args.base_url == "http://example.com:8000"
    assert args.interval == 30.0
