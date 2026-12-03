"""Email alerting via Resend and periodic job heartbeat helpers."""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
import traceback
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Self

from dotenv import load_dotenv

load_dotenv()

try:
    import resend
except ImportError:  # pragma: no cover - optional fallback when SDK not installed
    resend = None

logger = logging.getLogger("mlops_alerts")

DEFAULT_HEARTBEAT_INTERVAL_SEC = 300.0
_TRUTHY = {"1", "true", "yes", "on"}


def is_alerting_enabled() -> bool:
    """Return True when email alerting is enabled via ALERT_EMAIL_ENABLED."""
    return os.environ.get("ALERT_EMAIL_ENABLED", "").strip().lower() in _TRUTHY


def _parse_recipients(raw: str) -> list[str]:
    return [addr.strip() for addr in raw.split(",") if addr.strip()]


def _resolve_interval(interval_sec: float | None) -> float:
    if interval_sec is not None:
        return float(interval_sec)
    raw = os.environ.get(
        "ALERT_HEARTBEAT_INTERVAL_SEC", str(DEFAULT_HEARTBEAT_INTERVAL_SEC)
    )
    try:
        return float(raw)
    except ValueError:
        logger.warning(
            "Invalid ALERT_HEARTBEAT_INTERVAL_SEC=%r; using %.1fs",
            raw,
            DEFAULT_HEARTBEAT_INTERVAL_SEC,
        )
        return DEFAULT_HEARTBEAT_INTERVAL_SEC


def send_email_alert(
    subject: str,
    body: str,
    html: str | None = None,
    *,
    raise_on_error: bool = False,
) -> bool:
    """Send an alert email via Resend when ALERT_EMAIL_ENABLED is truthy.

    Returns True when sent, False when disabled, misconfigured, or failed
    (unless raise_on_error=True).
    """
    if not is_alerting_enabled():
        return False

    api_key = os.environ.get("RESEND_API_KEY", "").strip()
    from_email = os.environ.get("ALERT_FROM_EMAIL", "").strip()
    recipients = _parse_recipients(os.environ.get("ALERT_TO_EMAIL", ""))

    if not api_key or not from_email or not recipients:
        logger.warning(
            "Email alerting enabled but RESEND_API_KEY, ALERT_FROM_EMAIL, or "
            "ALERT_TO_EMAIL is missing; skipping alert."
        )
        return False

    if resend is None:
        logger.warning("resend package is not installed; skipping alert.")
        return False

    params: dict[str, object] = {
        "from": from_email,
        "to": recipients,
        "subject": subject,
        "text": body,
    }
    if html is not None:
        params["html"] = html

    try:
        resend.api_key = api_key
        resend.Emails.send(params)
        return True
    except Exception as exc:
        logger.warning("Failed to send alert email (%s): %s", type(exc).__name__, exc)
        if raise_on_error:
            raise
        return False


class PeriodicHeartbeat:
    """Background daemon thread that emits periodic status emails for long jobs."""

    def __init__(
        self,
        job_name: str,
        interval_sec: float | None = None,
        status_fn: Callable[[], str] | None = None,
        send_fn: Callable[[str, str], bool] = send_email_alert,
    ) -> None:
        self.job_name = job_name
        self.interval_sec = _resolve_interval(interval_sec)
        self._status_fn = status_fn
        self._send_fn = send_fn
        self.beat_count = 0
        self._status = ""
        self._summary = ""
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_time: float | None = None

    def set_status(self, message: str) -> None:
        with self._lock:
            self._status = message

    def get_status(self) -> str:
        with self._lock:
            return self._status

    def set_summary(self, message: str) -> None:
        with self._lock:
            self._summary = message

    def get_summary(self) -> str:
        with self._lock:
            return self._summary

    def start(self) -> PeriodicHeartbeat:
        self._start_time = time.monotonic()
        self._stop_event.clear()
        if self.interval_sec > 0 and (
            self._thread is None or not self._thread.is_alive()
        ):
            self._thread = threading.Thread(
                target=self._loop,
                name=f"heartbeat-{self.job_name}",
                daemon=True,
            )
            self._thread.start()
        return self

    def _current_status_text(self) -> str:
        if self._status_fn is not None:
            try:
                return str(self._status_fn())
            except Exception as exc:  # noqa: BLE001 - status helper must not crash daemon
                return f"status_fn error: {type(exc).__name__}: {exc}"
        return self.get_status() or "running"

    def _loop(self) -> None:
        while not self._stop_event.wait(self.interval_sec):
            self.beat_count += 1
            elapsed = (
                time.monotonic() - self._start_time
                if self._start_time is not None
                else 0.0
            )
            status_text = self._current_status_text()
            now_utc = datetime.now(UTC).isoformat()
            host = socket.gethostname()
            subject = f"[MLOps][HEARTBEAT] {self.job_name} (#{self.beat_count}, {elapsed:.0f}s)"
            body = (
                f"Job: {self.job_name}\n"
                f"Beat: #{self.beat_count}\n"
                f"Elapsed: {elapsed:.1f}s\n"
                f"Host: {host}\n"
                f"Timestamp (UTC): {now_utc}\n"
                f"Status: {status_text}\n"
            )
            self._send_fn(subject, body)

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.stop()


@contextmanager
def job_alert_lifecycle(
    job_name: str,
    *,
    start_details: str = "",
    interval_sec: float | None = None,
    status_fn: Callable[[], str] | None = None,
    send_fn: Callable[[str, str], bool] = send_email_alert,
):
    """Wrap a long-running job with start, periodic heartbeat, completion, and failure alerts."""
    t0 = time.monotonic()
    started_at = datetime.now(UTC).isoformat()
    host = socket.gethostname()

    start_body = (
        f"Job: {job_name}\n"
        f"Host: {host}\n"
        f"Started (UTC): {started_at}\n"
        f"Details: {start_details or 'n/a'}\n"
    )
    send_fn(f"[MLOps][STARTED] {job_name}", start_body)

    hb = PeriodicHeartbeat(
        job_name,
        interval_sec=interval_sec,
        status_fn=status_fn,
        send_fn=send_fn,
    )
    hb.start()
    try:
        yield hb
    except Exception as exc:
        elapsed = time.monotonic() - t0
        last_status = hb.get_status() or "n/a"
        tb_text = traceback.format_exc()
        fail_body = (
            f"Job: {job_name}\n"
            f"Host: {host}\n"
            f"Elapsed: {elapsed:.1f}s\n"
            f"Failed (UTC): {datetime.now(UTC).isoformat()}\n"
            f"Last Status: {last_status}\n"
            f"Error: {type(exc).__name__}: {exc}\n\n"
            f"Traceback:\n{tb_text}"
        )
        send_fn(f"[MLOps][FAILED] {job_name} ({elapsed:.1f}s)", fail_body)
        raise
    else:
        elapsed = time.monotonic() - t0
        summary = hb.get_summary() or hb.get_status() or "Completed successfully."
        done_body = (
            f"Job: {job_name}\n"
            f"Host: {host}\n"
            f"Elapsed: {elapsed:.1f}s\n"
            f"Heartbeats sent: {hb.beat_count}\n"
            f"Completed (UTC): {datetime.now(UTC).isoformat()}\n"
            f"Summary: {summary}\n"
        )
        send_fn(f"[MLOps][COMPLETED] {job_name} ({elapsed:.1f}s)", done_body)
    finally:
        hb.stop()
