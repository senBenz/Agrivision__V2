"""Notifications: always logged; also POSTed to a webhook (Slack, Teams, ntfy...) when configured."""

import httpx
from loguru import logger as log


def make_notifier(webhook_url: str | None):
    def notify(run_id: str, level: str, message: str) -> None:
        text = f"[agentops] run {run_id} ({level}): {message}"
        (log.error if level == "error" else log.info)(text)
        if webhook_url:
            try:
                httpx.post(webhook_url, json={"text": text}, timeout=5)
            except httpx.HTTPError as error:  # a notification must never break the pipeline
                log.warning(f"webhook notification failed: {error}")
    return notify
