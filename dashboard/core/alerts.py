"""Slack and email alerts. Settings come from environment variables or Streamlit secrets; nothing is hard-coded."""
from __future__ import annotations

import json
import os
import smtplib
import urllib.request
from email.message import EmailMessage

KEYS = ["SLACK_WEBHOOK_URL", "SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD", "ALERT_EMAIL_FROM", "ALERT_EMAIL_TO"]


def config(secrets=None) -> dict:
    cfg = {}
    for k in KEYS:
        v = os.environ.get(k)
        if not v and secrets is not None:
            try:
                v = secrets.get(k)
            except Exception:
                v = None
        cfg[k] = v or ""
    return cfg


def channels(cfg: dict) -> dict:
    return {"slack": bool(cfg["SLACK_WEBHOOK_URL"]),
            "email": bool(cfg["SMTP_HOST"] and cfg["ALERT_EMAIL_TO"] and cfg["ALERT_EMAIL_FROM"])}


def build_message(batch_id, summary: dict, top: list[dict], rule_label: str, is_demo: bool = False) -> str:
    lines = [f"Fraud alert, batch #{batch_id}" + (" (DEMO DATA)" if is_demo else ""),
             f"{summary['rows']:,} transactions scored ({rule_label}): {summary['flagged']} flagged, "
             f"{summary['critical']} critical, {summary['high']} high."]
    for r in top[:5]:
        lines.append(f"- {r['txn_id']}  ${r['amount']:,.2f}  {r['utilization']:,.0f}% of threshold  [{r['tier']}]  {r['action']}")
    lines.append("Anomaly scores are not fraud probabilities. Review flagged items in the Review Queue.")
    return "\n".join(lines)


def send_slack(webhook: str, text: str, timeout: int = 10):
    try:
        req = urllib.request.Request(webhook, data=json.dumps({"text": text}).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return 200 <= r.status < 300, f"HTTP {r.status}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def send_email(cfg: dict, subject: str, body: str, attachment: tuple | None = None):
    """attachment = (filename, bytes, mime_type)"""
    try:
        m = EmailMessage()
        m["Subject"], m["From"], m["To"] = subject, cfg["ALERT_EMAIL_FROM"], cfg["ALERT_EMAIL_TO"]
        m.set_content(body)
        if attachment:
            name, data, mime = attachment
            main, sub = mime.split("/")
            m.add_attachment(data, maintype=main, subtype=sub, filename=name)
        port = int(cfg["SMTP_PORT"] or 587)
        with smtplib.SMTP(cfg["SMTP_HOST"], port, timeout=15) as s:
            s.starttls()
            if cfg["SMTP_USER"]:
                s.login(cfg["SMTP_USER"], cfg["SMTP_PASSWORD"])
            s.send_message(m)
        return True, "sent"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"
