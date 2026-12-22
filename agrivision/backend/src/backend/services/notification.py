"""Alert email: the report itself, with the high-risk photos inside it."""

import smtplib
import ssl
from email.message import EmailMessage
from email.utils import make_msgid, parseaddr
from html import escape

from backend.db import Analysis
from backend.services.report import Report, names
from backend.Settings import Settings

MAX_PHOTOS = 5
NOTE = "This is an aid, not an expert diagnosis. The report link is private: anyone who has it can open the report."

Picture = tuple[str, str, float, bytes]  # crop, disease, confidence, JPEG


def build_message(settings: Settings, analysis: Analysis, summary: dict, report: Report,
                  photos: list[Picture]) -> EmailMessage:
    found = names(summary["alerts"])
    link = f"{settings.PUBLIC_URL}/analysis/{analysis.token}"
    hello = f"Hello {analysis.name}," if analysis.name else "Hello,"
    totals = f"{summary['total']} photos: {summary['healthy']} healthy, {summary['diseased']} diseased"
    if summary["uncertain"]:
        totals += f", {summary['uncertain']} unclear"
    if summary["refused"]:
        totals += f", {summary['refused']} refused"
    shown = [(names([{"crop": crop, "disease": disease}]), f"{int(confidence * 100 + 1e-9)}%", make_msgid(domain="agrivision"),
              data) for crop, disease, confidence, data in photos[:MAX_PHOTOS]]

    message = EmailMessage()
    message["Subject"] = f"High risk: {found} found"
    message["From"], message["To"] = settings.MAIL_FROM, analysis.email
    message.set_content("\n".join([
        hello, "", f"HIGH RISK: {found} found", totals, "", *(f"- {what}, {sure} sure" for what, sure, _, _ in shown), "",
        report.explanation, "", "What to do next:", *(f"- {step}" for step in report.next_steps), "",
        f"Full report: {link}", "", NOTE]))

    pictures = "".join(
        f'<tr><td style="padding:8px 12px 8px 0"><img src="cid:{cid[1:-1]}" width="180" alt="{escape(what)}" '
        f'style="display:block;border-radius:8px"></td><td style="padding:8px 0"><strong>{escape(what)}</strong><br>'
        f"{sure} sure</td></tr>" for what, sure, cid, _ in shown)
    steps = "".join(f'<li style="margin-bottom:6px">{escape(step)}</li>' for step in report.next_steps)
    message.add_alternative(f"""<!doctype html>
<html lang="en"><body style="margin:0;padding:24px;background:#f5f5f4;color:#1c1917;font:16px/1.5 Arial,sans-serif">
<div style="max-width:560px;margin:auto;padding:24px;background:#fff;border-radius:12px">
<p>{escape(hello)}</p>
<h1 style="margin:0;padding:12px 16px;background:#b91c1c;color:#fff;border-radius:8px;font-size:20px">
High risk: {escape(found)} found</h1>
<p>{escape(totals)}</p>
<table role="presentation" style="border-collapse:collapse">{pictures}</table>
<h2 style="font-size:18px">What this means</h2>
<p>{escape(report.explanation)}</p>
<h2 style="font-size:18px">What to do next</h2>
<ul style="padding-left:20px">{steps}</ul>
<p><a href="{escape(link)}" style="display:inline-block;padding:10px 20px;background:#000;color:#fff;border-radius:8px;
text-decoration:none">Open the full report</a></p>
<p style="color:#57534e;font-size:13px">{escape(NOTE)}</p>
</div></body></html>""", subtype="html")
    html = message.get_payload()[1]
    for _, _, cid, data in shown:
        html.add_related(data, "image", "jpeg", cid=cid)
    return message


def send_alert(settings: Settings, analysis: Analysis, summary: dict, report: Report, photos: list[Picture]) -> None:
    """Raises OSError or SMTPException when the mail server does not take the message."""
    message = build_message(settings, analysis, summary, report, photos)
    # naming ourselves avoids a DNS lookup that can take 10 seconds
    domain = parseaddr(settings.MAIL_FROM)[1].rpartition("@")[2]
    with smtplib.SMTP(settings.SMTP_HOST, settings.SMTP_PORT, local_hostname=domain, timeout=20) as server:
        if settings.SMTP_USER:
            server.starttls(context=ssl.create_default_context())
            server.login(settings.SMTP_USER, settings.SMTP_PASSWORD)
        server.send_message(message)
