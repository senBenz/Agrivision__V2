import smtplib
import ssl
import uuid

import httpx
import pytest
from images import photo
from test_report import HIGH

from backend.db import Analysis
from backend.services.notification import build_message, send_alert
from backend.services.report import Report

REPORT = Report("Late blight was found. It spreads fast.", ["Mark the plant.", "Ask an expert."], "template")


def farmer(**fields) -> Analysis:
    return Analysis(id=uuid.uuid4(), token="secret-token", email="farmer@example.com", **fields)


def pictures(n: int):
    return [("Tomato", "Late blight", 0.99 - i / 100, photo(color=(i * 30, 0, 0))) for i in range(n)]


def parts(message, kind):
    return [p for p in message.walk() if p.get_content_type() == kind]


def test_email_contains_report_and_inline_photos(settings):
    message = build_message(settings, farmer(name="Sam"), HIGH, REPORT, pictures(2))
    assert message["To"] == "farmer@example.com"
    assert message["Subject"] == "High risk: Tomato late blight found"
    images = parts(message, "image/jpeg")
    assert [i.get_content() for i in images] == [p[3] for p in pictures(2)]
    html, text = parts(message, "text/html")[0].get_content(), parts(message, "text/plain")[0].get_content()
    for image in images:
        assert f'src="cid:{image["Content-ID"][1:-1]}"' in html
    for content in (html, text):
        for expected in ("Sam", "10 photos", "9 healthy", "1 diseased", "It spreads fast.", "Mark the plant.",
                         "Tomato late blight", "99%", "98%", "http://localhost:3000/analysis/secret-token",
                         "not an expert diagnosis"):
            assert expected in content, expected


def test_at_most_5_photos(settings):
    message = build_message(settings, farmer(), HIGH, REPORT, pictures(7))
    assert len(parts(message, "image/jpeg")) == 5
    assert "95%" in parts(message, "text/html")[0].get_content()
    assert "94%" not in parts(message, "text/html")[0].get_content()


def test_names_are_html_escaped(settings):
    html = parts(build_message(settings, farmer(name="<script>x"), HIGH, REPORT, []), "text/html")[0].get_content()
    assert "<script>" not in html and "&lt;script&gt;" in html


def test_send_alert_through_a_real_mail_server(settings):
    analysis = farmer()
    analysis.email = f"{uuid.uuid4().hex}@example.com"
    local = settings.model_copy(update={"SMTP_HOST": "localhost", "SMTP_PORT": 1025})
    send_alert(local, analysis, HIGH, REPORT, pictures(1))
    found = httpx.get("http://localhost:8025/api/v1/search", params={"query": f"to:{analysis.email}"}).json()
    assert [m["Subject"] for m in found["messages"]] == ["High risk: Tomato late blight found"]
    httpx.request("DELETE", "http://localhost:8025/api/v1/messages", json={"IDs": [found["messages"][0]["ID"]]})


def test_send_alert_raises_when_the_server_is_down(settings):
    down = settings.model_copy(update={"SMTP_HOST": "localhost", "SMTP_PORT": 1})
    with pytest.raises((OSError, smtplib.SMTPException)):
        send_alert(down, farmer(), HIGH, REPORT, [])


def test_password_is_only_sent_over_a_verified_connection(settings, monkeypatch):
    steps = []

    class Server:
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def starttls(self, context=None): steps.append(("tls", context and context.verify_mode, context and context.check_hostname))
        def login(self, *args): steps.append(("login",))
        def send_message(self, message): steps.append(("send",))

    monkeypatch.setattr(smtplib, "SMTP", Server)
    send_alert(settings.model_copy(update={"SMTP_USER": "u", "SMTP_PASSWORD": "p"}), farmer(), HIGH, REPORT, [])
    assert steps == [("tls", ssl.CERT_REQUIRED, True), ("login",), ("send",)]
