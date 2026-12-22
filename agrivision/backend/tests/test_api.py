import threading
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from images import photo
from sqlalchemy import func, select

from backend.db import Analysis, Job, Photo
from backend.factory.app_factory import ApiGateway


@pytest.fixture
def client(settings, session_factory, store):
    with TestClient(ApiGateway.create_app(settings)) as client:
        yield client


@pytest.fixture
def token(client) -> str:
    answer = client.post("/analyses", json={"email": "farmer@example.com", "name": "Sam"})
    assert answer.status_code == 201
    return answer.json()["token"]


def send(client, token, data, name="leaf.jpg"):
    return client.post(f"/analyses/{token}/images", files={"image": (name, data)})


def leaf(n: int) -> bytes:
    return photo(color=(n * 40, 140, 50))


def test_upload_stores_photo_in_tmp(client, token, store, session):
    answer = send(client, token, leaf(1))
    assert answer.status_code == 201
    assert answer.json()["refused_reason"] is None
    row = session.get(Photo, uuid.UUID(answer.json()["id"]))
    assert row.tmp_key.startswith(f"tmp/{row.analysis_id}/")
    assert store.get(row.tmp_key) == leaf(1)


def test_refused_photo_is_listed_not_stored(client, token, store):
    answer = send(client, token, b"hello", "notes.txt")
    assert (answer.status_code, answer.json()["refused_reason"]) == (201, "Not a readable photo.")
    assert store.list("") == []
    assert client.get(f"/analyses/{token}").json()["photos"][0]["refused_reason"] == "Not a readable photo."


def test_duplicate_is_refused(client, token, store):
    send(client, token, leaf(1))
    assert send(client, token, leaf(1), "copy.jpg").json()["refused_reason"] == "Already added."
    assert len(store.list("tmp/")) == 1


def test_same_photo_in_another_analysis_is_fine(client, token):
    send(client, token, leaf(1))
    other = client.post("/analyses", json={"email": "b@example.com"}).json()["token"]
    assert send(client, other, leaf(1)).json()["refused_reason"] is None


def test_101st_photo_is_409(client, token, session):
    analysis = session.scalar(select(Analysis).where(Analysis.token == token))
    session.add_all([Photo(analysis_id=analysis.id, position=i, filename="x", sha256=str(i)) for i in range(99)])
    session.commit()
    assert send(client, token, leaf(1)).status_code == 201
    answer = send(client, token, leaf(2))
    assert (answer.status_code, answer.json()["detail"]) == (409, "An analysis takes at most 100 photos.")


def test_photo_after_start_is_409(client, token):
    send(client, token, leaf(1))
    client.post(f"/analyses/{token}/start")
    answer = send(client, token, leaf(2))
    assert (answer.status_code, answer.json()["detail"]) == (409, "This analysis has already started.")


def test_start_twice_creates_one_job(client, token, session):
    send(client, token, leaf(1))
    answers = []
    threads = [threading.Thread(target=lambda: answers.append(client.post(f"/analyses/{token}/start"))) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert [a.status_code for a in answers] == [202] * 4
    assert session.scalar(select(func.count()).select_from(Job)) == 1
    assert client.get(f"/analyses/{token}").json()["state"] == "queued"


def test_start_without_usable_photo_is_409(client, token, session):
    send(client, token, b"hello")
    answer = client.post(f"/analyses/{token}/start")
    assert (answer.status_code, answer.json()["detail"]) == (409, "Add at least one usable photo.")
    assert session.scalar(select(func.count()).select_from(Job)) == 0


@pytest.mark.parametrize("method,path", [("get", ""), ("post", "/start"), ("get", f"/images/{uuid.uuid4()}")])
def test_unknown_token_is_404(client, method, path):
    assert getattr(client, method)(f"/analyses/nope{path}").status_code == 404


@pytest.mark.parametrize("email", ["", "farmer", "a@b@c.com"])
def test_bad_email_is_422(client, email):
    assert client.post("/analyses", json={"email": email}).status_code == 422


def test_contact_details_are_never_in_the_answer(client, token):
    text = client.get(f"/analyses/{token}").text
    assert "farmer@example.com" not in text and "Sam" not in text


def test_progress_counts_only_usable_photos(client, token, session):
    ids = [send(client, token, leaf(n)).json()["id"] for n in (1, 2)]
    send(client, token, b"hello")
    session.get(Photo, uuid.UUID(ids[0])).status = "healthy"
    session.commit()
    view = client.get(f"/analyses/{token}").json()
    assert (view["done"], view["total"], len(view["photos"])) == (1, 2, 3)


def test_kept_photo_is_served_until_it_expires(client, token, session, store):
    row = session.get(Photo, uuid.UUID(send(client, token, leaf(1)).json()["id"]))
    url = f"/analyses/{token}/images/{row.id}"
    assert client.get(url).status_code == 404  # not kept

    row.kept_key, row.kept_until = f"high-risk/{row.analysis_id}/{row.id}.jpg", datetime.now(UTC) + timedelta(days=30)
    store.put(row.kept_key, b"small copy", "image/jpeg")
    session.commit()
    answer = client.get(url)
    assert (answer.status_code, answer.content, answer.headers["content-type"]) == (200, b"small copy", "image/jpeg")
    assert client.get(f"/analyses/{token}").json()["photos"][0]["image"] == "available"

    row.kept_until = datetime.now(UTC) - timedelta(seconds=1)
    session.commit()
    assert client.get(url).status_code == 410
    assert client.get(f"/analyses/{token}").json()["photos"][0]["image"] == "expired"


def test_photo_of_another_analysis_is_404(client, token, session, store):
    row = session.get(Photo, uuid.UUID(send(client, token, leaf(1)).json()["id"]))
    row.kept_key, row.kept_until = "high-risk/x.jpg", datetime.now(UTC) + timedelta(days=1)
    store.put(row.kept_key, b"x", "image/jpeg")
    session.commit()
    other = client.post("/analyses", json={"email": "b@example.com"}).json()["token"]
    assert client.get(f"/analyses/{other}/images/{row.id}").status_code == 404


def test_huge_request_is_413(client, token, session):
    assert send(client, token, b"\0" * (13 * 1024 * 1024)).status_code == 413
    assert send(client, token, b"\0" * (11 * 1024 * 1024)).json()["refused_reason"] == "Over 10 MB."


def test_photo_view_names_crop_and_disease(client, token, session):
    for n, label, confidence, status in ((1, "30_Tomato_Late_blight", .97, "diseased"),
                                         (2, "30_Tomato_Late_blight", .6, "uncertain"),
                                         (3, "37_Tomato_healthy", .95, "healthy")):
        row = session.get(Photo, uuid.UUID(send(client, token, leaf(n)).json()["id"]))
        row.label, row.confidence, row.status = label, confidence, status
    session.commit()
    view = client.get(f"/analyses/{token}").json()["photos"]
    assert [(p["crop"], p["disease"], p["check_again"]) for p in view] == [
        ("Tomato", "Late blight", False), ("Tomato", "Late blight", True), ("Tomato", None, False)]


def test_repeated_upload_returns_the_first_answer(client, token, store):
    # the answer got lost on the way and the app sends the photo again
    form = {"files": {"image": ("leaf.jpg", leaf(1))}, "data": {"photo_id": str(uuid.uuid4())}}
    first, again = (client.post(f"/analyses/{token}/images", **form) for _ in range(2))
    assert first.status_code == again.status_code == 201
    assert first.json() == again.json() and first.json()["id"] == form["data"]["photo_id"]
    assert first.json()["refused_reason"] is None
    assert len(client.get(f"/analyses/{token}").json()["photos"]) == len(store.list("tmp/")) == 1


def test_photo_id_of_another_analysis_is_409(client, token):
    form = {"files": {"image": ("leaf.jpg", leaf(1))}, "data": {"photo_id": str(uuid.uuid4())}}
    client.post(f"/analyses/{token}/images", **form)
    other = client.post("/analyses", json={"email": "b@example.com"}).json()["token"]
    assert client.post(f"/analyses/{other}/images", **form).status_code == 409


@pytest.mark.parametrize("risk,notified,hours,expected", [
    ("high", True, 1, "sent"), ("high", False, 1, "pending"), ("high", False, 25, "failed"), ("low", False, 1, None)])
def test_view_tells_what_happened_to_the_email(client, token, session, risk, notified, hours, expected):
    analysis = session.scalar(select(Analysis).where(Analysis.token == token))
    analysis.state, analysis.risk = "done", risk
    analysis.finished_at = datetime.now(UTC) - timedelta(hours=hours)
    analysis.notified_at = analysis.finished_at if notified else None
    session.commit()
    assert client.get(f"/analyses/{token}").json()["email"] == expected
