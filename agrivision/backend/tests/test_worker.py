import uuid
from datetime import UTC, datetime, timedelta

import pytest
from images import photo
from sqlalchemy import select

from backend.db import Analysis, Job, Photo
from backend.repository.analyses import AnalysisRepo
from backend.services.classifier import ModelUnavailable, Prediction
from backend.services.decision import load_rules
from backend.worker import Worker

HEALTHY, LATE_BLIGHT = "37_Tomato_healthy", "30_Tomato_Late_blight"
SICK, FINE = photo(color=(250, 0, 0)), [photo(color=(0, 100, n * 25)) for n in range(1, 10)]
FAILED = "The analysis could not be completed. Please try again."


class Clock:
    def __init__(self):
        self.now = datetime.now(UTC)

    def __call__(self):
        return self.now


class FakeModel:
    """The red photo has late blight. `fail` makes the next calls fail."""

    def __init__(self):
        self.fail, self.calls = 0, []

    def predict(self, images):
        if self.fail:
            self.fail -= 1
            raise ModelUnavailable("down")
        self.calls.append(images)
        return 2, [Prediction(LATE_BLIGHT, .97, []) if i == SICK else Prediction(HEALTHY, .95, []) for i in images]


class FakeMailer:
    def __init__(self):
        self.fail, self.tries, self.sent = 0, 0, []

    def __call__(self, analysis, summary, report, photos):
        self.tries += 1
        if self.fail:
            self.fail -= 1
            raise OSError("mail server down")
        self.sent.append((analysis.email, photos))


class Setup:
    def __init__(self, sessions, store):
        self.sessions, self.store = sessions, store
        self.model, self.mailer, self.clock = FakeModel(), FakeMailer(), Clock()
        self.worker = self.new_worker()

    def new_worker(self):
        return Worker(self.sessions, self.store, self.model, None, self.mailer, load_rules(), clock=self.clock,
                      email_pause=0)

    def queue(self, *photos) -> uuid.UUID:
        with self.sessions() as session:
            repo = AnalysisRepo(session)
            analysis = repo.create("farmer@example.com")
            for data in photos:
                row = repo.add_photo(analysis, "leaf.jpg", data, None)
                self.store.put(row.tmp_key, data, "image/jpeg")
                session.commit()
            repo.queue(analysis)
            return analysis.id

    def analysis(self, id) -> Analysis:
        with self.sessions() as session:
            analysis = session.get(Analysis, id)
            analysis.photos  # load before the session closes
            return analysis

    def run_all(self):
        """Until the queue is empty, moving the clock past the pause between attempts."""
        for _ in range(10):
            self.worker.run_once()
            self.clock.now += timedelta(minutes=1)


@pytest.fixture
def setup(session_factory, store):
    return Setup(session_factory, store)


def test_nothing_to_do(setup):
    assert setup.worker.run_once() is False


def test_high_risk_run(setup):
    id = setup.queue(*FINE, SICK)
    assert setup.worker.run_once() is True

    done = setup.analysis(id)
    assert (done.state, done.risk, done.model_version, done.error) == ("done", "high", 2, None)
    assert done.report["written_by"] == "template" and done.summary["total"] == 10
    assert done.finished_at and done.notified_at
    [(email, photos)] = setup.mailer.sent
    assert email == "farmer@example.com"
    assert [(crop, disease, confidence) for crop, disease, confidence, _ in photos] == [("Tomato", "Late blight", .97)]
    kept = [p for p in done.photos if p.kept_key]
    assert [p.label for p in kept] == [LATE_BLIGHT]
    assert kept[0].kept_until == setup.clock.now + timedelta(days=30)
    assert setup.store.list("") == [kept[0].kept_key]  # tmp/ is empty
    assert kept[0].kept_key.startswith(f"high-risk/{id}/")
    assert setup.worker.run_once() is False


def test_low_risk_run_sends_no_email_and_keeps_no_photo(setup):
    id = setup.queue(*FINE)
    setup.worker.run_once()
    assert (setup.analysis(id).state, setup.analysis(id).risk) == ("done", "low")
    assert setup.mailer.tries == 0 and setup.store.list("") == []


def test_model_down_once_is_retried(setup):
    id = setup.queue(*FINE)
    setup.model.fail = 1
    setup.run_all()
    assert setup.analysis(id).state == "done"


def test_model_down_three_times_fails_and_deletes_photos(setup):
    id = setup.queue(*FINE)
    setup.model.fail = 99
    setup.run_all()
    failed = setup.analysis(id)
    assert (failed.state, failed.error) == ("failed", FAILED)
    assert setup.model.fail == 96  # three attempts, no more
    assert setup.store.list("") == []


def test_retry_does_not_predict_twice(setup, monkeypatch):
    id = setup.queue(*FINE)
    real, calls = setup.store.delete_prefix, []

    def break_once(prefix):
        calls.append(prefix)
        if len(calls) == 1:
            raise OSError("storage hiccup")
        real(prefix)

    monkeypatch.setattr(setup.store, "delete_prefix", break_once)
    setup.run_all()
    assert setup.analysis(id).state == "done"
    assert len(setup.model.calls) == 1


def test_mail_server_down_still_finishes_and_cleans_up(setup):
    id = setup.queue(SICK)
    setup.mailer.fail = 99
    setup.worker.run_once()
    assert (setup.analysis(id).state, setup.analysis(id).notified_at, setup.mailer.tries) == ("done", None, 3)
    assert setup.store.list("tmp/") == []


def test_retry_after_email_does_not_send_twice(setup, monkeypatch):
    id = setup.queue(SICK)
    real, calls = setup.store.delete_prefix, []

    def break_once(prefix):
        calls.append(prefix)
        if len(calls) == 1:
            raise OSError("storage hiccup")
        real(prefix)

    monkeypatch.setattr(setup.store, "delete_prefix", break_once)
    setup.run_all()
    assert setup.analysis(id).state == "done"
    assert len(setup.mailer.sent) == 1


def claim(setup):
    with setup.sessions() as session:
        return AnalysisRepo(session).claim_job(setup.clock.now)


def test_killed_worker_job_is_taken_after_the_lease(setup):
    id = setup.queue(SICK)
    assert claim(setup) is not None  # this worker dies here
    setup.clock.now += timedelta(minutes=9, seconds=59)
    assert setup.worker.run_once() is False
    setup.clock.now += timedelta(seconds=2)
    assert setup.worker.run_once() is True
    assert setup.analysis(id).state == "done" and len(setup.mailer.sent) == 1


def test_job_that_always_kills_the_worker_is_given_up(setup):
    id = setup.queue(SICK)
    for _ in range(3):
        assert claim(setup) is not None
        setup.clock.now += timedelta(minutes=11)
    setup.worker.run_once()
    assert (setup.analysis(id).state, setup.model.calls) == ("failed", [])


def test_two_workers_never_take_the_same_job(setup):
    first, second = setup.queue(FINE[0]), setup.queue(FINE[1])
    with setup.sessions() as a, setup.sessions() as b:
        query = select(Job).where(~Job.done).order_by(Job.id).limit(1).with_for_update(skip_locked=True)
        assert a.scalar(query).analysis_id == first  # worker A is in the middle of taking the first job
        assert AnalysisRepo(b).claim_job(setup.clock.now).analysis_id == second


def test_photo_missing_from_storage_is_listed_as_refused(setup):
    id = setup.queue(FINE[0], FINE[1])
    setup.store.client.delete_object(Bucket=setup.store.bucket, Key=setup.analysis(id).photos[0].tmp_key)
    setup.worker.run_once()
    done = setup.analysis(id)
    assert [p.refused_reason for p in done.photos] == ["Photo no longer available.", None]
    assert (done.state, done.summary["refused"], done.summary["healthy"]) == ("done", 1, 1)


def test_all_photos_missing_never_gives_a_healthy_report(setup):
    id = setup.queue(FINE[0])
    setup.store.delete_prefix("tmp/")
    setup.worker.run_once()
    gone = setup.analysis(id)
    assert (gone.state, gone.risk) == ("failed", None)
    assert gone.error == "The photos are no longer available. Please send them again."


def test_severe_photos_come_first_in_the_email(setup, monkeypatch):
    mold = [photo(color=(0, n * 25, 250)) for n in range(1, 6)]

    def predict(images):
        return 2, [Prediction(LATE_BLIGHT, .85, []) if i == SICK else Prediction("31_Tomato_Leaf_Mold", .99, [])
                   for i in images]

    monkeypatch.setattr(setup.model, "predict", predict)
    setup.queue(*mold, SICK)
    setup.worker.run_once()
    assert [p[1] for p in setup.mailer.sent[0][1]] == ["Late blight"] + ["Leaf mold"] * 4


def test_email_is_tried_again_later(setup):
    id = setup.queue(SICK)
    setup.mailer.fail = 4
    setup.worker.run_once()
    assert setup.analysis(id).state == "done" and setup.mailer.sent == []
    assert setup.worker.run_once() is False  # not at once
    for _ in range(3):
        setup.clock.now += timedelta(minutes=11)
        setup.worker.run_once()
    assert len(setup.mailer.sent) == 1
    assert setup.analysis(id).notified_at


def test_email_is_given_up_after_a_day(setup):
    id = setup.queue(SICK)
    setup.mailer.fail = 9999
    setup.worker.run_once()
    setup.clock.now += timedelta(hours=25)
    setup.worker.run_once()
    setup.clock.now += timedelta(hours=1)
    assert setup.worker.run_once() is False
    assert setup.analysis(id).state == "done"


def test_cleanup_failure_never_destroys_a_finished_report(setup, monkeypatch):
    id = setup.queue(SICK)

    def broken(prefix):
        raise OSError("storage down")

    with monkeypatch.context() as patch:
        patch.setattr(setup.store, "delete_prefix", broken)
        for _ in range(5):
            setup.worker.run_once()
            setup.clock.now += timedelta(minutes=11)
        assert (setup.analysis(id).state, setup.analysis(id).error) == ("done", None)
        assert len(setup.mailer.sent) == 1 and len(setup.store.list("high-risk/")) == 1
    setup.worker.run_once()
    assert setup.store.list("tmp/") == []  # cleaned as soon as the storage is back


def test_crashes_after_the_report_never_destroy_it(setup):
    id = setup.queue(SICK)
    setup.mailer.fail = 9999
    setup.worker.run_once()
    for _ in range(5):  # every later attempt dies at once
        setup.clock.now += timedelta(minutes=11)
        claim(setup)
    setup.clock.now += timedelta(minutes=11)
    setup.worker.run_once()
    assert setup.analysis(id).state == "done" and len(setup.store.list("high-risk/")) == 1
