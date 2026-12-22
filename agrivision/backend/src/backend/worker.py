"""Background worker: takes queued analyses one by one, from photos to report, email and cleanup.

Every step saves its result, so a retry continues where the last attempt stopped:
nothing is predicted twice and the email is not sent twice.
"""

import signal
import smtplib
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from functools import partial

from loguru import logger as log
from sqlalchemy.orm import Session, sessionmaker

from backend.db import Analysis, Job, Photo, make_engine
from backend.repository.analyses import LEASE, AnalysisRepo
from backend.repository.s3_bucket import EXPIRY_DAYS, HIGH_RISK, TMP, PhotoMissing, PhotoStore
from backend.services.classifier import ModelClient, Prediction
from backend.services.decision import Decision, Rules, decide, judge, load_rules
from backend.services.notification import MAX_PHOTOS, send_alert
from backend.services.processing import batches, kept_copy, upright
from backend.services.report import LlmClient, Report, write_report
from backend.services.summary import build_summary
from backend.Settings import Settings

MAX_ATTEMPTS = 3
RETRY_PAUSE = timedelta(seconds=10)
FAILED = "The analysis could not be completed. Please try again."


class GiveUp(Exception):
    """Trying again cannot help; the message is for the farmer."""


class Worker:
    def __init__(self, session_factory: sessionmaker[Session], store: PhotoStore, model: ModelClient,
                 llm: LlmClient | None, mailer: Callable, rules: Rules,
                 clock: Callable[[], datetime] = lambda: datetime.now(UTC), email_pause: float = 2):
        self.session_factory, self.store, self.model, self.llm = session_factory, store, model, llm
        self.mailer, self.rules, self.clock, self.email_pause = mailer, rules, clock, email_pause

    def run_once(self) -> bool:
        """Work on one job. False when there is nothing to do."""
        with self.session_factory() as session:
            job = AnalysisRepo(session).claim_job(self.clock())
            if job is None:
                return False
            job_id, analysis_id = job.id, job.analysis_id
            log.info(f"analysis {analysis_id}: attempt {job.attempts}")
            try:
                if job.attempts > MAX_ATTEMPTS:  # it killed the worker every time
                    raise GiveUp(FAILED)
                self._process(session, job, session.get(Analysis, analysis_id))
            except GiveUp as error:
                self._fail(session, job_id, analysis_id, str(error))
            except Exception as error:
                log.exception(f"analysis {analysis_id}: attempt failed")
                session.rollback()
                job = session.get(Job, job_id)
                if job.attempts >= MAX_ATTEMPTS:
                    self._fail(session, job_id, analysis_id, FAILED)
                else:
                    job.locked_until = self.clock() + RETRY_PAUSE
                    session.commit()
        return True

    def _fail(self, session: Session, job_id: int, analysis_id: uuid.UUID, message: str) -> None:
        session.rollback()
        analysis = session.get(Analysis, analysis_id)
        analysis.state, analysis.error, analysis.finished_at = "failed", message, self.clock()
        session.get(Job, job_id).done = True
        session.commit()
        for prefix in (TMP, HIGH_RISK):
            try:
                self.store.delete_prefix(f"{prefix}{analysis_id}/")
            except Exception:  # the expiry rules of the bucket delete them later
                log.exception(f"analysis {analysis_id}: photos not deleted")

    def _process(self, session: Session, job: Job, analysis: Analysis) -> None:
        analysis.state = "processing"
        session.commit()
        self._predict(session, job, analysis)
        photos = [p for p in analysis.photos if not p.refused_reason]
        if not photos:
            raise GiveUp("The photos are no longer available. Please send them again.")
        decision = decide([(p.id, Prediction(p.label, p.confidence, p.top3)) for p in photos], self.rules)

        if analysis.report is None:
            self._keep_high_risk(session, analysis, decision)
            analysis.summary = build_summary(decision, refused=len(analysis.photos) - len(photos))
            analysis.risk = decision.risk
            analysis.report = asdict(write_report(analysis.summary, self.llm))
            session.commit()

        if decision.risk == "high" and analysis.notified_at is None:
            self._notify(session, analysis, decision)
        self.store.delete_prefix(f"{TMP}{analysis.id}/")
        for photo in photos:
            photo.tmp_key = None
        analysis.state, analysis.finished_at, job.done = "done", self.clock(), True
        session.commit()
        log.info(f"analysis {analysis.id}: done, risk {analysis.risk}")

    def _predict(self, session: Session, job: Job, analysis: Analysis) -> None:
        waiting = {p.id: p for p in analysis.photos if not p.refused_reason and p.status is None}

        def load() -> Iterator[tuple[uuid.UUID, bytes]]:
            for photo in waiting.values():
                try:
                    yield photo.id, upright(self.store.get(photo.tmp_key))
                except PhotoMissing:
                    photo.refused_reason = "Photo no longer available."

        for batch in batches(load()):
            version, predictions = self.model.predict([data for _, data in batch])
            for (photo_id, _), prediction in zip(batch, predictions):
                photo: Photo = waiting[photo_id]
                photo.label, photo.confidence, photo.top3 = prediction.label, prediction.confidence, prediction.top3
                photo.status = judge(photo_id, prediction, self.rules).status
            analysis.model_version = version
            job.locked_until = self.clock() + LEASE  # still alive
            session.commit()  # the farmer sees the progress
        session.commit()

    def _keep_high_risk(self, session: Session, analysis: Analysis, decision: Decision) -> None:
        for photo_id in decision.high_risk_ids:
            photo = session.get(Photo, photo_id)
            if photo.kept_key:
                continue
            key = f"{HIGH_RISK}{analysis.id}/{photo.id}.jpg"
            self.store.put(key, kept_copy(self.store.get(photo.tmp_key)), "image/jpeg")
            photo.kept_key, photo.kept_until = key, self.clock() + timedelta(days=EXPIRY_DAYS[HIGH_RISK])
        session.commit()

    def _notify(self, session: Session, analysis: Analysis, decision: Decision) -> None:
        """A dead mail server never blocks the report: it is in the app anyway."""
        alerted = set(decision.high_risk_ids)
        results = sorted((p for p in decision.photos if p.photo_id in alerted), key=lambda p: (not p.severe, -p.confidence))
        photos = [(p.crop, p.disease, p.confidence, self.store.get(session.get(Photo, p.photo_id).kept_key))
                  for p in results[:MAX_PHOTOS]]
        for attempt in range(1, 4):
            try:
                self.mailer(analysis, analysis.summary, Report(**analysis.report), photos)
            except (OSError, smtplib.SMTPException) as error:
                log.warning(f"analysis {analysis.id}: email attempt {attempt} failed: {error!r}")
                time.sleep(self.email_pause)
            else:
                analysis.notified_at = self.clock()
                session.commit()
                return


def main() -> None:
    settings = Settings.load_env()
    worker = Worker(sessionmaker(make_engine(settings.DATABASE_URL), expire_on_commit=False), PhotoStore(settings),
                    ModelClient(settings.MODEL_URL), LlmClient(settings.OLLAMA_URL, settings.LLM_MODEL),
                    partial(send_alert, settings), load_rules())
    stop = threading.Event()
    for name in (signal.SIGTERM, signal.SIGINT):
        signal.signal(name, lambda *_: stop.set())  # finish the current job, then leave
    log.info("worker ready")
    while not stop.is_set():
        try:
            busy = worker.run_once()
        except Exception:  # for example the database restarting
            log.exception("worker error")
            busy = False
        if not busy:
            stop.wait(1)


if __name__ == "__main__":
    main()
