"""Database operations on analyses, their photos and the job queue."""

import hashlib
import secrets
import uuid
from datetime import datetime, timedelta

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from backend.db import Analysis, Job, Photo

MAX_PHOTOS = 100
MAX_FILES = 2 * MAX_PHOTOS  # refused files are listed too: keep that list bounded
LEASE = timedelta(minutes=10)  # after this long without news, the worker is considered dead

EMAIL_PATIENCE = timedelta(hours=24)  # how long a failed alert email is tried again


class NotAllowed(Exception):
    """The analysis is not in a state that allows this; the message is for the farmer."""


class AnalysisRepo:
    def __init__(self, session: Session):
        self.session = session

    def create(self, email: str, name: str | None = None, phone: str | None = None) -> Analysis:
        analysis = Analysis(token=secrets.token_urlsafe(32), email=email, name=name, phone=phone)
        self.session.add(analysis)
        self.session.commit()
        return analysis

    def by_token(self, token: str) -> Analysis | None:
        return self.session.scalar(select(Analysis).where(Analysis.token == token))

    def _lock(self, analysis: Analysis) -> None:
        """Parallel requests on one analysis take turns until the transaction ends."""
        self.session.refresh(analysis, with_for_update=True)

    def _count(self, analysis: Analysis, *where) -> int:
        return self.session.scalar(select(func.count()).select_from(Photo)
                                   .where(Photo.analysis_id == analysis.id, *where))

    def add_photo(self, analysis: Analysis, filename: str, data: bytes, refused: str | None,
                  photo_id: uuid.UUID | None = None) -> Photo:
        """Adds the row without committing: the caller stores the file first, then commits.

        The app chooses photo_id: when an answer is lost and the photo sent again, the first row is returned.
        """
        self._lock(analysis)
        known = self.session.get(Photo, photo_id) if photo_id else None
        if known is not None:
            if known.analysis_id != analysis.id:
                raise NotAllowed("This photo belongs to another analysis.")
            return known
        if analysis.state != "uploading":
            raise NotAllowed("This analysis has already started.")
        usable, files = self._count(analysis, Photo.refused_reason.is_(None)), self._count(analysis)
        if usable >= MAX_PHOTOS or files >= MAX_FILES:
            raise NotAllowed("An analysis takes at most 100 photos.")
        digest = hashlib.sha256(data).hexdigest()
        if not refused and self._count(analysis, Photo.sha256 == digest, Photo.refused_reason.is_(None)):
            refused = "Already added."
        photo = Photo(id=photo_id or uuid.uuid4(), analysis_id=analysis.id, position=files + 1, filename=filename, sha256=digest,
                      refused_reason=refused)
        if not refused:
            photo.tmp_key = f"tmp/{analysis.id}/{photo.id}"
        self.session.add(photo)
        self.session.flush()
        return photo

    def queue(self, analysis: Analysis) -> None:
        self._lock(analysis)
        if analysis.state == "uploading":  # a second start changes nothing
            if not self._count(analysis, Photo.refused_reason.is_(None)):
                raise NotAllowed("Add at least one usable photo.")
            analysis.state = "queued"
            self.session.add(Job(analysis_id=analysis.id))
        self.session.commit()

    def claim_job(self, now: datetime) -> Job | None:
        """Take the oldest free job. A job another worker is taking right now is skipped, not waited for."""
        job = self.session.scalar(
            select(Job).where(~Job.done, or_(Job.locked_until.is_(None), Job.locked_until <= now))
            .order_by(Job.id).limit(1).with_for_update(skip_locked=True))
        if job is not None:
            job.attempts += 1
            job.locked_until = now + LEASE
        self.session.commit()
        return job
