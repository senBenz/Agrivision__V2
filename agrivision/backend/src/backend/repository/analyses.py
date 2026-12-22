"""Database operations on analyses, their photos and the job queue."""

import hashlib
import secrets
import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.db import Analysis, Job, Photo

MAX_PHOTOS = 100
MAX_FILES = 2 * MAX_PHOTOS  # refused files are listed too: keep that list bounded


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

    def add_photo(self, analysis: Analysis, filename: str, data: bytes, refused: str | None) -> Photo:
        """Adds the row without committing: the caller stores the file first, then commits."""
        self._lock(analysis)
        if analysis.state != "uploading":
            raise NotAllowed("This analysis has already started.")
        usable, files = self._count(analysis, Photo.refused_reason.is_(None)), self._count(analysis)
        if usable >= MAX_PHOTOS or files >= MAX_FILES:
            raise NotAllowed("An analysis takes at most 100 photos.")
        digest = hashlib.sha256(data).hexdigest()
        if not refused and self._count(analysis, Photo.sha256 == digest, Photo.refused_reason.is_(None)):
            refused = "Already added."
        photo = Photo(id=uuid.uuid4(), analysis_id=analysis.id, position=files + 1, filename=filename, sha256=digest,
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
