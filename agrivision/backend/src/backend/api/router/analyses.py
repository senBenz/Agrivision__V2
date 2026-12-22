"""The five routes of an analysis. The token in the path is the private link: whoever has it can read the report."""

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy.orm import Session

from backend.db import Analysis, Photo
from backend.repository.analyses import EMAIL_PATIENCE, AnalysisRepo, NotAllowed
from backend.repository.s3_bucket import PhotoMissing, PhotoStore
from backend.services.decision import load_rules
from backend.services.labels import label_for
from backend.services.validation.image_validator import MAX_BYTES, check_photo

router = APIRouter(prefix="/analyses", tags=["analyses"])


def get_session(request: Request) -> Iterator[Session]:
    with request.app.state.sessions() as session:
        yield session


def get_store(request: Request) -> PhotoStore:
    return request.app.state.store


RULES = load_rules()

SessionDep = Annotated[Session, Depends(get_session)]
StoreDep = Annotated[PhotoStore, Depends(get_store)]


def get_analysis(token: str, session: SessionDep) -> Analysis:
    analysis = AnalysisRepo(session).by_token(token)
    if analysis is None:
        raise HTTPException(404, "Analysis not found.")
    return analysis


AnalysisDep = Annotated[Analysis, Depends(get_analysis)]

ContactText = Annotated[str, Field(max_length=200, pattern=r"^[^\x00-\x1f]*$")]


class NewAnalysis(BaseModel):
    email: EmailStr
    name: ContactText | None = None
    phone: ContactText | None = None


@router.post("", status_code=201)
def create(body: NewAnalysis, session: SessionDep) -> dict:
    return {"token": AnalysisRepo(session).create(body.email, body.name, body.phone).token}


@router.post("/{token}/images", status_code=201)
def upload(image: UploadFile, analysis: AnalysisDep, session: SessionDep, store: StoreDep,
           photo_id: Annotated[uuid.UUID | None, Form()] = None) -> dict:
    data = image.file.read(MAX_BYTES + 1)
    filename = "".join(c for c in image.filename or "" if c.isprintable())[-200:] or "photo"
    try:
        photo = AnalysisRepo(session).add_photo(analysis, filename, data, check_photo(filename, data), photo_id)
    except NotAllowed as error:
        raise HTTPException(409, str(error)) from None
    if photo.tmp_key and analysis.state == "uploading":  # a repeated upload stores the same bytes again
        store.put(photo.tmp_key, data, "application/octet-stream")
    session.commit()
    return {"id": photo.id, "filename": photo.filename, "refused_reason": photo.refused_reason}


@router.post("/{token}/start", status_code=202)
def start(analysis: AnalysisDep, session: SessionDep) -> dict:
    try:
        AnalysisRepo(session).queue(analysis)
    except NotAllowed as error:
        raise HTTPException(409, str(error)) from None
    return {"state": analysis.state}


@router.get("/{token}")
def read(analysis: AnalysisDep) -> dict:
    usable = [p for p in analysis.photos if not p.refused_reason]
    return {
        "state": analysis.state, "done": sum(p.status is not None for p in usable), "total": len(usable),
        "risk": analysis.risk, "summary": analysis.summary, "report": analysis.report,
        "model_version": analysis.model_version, "error": analysis.error, "email": _email(analysis), "created_at": analysis.created_at,
        "photos": [_photo(p) for p in analysis.photos],
    }


def _email(analysis: Analysis) -> str | None:
    """What happened to the alert email. None: this analysis sends none."""
    if analysis.state != "done" or analysis.risk != "high":
        return None
    if analysis.notified_at:
        return "sent"
    return "pending" if datetime.now(UTC) < analysis.finished_at + EMAIL_PATIENCE else "failed"


def _expired(photo: Photo) -> bool:
    return photo.kept_until is not None and photo.kept_until <= datetime.now(UTC)


def _photo(photo: Photo) -> dict:
    label = label_for(photo.label) if photo.label else None
    return {
        "id": photo.id, "filename": photo.filename, "refused_reason": photo.refused_reason, "status": photo.status,
        "confidence": photo.confidence, "crop": label and label.crop, "disease": label and label.disease,
        # unclear, but the likely disease is a serious one: shown first
        "check_again": photo.status == "uncertain" and photo.label in RULES.severe,
        "image": None if not photo.kept_key else "expired" if _expired(photo) else "available",
    }


@router.get("/{token}/images/{photo_id}")
def kept_photo(photo_id: uuid.UUID, analysis: AnalysisDep, session: SessionDep, store: StoreDep) -> Response:
    photo = session.get(Photo, photo_id)
    if photo is None or photo.analysis_id != analysis.id or not photo.kept_key:
        raise HTTPException(404, "Photo not found.")
    if _expired(photo):
        raise HTTPException(410, "Photo expired.")
    try:
        data = store.get(photo.kept_key)
    except PhotoMissing:
        raise HTTPException(410, "Photo expired.") from None
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})
