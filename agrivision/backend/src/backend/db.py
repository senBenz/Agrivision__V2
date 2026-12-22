"""PostgreSQL tables: analyses, their photos, and the job queue."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Engine, ForeignKey, Index, create_engine, func, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    type_annotation_map = {datetime: DateTime(timezone=True), dict: JSONB, list: JSONB}


class Analysis(Base):
    __tablename__ = "analyses"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    token: Mapped[str] = mapped_column(unique=True)  # the private link
    email: Mapped[str]
    name: Mapped[str | None]
    phone: Mapped[str | None]
    state: Mapped[str] = mapped_column(default="uploading")  # uploading, queued, processing, done, failed
    risk: Mapped[str | None]  # high, medium, uncertain, low
    summary: Mapped[dict | None]
    report: Mapped[dict | None]
    model_version: Mapped[int | None]
    error: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    finished_at: Mapped[datetime | None]
    notified_at: Mapped[datetime | None]

    photos: Mapped[list["Photo"]] = relationship(order_by="Photo.position")


class Photo(Base):
    __tablename__ = "photos"
    __table_args__ = (
        # the same photo counts once: copies would create false outbreaks
        Index("one_copy_per_analysis", "analysis_id", "sha256", unique=True,
              postgresql_where=text("refused_reason IS NULL")),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    analysis_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), index=True)
    position: Mapped[int]
    filename: Mapped[str]
    sha256: Mapped[str]
    tmp_key: Mapped[str | None]
    refused_reason: Mapped[str | None]
    label: Mapped[str | None]
    confidence: Mapped[float | None]
    top3: Mapped[list | None]
    status: Mapped[str | None]  # healthy, diseased, uncertain
    kept_key: Mapped[str | None]
    kept_until: Mapped[datetime | None]


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(primary_key=True)
    analysis_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), unique=True)
    attempts: Mapped[int] = mapped_column(default=0)
    locked_until: Mapped[datetime | None]
    done: Mapped[bool] = mapped_column(default=False)


def make_engine(url: str) -> Engine:
    return create_engine(url, pool_pre_ping=True)


def create_tables(engine: Engine) -> None:
    Base.metadata.create_all(engine)
