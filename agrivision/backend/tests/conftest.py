"""Tests run on the real PostgreSQL and MinIO of the compose stack, in a separate database and bucket."""

import os
import uuid

import psycopg
import pytest
from sqlalchemy.orm import sessionmaker

from backend.db import Analysis, Base, create_tables, make_engine
from backend.repository.s3_bucket import PhotoStore
from backend.Settings import Settings

PG = os.environ.get("TEST_POSTGRES", "agrivision:agrivision-local@localhost:55432")


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings(
        _env_file=None, DEBUG=False, APP_NAME="test", APP_VERSION="0",
        AWS_DEFAULT_REGION="us-east-1", AWS_ACCESS_KEY_ID=os.environ.get("TEST_MINIO_USER", "agrivision"),
        AWS_SECRET_ACCESS_KEY=os.environ.get("TEST_MINIO_PASSWORD", "agrivision-local"),
        S3_ENDPOINT_URL="http://localhost:9000", S3_BUCKET_NAME=f"test-{uuid.uuid4().hex[:12]}",
        DATABASE_URL=f"postgresql+psycopg://{PG}/agrivision_test", MODEL_URL="http://model.test",
        OLLAMA_URL="http://ollama.test", SMTP_HOST="mail.test", MAIL_FROM="AgriVision AI <alerts@test.local>",
    )


@pytest.fixture(scope="session")
def engine(settings):
    with psycopg.connect(f"postgresql://{PG}/postgres", autocommit=True) as admin:
        admin.execute("DROP DATABASE IF EXISTS agrivision_test WITH (FORCE)")
        admin.execute("CREATE DATABASE agrivision_test")
    engine = make_engine(settings.DATABASE_URL)
    create_tables(engine)
    yield engine
    engine.dispose()
    with psycopg.connect(f"postgresql://{PG}/postgres", autocommit=True) as admin:
        admin.execute("DROP DATABASE agrivision_test WITH (FORCE)")


@pytest.fixture
def session_factory(engine):
    yield sessionmaker(engine, expire_on_commit=False)
    with engine.begin() as connection:
        for table in reversed(Base.metadata.sorted_tables):
            connection.execute(table.delete())


@pytest.fixture
def session(session_factory):
    with session_factory() as session:
        yield session


@pytest.fixture(scope="session")
def bucket(settings):
    store = PhotoStore(settings)
    store.ensure_bucket()
    yield store
    store.delete_prefix("")
    store.client.delete_bucket(Bucket=store.bucket)


@pytest.fixture
def store(bucket):
    yield bucket
    bucket.delete_prefix("")


@pytest.fixture
def analysis(session) -> Analysis:
    analysis = Analysis(token=uuid.uuid4().hex, email="farmer@example.com")
    session.add(analysis)
    session.commit()
    return analysis
