"""Configuration, read from environment variables or a .env file."""

from loguru import logger as log
from pydantic import ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    DEBUG: bool
    APP_NAME: str
    APP_VERSION: str
    # object storage: MinIO, through the S3 API (the AWS_ names are the ones boto3 expects)
    AWS_DEFAULT_REGION: str
    AWS_ACCESS_KEY_ID: str
    AWS_SECRET_ACCESS_KEY: str
    S3_ENDPOINT_URL: str
    S3_BUCKET_NAME: str
    # postgres
    DATABASE_URL: str
    # crop disease model (the image released by the training pipeline)
    MODEL_URL: str
    # report text
    OLLAMA_URL: str
    LLM_MODEL: str = "qwen2.5:3b"
    # alert email
    SMTP_HOST: str
    SMTP_PORT: int = 1025
    SMTP_USER: str = ""
    SMTP_PASSWORD: str = ""
    MAIL_FROM: str
    PUBLIC_URL: str = "http://localhost:3000"

    @classmethod
    def load_env(cls) -> "Settings":
        try:
            return cls()
        except ValidationError as error:
            # names only: the full error would print the values, secrets included
            log.error(f"Invalid environment configuration: {[e['loc'][0] for e in error.errors()]}")
            raise
