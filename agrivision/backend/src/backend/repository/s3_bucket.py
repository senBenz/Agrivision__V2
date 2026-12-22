"""Photo storage in MinIO, through the S3 API.

    tmp/<analysis id>/        every uploaded photo; deleted after notification, or after 1 day
    high-risk/<analysis id>/  small copies of the photos behind an alert; deleted after 30 days
"""

import boto3
from botocore.exceptions import ClientError

from backend.Settings import Settings

TMP, HIGH_RISK = "tmp/", "high-risk/"
EXPIRY_DAYS = {TMP: 1, HIGH_RISK: 30}


class PhotoMissing(LookupError):
    pass


class PhotoStore:
    def __init__(self, settings: Settings):
        self.bucket = settings.S3_BUCKET_NAME
        self.client = boto3.client(
            "s3", endpoint_url=settings.S3_ENDPOINT_URL, region_name=settings.AWS_DEFAULT_REGION,
            aws_access_key_id=settings.AWS_ACCESS_KEY_ID, aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY,
        )

    def ensure_bucket(self) -> None:
        try:
            self.client.create_bucket(Bucket=self.bucket)
        except (self.client.exceptions.BucketAlreadyOwnedByYou, self.client.exceptions.BucketAlreadyExists):
            pass
        self.client.put_bucket_lifecycle_configuration(Bucket=self.bucket, LifecycleConfiguration={"Rules": [
            {"ID": prefix.strip("/"), "Status": "Enabled", "Filter": {"Prefix": prefix}, "Expiration": {"Days": days}}
            for prefix, days in EXPIRY_DAYS.items()]})

    def expiry_days(self) -> dict[str, int]:
        rules = self.client.get_bucket_lifecycle_configuration(Bucket=self.bucket)["Rules"]
        return {rule["Filter"]["Prefix"]: rule["Expiration"]["Days"] for rule in rules}

    def put(self, key: str, data: bytes, content_type: str) -> None:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)

    def get(self, key: str) -> bytes:
        try:
            return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except ClientError as error:
            if error.response["Error"]["Code"] in ("NoSuchKey", "404"):
                raise PhotoMissing(key) from None
            raise

    def list(self, prefix: str) -> list[str]:
        pages = self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix)
        return [item["Key"] for page in pages for item in page.get("Contents", [])]

    def delete_prefix(self, prefix: str) -> None:
        for key in self.list(prefix):
            self.client.delete_object(Bucket=self.bucket, Key=key)
