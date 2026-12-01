"""Object storage adapter: MinIO locally, GCS in the cloud.

STORAGE_BACKEND picks the backend (see config.py):
- minio (default): local Docker Compose, S3 API through boto3.
- gcs: Google Cloud Storage. Credentials come from Application Default
  Credentials (GitHub Actions: google-github-actions/auth; laptop:
  `gcloud auth application-default login`), so no key lives in the repo.

MinIO has one bucket per layer (raw, features, artifacts). GCS bucket names
are global, so the GCS backend uses one bucket (GCS_BUCKET) and turns the
logical bucket name into a prefix: raw/<key>.

Only repository.py should call get/list; callers ask the repository for
snapshots by meaning, not by key.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from .config import SETTINGS


@dataclass(frozen=True)
class StoredObject:
    key: str
    created: datetime  # when the object was written, timezone-aware UTC
    size: int


class ObjectStore(Protocol):
    def ensure_bucket(self, bucket: str) -> None: ...
    def put(self, bucket: str, key: str, data: bytes, content_type: str = "text/csv") -> None: ...
    def get(self, bucket: str, key: str) -> bytes: ...
    def list(self, bucket: str, prefix: str) -> list[StoredObject]: ...


class MinioStore:
    def __init__(self) -> None:
        import boto3

        self._s3 = boto3.client(
            "s3",
            endpoint_url=SETTINGS.minio_endpoint,
            aws_access_key_id=SETTINGS.minio_admin,
            aws_secret_access_key=SETTINGS.minio_secret,
        )

    def ensure_bucket(self, bucket: str) -> None:
        existing = {b["Name"] for b in self._s3.list_buckets().get("Buckets", [])}
        if bucket not in existing:
            self._s3.create_bucket(Bucket=bucket)

    def put(self, bucket: str, key: str, data: bytes, content_type: str = "text/csv") -> None:
        self._s3.put_object(Bucket=bucket, Key=key, Body=data, ContentType=content_type)

    def get(self, bucket: str, key: str) -> bytes:
        return self._s3.get_object(Bucket=bucket, Key=key)["Body"].read()

    def list(self, bucket: str, prefix: str) -> list[StoredObject]:
        # A fresh MinIO has no buckets yet; that means "nothing stored", not an error.
        self.ensure_bucket(bucket)
        paginator = self._s3.get_paginator("list_objects_v2")
        return [
            StoredObject(o["Key"], o["LastModified"], o["Size"])
            for page in paginator.paginate(Bucket=bucket, Prefix=prefix)
            for o in page.get("Contents", [])
        ]


class GcsStore:
    def __init__(self) -> None:
        from google.cloud import storage

        if not SETTINGS.gcs_bucket:
            raise RuntimeError("STORAGE_BACKEND=gcs needs GCS_BUCKET")
        self._client = storage.Client()
        self._bucket = self._client.bucket(SETTINGS.gcs_bucket)

    def ensure_bucket(self, bucket: str) -> None:
        # The bucket is created once outside the pipeline (region, versioning, IAM).
        # The pipeline's service account may only read and write objects, not buckets.
        return None

    def put(self, bucket: str, key: str, data: bytes, content_type: str = "text/csv") -> None:
        self._bucket.blob(f"{bucket}/{key}").upload_from_string(data, content_type=content_type)

    def get(self, bucket: str, key: str) -> bytes:
        return self._bucket.blob(f"{bucket}/{key}").download_as_bytes()

    def list(self, bucket: str, prefix: str) -> list[StoredObject]:
        strip = len(bucket) + 1
        return [
            StoredObject(b.name[strip:], b.time_created, b.size)
            for b in self._client.list_blobs(self._bucket, prefix=f"{bucket}/{prefix}")
        ]


def get_client() -> ObjectStore:
    if SETTINGS.storage_backend == "gcs":
        return GcsStore()
    return MinioStore()
