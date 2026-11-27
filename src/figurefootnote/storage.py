"""Object storage behind a small protocol.

S3ObjectStore talks to any S3-compatible service (SeaweedFS in Compose). MemoryObjectStore
backs unit tests. Object keys are built by the helpers below so the layout is documented
in one place:

  sources/sha256/<aa>/<sha256>.pdf          original bytes, content-addressed, shared by builds
  builds/<build_id>/pages/<nnnn>.png        page renders
  builds/<build_id>/crops/<element_id>.png  table/figure crops
  builds/<build_id>/parser/docling.json.gz  full parser output, versioned with the build
  builds/<build_id>/manifest.json           build summary
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol
from uuid import UUID

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError


def source_key(sha256: str) -> str:
    return f"sources/sha256/{sha256[:2]}/{sha256}.pdf"


def build_prefix(build_id: UUID | str) -> str:
    return f"builds/{build_id}/"


def page_render_key(build_id: UUID | str, page_no: int) -> str:
    return f"{build_prefix(build_id)}pages/{page_no:04d}.png"


def crop_key(build_id: UUID | str, element_id: UUID | str) -> str:
    return f"{build_prefix(build_id)}crops/{element_id}.png"


def parser_output_key(build_id: UUID | str, name: str) -> str:
    return f"{build_prefix(build_id)}parser/{name}"


def manifest_key(build_id: UUID | str) -> str:
    return f"{build_prefix(build_id)}manifest.json"


class ObjectMissing(KeyError):
    """The object does not exist in the store."""


def _is_missing(e: ClientError) -> bool:
    return e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound")


class ObjectStore(Protocol):
    def put(self, key: str, data: bytes, content_type: str) -> None: ...
    def get(self, key: str) -> bytes: ...
    def exists(self, key: str) -> bool: ...
    def open(self, key: str, chunk_size: int = 64 * 1024) -> Iterator[bytes]:
        """Start reading now (raises ObjectMissing immediately), stream chunks later."""
        ...

    def list_keys(self, prefix: str) -> list[str]: ...
    def delete_prefix(self, prefix: str) -> int: ...


class S3ObjectStore:
    def __init__(
        self, endpoint: str, access_key: str, secret_key: str, bucket: str, region: str
    ) -> None:
        self.bucket = bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region,
            config=Config(
                s3={"addressing_style": "path"},
                retries={"max_attempts": 3, "mode": "standard"},
                # SeaweedFS does not need the newer default checksum headers.
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
            ),
        )

    @classmethod
    def from_settings(cls, s) -> S3ObjectStore:  # s: Settings
        return cls(s.s3_endpoint, s.s3_access_key, s.s3_secret_key, s.s3_bucket, s.s3_region)

    def ensure_bucket(self) -> None:
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError:
            self.client.create_bucket(Bucket=self.bucket)

    def put(self, key: str, data: bytes, content_type: str) -> None:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)

    def get(self, key: str) -> bytes:
        return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError as e:
            if _is_missing(e):
                return False
            raise

    def open(self, key: str, chunk_size: int = 64 * 1024) -> Iterator[bytes]:
        try:
            body = self.client.get_object(Bucket=self.bucket, Key=key)["Body"]
        except ClientError as e:
            if _is_missing(e):
                raise ObjectMissing(key) from e
            raise

        def chunks() -> Iterator[bytes]:
            try:
                yield from body.iter_chunks(chunk_size)
            finally:
                body.close()

        return chunks()

    def list_keys(self, prefix: str) -> list[str]:
        keys: list[str] = []
        for page in self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=prefix
        ):
            keys.extend(o["Key"] for o in page.get("Contents", []))
        return keys

    def delete_prefix(self, prefix: str) -> int:
        keys = self.list_keys(prefix)
        for i in range(0, len(keys), 1000):
            batch = [{"Key": k} for k in keys[i : i + 1000]]
            self.client.delete_objects(Bucket=self.bucket, Delete={"Objects": batch})
        return len(keys)


class MemoryObjectStore:
    """In-process store for unit tests."""

    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, str]] = {}

    def put(self, key: str, data: bytes, content_type: str) -> None:
        self.objects[key] = (data, content_type)

    def get(self, key: str) -> bytes:
        return self.objects[key][0]

    def exists(self, key: str) -> bool:
        return key in self.objects

    def open(self, key: str, chunk_size: int = 64 * 1024) -> Iterator[bytes]:
        if key not in self.objects:
            raise ObjectMissing(key)
        data = self.get(key)
        return iter([data[i : i + chunk_size] for i in range(0, len(data), chunk_size)])

    def list_keys(self, prefix: str) -> list[str]:
        return sorted(k for k in self.objects if k.startswith(prefix))

    def delete_prefix(self, prefix: str) -> int:
        keys = self.list_keys(prefix)
        for k in keys:
            del self.objects[k]
        return len(keys)
