import asyncio
from pathlib import Path
from typing import Protocol

import boto3
from botocore.exceptions import ClientError

from app.config import Settings


class StorageBackend(Protocol):
    async def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None: ...
    async def get(self, key: str) -> bytes: ...
    async def delete(self, key: str) -> None: ...


def _validate_key(key: str) -> str:
    if not key or key.startswith("/") or "\x00" in key or "\\" in key:
        raise ValueError(f"Invalid storage key: {key!r}")
    parts = key.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"Invalid storage key: {key!r}")
    return key


class LocalDiskStorage:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        clean = _validate_key(key)
        target = (self.root / clean).resolve()
        if not target.is_relative_to(self.root) or target == self.root:
            raise ValueError(f"Invalid storage key: {key!r}")
        return target

    async def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        del content_type
        target = self._path(key)

        def _write() -> None:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

        await asyncio.to_thread(_write)

    async def get(self, key: str) -> bytes:
        target = self._path(key)

        def _read() -> bytes:
            if not target.is_file():
                raise FileNotFoundError(key)
            return target.read_bytes()

        return await asyncio.to_thread(_read)

    async def delete(self, key: str) -> None:
        target = self._path(key)
        await asyncio.to_thread(target.unlink, missing_ok=True)


class S3Storage:
    def __init__(
        self,
        bucket: str,
        endpoint_url: str | None = None,
        region_name: str | None = None,
    ) -> None:
        if not bucket:
            raise ValueError("S3_BUCKET is required when STORAGE_BACKEND=s3")
        self.bucket = bucket
        self._client = boto3.client("s3", endpoint_url=endpoint_url, region_name=region_name)

    async def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        clean = _validate_key(key)
        await asyncio.to_thread(
            self._client.put_object,
            Bucket=self.bucket,
            Key=clean,
            Body=data,
            ContentType=content_type,
        )

    async def get(self, key: str) -> bytes:
        clean = _validate_key(key)

        def _fetch() -> bytes:
            try:
                resp = self._client.get_object(Bucket=self.bucket, Key=clean)
                return resp["Body"].read()
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "")
                if code in {"NoSuchKey", "404"}:
                    raise FileNotFoundError(clean) from exc
                raise

        return await asyncio.to_thread(_fetch)

    async def delete(self, key: str) -> None:
        clean = _validate_key(key)
        await asyncio.to_thread(self._client.delete_object, Bucket=self.bucket, Key=clean)


def build_storage(settings: Settings) -> StorageBackend:
    if settings.storage_backend == "s3":
        return S3Storage(
            bucket=settings.s3_bucket,
            endpoint_url=settings.s3_endpoint_url,
            region_name=settings.s3_region,
        )
    return LocalDiskStorage(settings.storage_dir)
