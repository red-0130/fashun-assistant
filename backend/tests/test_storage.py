from pathlib import Path

import boto3
import pytest
from moto import mock_aws

from app.core.storage import LocalDiskStorage, S3Storage


@pytest.mark.anyio
async def test_local_storage_round_trip_and_traversal_guard(tmp_path: Path) -> None:
    store = LocalDiskStorage(tmp_path / "blobs")
    key = "u1/g1/cutout.webp"
    await store.put(key, b"webp-bytes", "image/webp")
    assert await store.get(key) == b"webp-bytes"

    await store.delete(key)
    await store.delete(key)  # idempotent
    with pytest.raises(FileNotFoundError):
        await store.get(key)

    for bad_key in ("../escape.txt", "/etc/passwd", "a/../../b", "a\\b", ""):
        with pytest.raises(ValueError):
            await store.put(bad_key, b"x")


@pytest.mark.anyio
async def test_s3_storage_round_trip_with_moto() -> None:
    bucket = "fashun-test-bucket"
    with mock_aws():
        boto3.client("s3", region_name="us-east-1").create_bucket(Bucket=bucket)
        store = S3Storage(bucket=bucket, region_name="us-east-1")
        key = "u1/g1/cutout.webp"

        await store.put(key, b"s3-webp", "image/webp")
        assert await store.get(key) == b"s3-webp"

        await store.delete(key)
        with pytest.raises(FileNotFoundError):
            await store.get(key)

        with pytest.raises(ValueError):
            await store.put("../escape.txt", b"x")
