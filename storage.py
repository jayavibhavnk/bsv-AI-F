"""
Thin wrapper around boto3 for all Tigris (S3-compatible) operations.
All functions share a single lazy client and always target TIGRIS_BUCKET_NAME.
"""
import os
from pathlib import Path

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

from config import (
    TIGRIS_ACCESS_KEY,
    TIGRIS_SECRET_KEY,
    TIGRIS_BUCKET_NAME,
    TIGRIS_ENDPOINT,
)

_client = None


def get_client():
    global _client
    if _client is None:
        _client = boto3.client(
            "s3",
            endpoint_url=TIGRIS_ENDPOINT,
            aws_access_key_id=TIGRIS_ACCESS_KEY,
            aws_secret_access_key=TIGRIS_SECRET_KEY,
            config=Config(s3={"addressing_style": "virtual"}),
        )
    return _client


# ---------------------------------------------------------------------------
# Upload helpers
# ---------------------------------------------------------------------------

def upload_file(local_path: str | Path, key: str) -> None:
    """Upload a single file to Tigris at the given key."""
    get_client().upload_file(str(local_path), TIGRIS_BUCKET_NAME, key)


def upload_directory(local_dir: str | Path, prefix: str) -> int:
    """
    Recursively upload every file in local_dir to Tigris under prefix.
    Returns the number of files uploaded.
    """
    local_dir = Path(local_dir)
    prefix = prefix.rstrip("/") + "/"
    count = 0
    for path in sorted(local_dir.rglob("*")):
        if path.is_file():
            relative = path.relative_to(local_dir)
            key = f"{prefix}{relative}"
            upload_file(path, key)
            count += 1
    return count


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def download_file(key: str, local_path: str | Path) -> None:
    """Download a single object from Tigris to local_path."""
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    get_client().download_file(TIGRIS_BUCKET_NAME, key, str(local_path))


def download_prefix(prefix: str, local_dir: str | Path) -> int:
    """
    Download all objects whose key starts with prefix into local_dir,
    preserving the relative sub-path.  Returns the number of files downloaded.
    """
    local_dir = Path(local_dir)
    prefix = prefix.rstrip("/") + "/"
    objects = list_objects(prefix)
    if not objects:
        raise FileNotFoundError(f"No objects found under prefix '{prefix}' in bucket '{TIGRIS_BUCKET_NAME}'")
    for obj in objects:
        key = obj["Key"]
        relative = key[len(prefix):]
        if not relative:          # skip the "folder" placeholder object if any
            continue
        dest = local_dir / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        get_client().download_file(TIGRIS_BUCKET_NAME, key, str(dest))
    return len(objects)


# ---------------------------------------------------------------------------
# List helpers
# ---------------------------------------------------------------------------

def list_objects(prefix: str) -> list[dict]:
    """Return all object metadata dicts under the given prefix."""
    prefix = prefix.rstrip("/") + "/"
    paginator = get_client().get_paginator("list_objects_v2")
    results = []
    for page in paginator.paginate(Bucket=TIGRIS_BUCKET_NAME, Prefix=prefix):
        results.extend(page.get("Contents", []))
    return results


def list_immediate_prefixes(prefix: str) -> list[str]:
    """
    Return the immediate 'subdirectory' names under prefix
    (uses the S3 delimiter trick).
    """
    prefix = prefix.rstrip("/") + "/"
    paginator = get_client().get_paginator("list_objects_v2")
    prefixes = []
    for page in paginator.paginate(Bucket=TIGRIS_BUCKET_NAME, Prefix=prefix, Delimiter="/"):
        for cp in page.get("CommonPrefixes", []):
            # strip the parent prefix to get just the name
            sub = cp["Prefix"][len(prefix):].rstrip("/")
            if sub:
                prefixes.append(sub)
    return prefixes


def object_exists(key: str) -> bool:
    try:
        get_client().head_object(Bucket=TIGRIS_BUCKET_NAME, Key=key)
        return True
    except ClientError:
        return False
