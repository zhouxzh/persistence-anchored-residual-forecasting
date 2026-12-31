"""Atomic records and reproducible, domain-separated random streams."""

import hashlib
import os
import json
from pathlib import Path


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def seed_for(*items):
    return int(hashlib.sha256(json.dumps(items).encode()).hexdigest()[:15], 16)


def atomic(path, writer):
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def record(path, data):
    atomic(
        path,
        lambda f: f.write(
            json.dumps(data, sort_keys=True, indent=2, allow_nan=False).encode()
        ),
    )


def read(path):
    return json.loads(path.read_text())


def complete(folder, deep=False):
    manifest = folder / "manifest.json"
    if not manifest.exists():
        return False
    content = read(manifest)
    for name, digest in content["files"].items():
        path = folder / name
        if sha(path) != digest:
            raise ValueError("corrupt artifact " + str(path))
        if deep and path.name == "manifest.json":
            complete(path.parent, True)
    return True
