"""Shared helpers for the pipeline: loading settings and fingerprinting files.

- load_params: reads the settings from params.yaml
- file_sha256: gives a file a unique fingerprint, used to check that data has not changed
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml


def load_params(path: str | Path = "params.yaml") -> dict[str, Any]:
    """Read the pipeline settings from a YAML file and return them as a dictionary.

    Uses safe_load so that only plain data is read, never executable code.
    """
    with open(path, "r", encoding="utf-8") as params_file:
        return yaml.safe_load(params_file)


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 fingerprint (hex string) of a file.

    The file is read in 64 KB pieces, so even large files do not use much memory.
    """
    hasher = hashlib.sha256()
    with open(path, "rb") as data_file:
        for block in iter(lambda: data_file.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()