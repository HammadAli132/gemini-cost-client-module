"""
utils.py

Small generic helpers shared by callers of this module.
"""

from __future__ import annotations

import os
from pathlib import Path


def split_count(total: int, max_per_call: int) -> list[int]:
    """Split `total` items into as-even-as-possible call sizes, each capped
    at `max_per_call`. e.g. split_count(58, 25) -> [20, 19, 19]."""
    if total <= max_per_call:
        return [total]
    n_calls = (total + max_per_call - 1) // max_per_call
    base = total // n_calls
    rem = total % n_calls
    return [base + (1 if i < rem else 0) for i in range(n_calls)]


def load_api_key(env_path: str | Path | None = None, var_name: str = "GEMINI_API_KEY") -> str | None:
    """Read `var_name` from a .env file and set it in os.environ. Returns the
    key if found, None otherwise.

    If env_path is not given, searches ./.env relative to the current
    working directory, then .env in each parent directory up to the
    filesystem root -- works whether you run scripts from a repo root or a
    subdirectory. Already-set environment variables take priority and skip
    the file search entirely.
    """
    if os.environ.get(var_name):
        return os.environ[var_name]

    if env_path is not None:
        search_paths = [Path(env_path)]
    else:
        cwd = Path.cwd()
        search_paths = [cwd / ".env", *(p / ".env" for p in cwd.parents)]

    for path in search_paths:
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith(f"{var_name}="):
                    key = line.split("=", 1)[1].strip().strip("'\"")
                    os.environ[var_name] = key
                    return key
    return None
