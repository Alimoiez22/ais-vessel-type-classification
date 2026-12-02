"""Run metadata written next to every results file: versions, seed, git commit, hardware."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from aisvtc.config import ROOT


def _git(*args: str) -> str:
    try:
        out = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True, timeout=30
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _ram_gb() -> float | None:
    try:
        if sys.platform == "win32":

            class MemStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong)
                    for n in ("total", "avail", "tp", "ap", "tv", "av", "aev")
                ]

            st = MemStatus()
            st.length = ctypes.sizeof(MemStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return round(float(st.total) / 2**30, 1)
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) / 2**20, 1)
    except (OSError, AttributeError, ValueError):
        return None
    return None


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def config_hash(*objects: Any) -> str:
    blob = json.dumps(objects, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def run_metadata(
    stage: str, params: dict[str, Any], extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    status = _git("status", "--porcelain", "--untracked-files=no")
    meta: dict[str, Any] = {
        "stage": stage,
        "utc_time": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status == "unknown" else status != "",
        "seed": params["seed"],
        "python": platform.python_version(),
        "packages": {
            p: version(p)
            for p in ("duckdb", "numpy", "pandas", "scikit-learn", "scipy", "matplotlib")
        },
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "threads_used": params["n_jobs"],
        "ram_gb": _ram_gb(),
        "params": params,
    }
    if extra:
        meta.update(extra)
    return meta


def write_metadata(
    results_dir: Path, stage: str, params: dict[str, Any], extra: dict[str, Any] | None = None
) -> None:
    path = results_dir / f"metadata_{stage}.json"
    path.write_text(
        json.dumps(run_metadata(stage, params, extra), indent=2) + "\n", encoding="utf-8"
    )
