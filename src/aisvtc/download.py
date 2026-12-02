"""Fetch the DMA daily files listed in ``data/manifest.json`` and check them against it."""

from __future__ import annotations

import json
import os
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aisvtc.config import ROOT, Paths
from aisvtc.meta import file_sha256

MANIFEST = ROOT / "data" / "manifest.json"
URL_PATTERN = "http://aisdata.ais.dk/aisdk-{day}.zip"


def read_manifest() -> dict[str, Any]:
    if MANIFEST.exists():
        data: dict[str, Any] = json.loads(MANIFEST.read_text(encoding="utf-8"))
        return data
    return {"files": {}}


def find_csv(paths: Paths, day: str) -> Path | None:
    """The unzipped daily CSV: in the raw folder, or in the folder named by the
    environment variable AISVTC_EXTRA_RAW_DIR (a read-only copy kept elsewhere)."""
    name = f"aisdk-{day}.csv"
    candidates = [paths.raw / name]
    extra = os.environ.get("AISVTC_EXTRA_RAW_DIR")
    if extra:
        candidates.append(Path(extra) / name)
    for c in candidates:
        if c.exists():
            return c
    return None


def record_zip(day: str, zip_path: Path, url: str, note: str = "") -> dict[str, Any]:
    """Add or check the manifest entry of a downloaded zip. Raises on a checksum mismatch."""
    manifest = read_manifest()
    sha = file_sha256(zip_path)
    with zipfile.ZipFile(zip_path) as z:
        info = z.infolist()[0]
    entry = {
        "url": url,
        "zip_bytes": zip_path.stat().st_size,
        "zip_sha256": sha,
        "csv_name": info.filename,
        "csv_bytes": info.file_size,
        "recorded_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": note,
    }
    old = manifest["files"].get(f"aisdk-{day}.zip")
    if old and old["zip_sha256"] != sha:
        raise RuntimeError(f"checksum of aisdk-{day}.zip differs from data/manifest.json")
    if not old:
        manifest["files"][f"aisdk-{day}.zip"] = entry
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return entry


def fetch_day(paths: Paths, day: str) -> Path:
    """Download (if needed), verify and unzip one day. Returns the CSV path."""
    found = find_csv(paths, day)
    if found:
        return found
    paths.raw.mkdir(parents=True, exist_ok=True)
    url = URL_PATTERN.format(day=day)
    zip_path = paths.raw / f"aisdk-{day}.zip"
    if not zip_path.exists():
        print(f"downloading {url}", flush=True)
        urllib.request.urlretrieve(url, zip_path)  # noqa: S310 - fixed official URL
    record_zip(day, zip_path, url)
    with zipfile.ZipFile(zip_path) as z:
        z.extract(f"aisdk-{day}.csv", paths.raw)
    return paths.raw / f"aisdk-{day}.csv"
