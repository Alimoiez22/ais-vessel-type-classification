"""Paths and configuration loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
SQL_DIR = Path(__file__).resolve().parent / "sql"


@dataclass(frozen=True)
class Paths:
    """Where one run reads and writes. The demo uses a separate tree from the real run."""

    raw: Path
    interim: Path
    processed: Path
    results: Path
    figures: Path

    def ensure(self) -> None:
        for p in (self.interim, self.processed, self.results, self.figures):
            p.mkdir(parents=True, exist_ok=True)


def real_paths() -> Paths:
    return Paths(
        raw=ROOT / "data" / "raw",
        interim=ROOT / "data" / "interim",
        processed=ROOT / "data" / "processed",
        results=ROOT / "experiments" / "results",
        figures=ROOT / "docs" / "figures",
    )


def demo_paths() -> Paths:
    base = ROOT / "data" / "demo"
    return Paths(
        raw=base / "raw",
        interim=base / "interim",
        processed=base / "processed",
        results=ROOT / "experiments" / "demo" / "results",
        figures=ROOT / "experiments" / "demo" / "figures",
    )


def load_params(path: Path | None = None) -> dict[str, Any]:
    with open(path or ROOT / "config" / "params.yaml", encoding="utf-8") as f:
        params: dict[str, Any] = yaml.safe_load(f)
    return params


@dataclass(frozen=True)
class ClassMap:
    """Declared ship type text -> study class."""

    classes: tuple[str, ...]
    raw_to_class: dict[str, str]
    dropped: tuple[str, ...]

    def map(self, raw: str | None) -> str | None:
        if raw is None:
            return None
        return self.raw_to_class.get(raw)


def load_class_map(path: Path | None = None) -> ClassMap:
    with open(path or ROOT / "config" / "classes.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    raw_to_class: dict[str, str] = {}
    for cls, raws in cfg["classes"].items():
        for raw in raws:
            if raw in raw_to_class:
                raise ValueError(f"declared type {raw!r} is mapped twice")
            raw_to_class[raw] = cls
    overlap = set(cfg["dropped"]) & set(raw_to_class)
    if overlap:
        raise ValueError(f"declared types both mapped and dropped: {sorted(overlap)}")
    return ClassMap(tuple(cfg["classes"].keys()), raw_to_class, tuple(cfg["dropped"]))
