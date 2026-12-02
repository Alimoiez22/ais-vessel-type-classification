"""Command line entry point: ``python -m aisvtc.cli <stage> [--demo]``."""

from __future__ import annotations

import os

# Keep the machine usable: at most two threads everywhere. Must be set before numpy loads.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import argparse  # noqa: E402
from typing import Any  # noqa: E402

from aisvtc.config import (  # noqa: E402
    ROOT,
    Paths,
    demo_paths,
    load_class_map,
    load_params,
    real_paths,
)

STAGES = ("download", "prepare", "dataset", "tune", "leakage", "ablation", "final",
          "figures", "report")  # fmt: skip


def run_stage(stage: str, paths: Paths, params: dict[str, Any], demo: bool, note: str) -> None:
    class_map = load_class_map()
    days = [params["days"]["dev"], *params["days"]["other"]]
    if stage == "download":
        if demo:
            from aisvtc.synthetic import generate_day

            for i, day in enumerate(days):
                n = generate_day(paths.raw / f"aisdk-{day}.csv", day, i, int(params["seed"]))
                print(f"synthetic day {day}: {n} rows")
        else:
            from aisvtc.download import fetch_day

            for day in days:
                print(fetch_day(paths, day))
    elif stage == "prepare":
        from aisvtc.download import find_csv
        from aisvtc.prepare import prepare_day

        for day in days:
            csv = find_csv(paths, day)
            if csv is None:
                raise SystemExit(f"raw file for {day} not found; run the download stage first")
            print(prepare_day(day, csv, params, class_map, paths), flush=True)
    elif stage == "figures":
        from aisvtc.figures import make_all

        make_all(paths, params, class_map)
    elif stage == "report":
        from aisvtc.report import write_all

        write_all(paths, params, class_map, demo=demo)
    else:
        from aisvtc import experiment as E

        if stage == "dataset":
            E.stage_dataset(paths, params, class_map)
        elif stage == "tune":
            E.stage_tune(paths, params, class_map)
        elif stage == "leakage":
            E.stage_leakage(paths, params, class_map)
        elif stage == "ablation":
            E.stage_ablation(paths, params, class_map)
        elif stage == "final":
            E.stage_final(paths, params, class_map, note=note)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=(*STAGES, "all"))
    ap.add_argument("--demo", action="store_true", help="run on small synthetic data")
    ap.add_argument("--note", default="", help="reason recorded in the test access log")
    args = ap.parse_args()
    if args.demo:
        params = load_params(ROOT / "config" / "demo_params.yaml")
        paths = demo_paths()
    else:
        params = load_params()
        paths = real_paths()
    paths.ensure()
    for stage in STAGES if args.stage == "all" else (args.stage,):
        if args.demo and stage == "report":
            continue  # the cards and README tables describe the real data only
        print(f"== {stage} ==", flush=True)
        run_stage(stage, paths, params, args.demo, args.note)


if __name__ == "__main__":
    main()
