"""The experiment stages. Every number in the docs comes from a CSV written here.

Stages, in order:
  dataset   labels, vessel split, counts                       (no model)
  tune      grouped cross-validation on the training vessels   (RQ1 model choice)
  leakage   random-segment CV against vessel-grouped CV        (RQ2, part 1)
  ablation  feature-group ablation with grouped CV             (RQ4, part 1)
  final     fit, calibrate on validation, permutation importance on validation,
            then the single evaluation on the test sets        (RQ1, RQ2 part 2, RQ3, RQ4)
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from aisvtc import metrics as M
from aisvtc.calibration import apply_temperature, fit_temperature
from aisvtc.config import ROOT, ClassMap, Paths
from aisvtc.features import FEATURE_GROUPS, FEATURES, assert_allowed, features_of, features_without
from aisvtc.meta import config_hash, run_metadata, write_metadata
from aisvtc.models import BASELINES, MODELS, candidates, make_model
from aisvtc.prepare import load_segments, load_vessels
from aisvtc.splits import assert_group_disjoint, split_vessels

ERROR_STAT_COLUMNS = (
    "sog_median", "sog_max", "frac_stopped", "n_stops", "path_km", "straightness",
    "turn_abs_mean", "duration_h",
)  # fmt: skip


# --------------------------------------------------------------------------- helpers


def all_days(params: dict[str, Any]) -> list[str]:
    return [params["days"]["dev"], *params["days"]["other"]]


def encode(labels: pd.Series, class_map: ClassMap) -> np.ndarray:
    lookup = {c: i for i, c in enumerate(class_map.classes)}
    return labels.map(lookup).to_numpy(dtype=np.int64)


def proba_full(model: Any, X: pd.DataFrame, n_classes: int) -> np.ndarray:
    """Probabilities with one column per study class, also if a class was absent in training."""
    p = np.asarray(model.predict_proba(X), dtype=np.float64)
    out = np.zeros((len(X), n_classes))
    out[:, np.asarray(model.classes_, dtype=int)] = p
    return out


def fit_model(
    name: str, hp: dict[str, Any] | None, X: pd.DataFrame, y: np.ndarray,
    n_classes: int, params: dict[str, Any],
) -> Any:  # fmt: skip
    assert_allowed(X.columns)
    model = make_model(name, hp, n_classes, int(params["seed"]), int(params["n_jobs"]))
    model.fit(X, y)
    return model


def load_eval_sets(paths: Paths, params: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Labelled segments of every evaluation set. Requires the ``dataset`` stage."""
    split = pd.read_parquet(paths.processed / "split.parquet")
    dev = load_segments(paths, params["days"]["dev"])
    dev = dev[dev["label"].notna()].merge(split[["vessel_key", "split"]], on="vessel_key")
    sets = {s: dev[dev["split"] == s].drop(columns="split").reset_index(drop=True)
            for s in ("train", "val", "test")}  # fmt: skip
    fitted = set(split.loc[split["split"].isin(["train", "val"]), "vessel_key"])
    for day in params["days"]["other"]:
        seg = load_segments(paths, day)
        seg = seg[seg["label"].notna()].reset_index(drop=True)
        seen = seg["vessel_key"].isin(fitted)
        sets[f"{day}_unseen"] = seg[~seen].reset_index(drop=True)
        sets[f"{day}_seen"] = seg[seen].reset_index(drop=True)
    assert_group_disjoint(*(sets[s]["vessel_key"].to_numpy() for s in ("train", "val", "test")))
    for name, df in sets.items():
        if name.endswith("_unseen"):
            assert_group_disjoint(
                df["vessel_key"].to_numpy(),
                np.concatenate([sets["train"]["vessel_key"], sets["val"]["vessel_key"]]),
            )
    return sets


def hashed_id(vessel_key: Any, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{int(vessel_key)}".encode()).hexdigest()[:10]


def get_salt(paths: Paths) -> str:
    """A random local salt, never committed, so that published hashes cannot be reversed
    by trying all MMSI numbers."""
    f = paths.processed / "salt.txt"
    if not f.exists():
        f.write_text(secrets.token_hex(16), encoding="utf-8")
    return f.read_text(encoding="utf-8").strip()


# --------------------------------------------------------------------------- dataset


def stage_dataset(paths: Paths, params: dict[str, Any], class_map: ClassMap) -> None:
    paths.ensure()
    days = all_days(params)
    logs, seglogs, label_rows, type_rows = [], [], [], []
    vessels_by_day: dict[str, pd.DataFrame] = {}
    for day in days:
        logs.append(pd.read_csv(paths.processed / f"cleaning_log_{day}.csv"))
        seglogs.append(pd.read_csv(paths.processed / f"segment_filter_log_{day}.csv"))
        ves, seg = load_vessels(paths, day), load_segments(paths, day)
        vessels_by_day[day] = ves
        with_seg = ves[ves["vessel_key"].isin(seg["vessel_key"])]
        raw = with_seg["ship_type_raw"]
        label_rows.append({
            "day": day,
            "vessels_after_cleaning": len(ves),
            "vessels_with_moving_segment": len(with_seg),
            "labelled": int(with_seg["label"].notna().sum()),
            "unlabelled_type_missing": int(raw.isna().sum()),
            "unlabelled_type_in_dropped_list": int(raw.isin(class_map.dropped).sum()),
            "unlabelled_type_not_in_mapping": int(
                (raw.notna() & ~raw.isin(class_map.dropped) & with_seg["label"].isna()).sum()),
            "vessels_with_more_than_one_declared_type": int((ves["n_declared_types"] > 1).sum()),
            "moving_segments": len(seg),
            "moving_segments_labelled": int(seg["label"].notna().sum()),
        })  # fmt: skip
        segs_per_type = seg.groupby(seg["ship_type_raw"].fillna("(missing)")).agg(
            vessels_with_moving_segment=("vessel_key", "nunique"), moving_segments=("vessel_key", "size"))  # fmt: skip
        all_per_type = ves.groupby(ves["ship_type_raw"].fillna("(missing)")).size()
        for raw_type, n_all in all_per_type.items():
            cls = class_map.map(str(raw_type))
            type_rows.append({
                "day": day, "declared_type": raw_type, "study_class": cls or "(unlabelled)",
                "vessels_after_cleaning": int(n_all),
                "vessels_with_moving_segment": int(segs_per_type["vessels_with_moving_segment"].get(raw_type, 0)),
                "moving_segments": int(segs_per_type["moving_segments"].get(raw_type, 0)),
            })  # fmt: skip
    pd.concat(logs).to_csv(paths.results / "cleaning_log.csv", index=False)
    pd.concat(seglogs).to_csv(paths.results / "segment_filter_log.csv", index=False)
    pd.DataFrame(label_rows).to_csv(paths.results / "label_summary.csv", index=False)
    pd.DataFrame(type_rows).sort_values(
        ["day", "vessels_after_cleaning"], ascending=[True, False]
    ).to_csv(paths.results / "declared_type_counts.csv", index=False)

    # Vessel split on the development day.
    dev = load_segments(paths, params["days"]["dev"])
    dev = dev[dev["label"].notna()]
    dev_vessels = dev.drop_duplicates("vessel_key")[["vessel_key", "label"]]
    split = split_vessels(dev_vessels, params["split"], int(params["seed"]))
    split.to_parquet(paths.processed / "split.parquet", index=False)

    sets = load_eval_sets(paths, params)
    rows = []
    for name, df in sets.items():
        for cls in class_map.classes:
            d = df[df["label"] == cls]
            rows.append({"eval_set": name, "class": cls,
                         "vessels": int(d["vessel_key"].nunique()), "segments": len(d)})  # fmt: skip
    pd.DataFrame(rows).to_csv(paths.results / "class_counts.csv", index=False)

    # Label consistency between days: a direct, partial look at label noise.
    cons = []
    for i, a in enumerate(days):
        for b in days[i + 1 :]:
            m = vessels_by_day[a].merge(vessels_by_day[b], on="vessel_key", suffixes=("_a", "_b"))
            both_raw = m[m["ship_type_raw_a"].notna() & m["ship_type_raw_b"].notna()]
            both_cls = m[m["label_a"].notna() & m["label_b"].notna()]
            one_missing = m[m["ship_type_raw_a"].isna() ^ m["ship_type_raw_b"].isna()]
            cons.append({
                "day_a": a, "day_b": b, "vessels_on_both_days": len(m),
                "declared_on_both": len(both_raw),
                "declared_type_differs": int((both_raw["ship_type_raw_a"] != both_raw["ship_type_raw_b"]).sum()),
                "declared_on_one_day_only": len(one_missing),
                "study_class_on_both": len(both_cls),
                "study_class_differs": int((both_cls["label_a"] != both_cls["label_b"]).sum()),
            })  # fmt: skip
    pd.DataFrame(cons).to_csv(paths.results / "label_consistency.csv", index=False)
    write_metadata(paths.results, "dataset", params, {"classes": list(class_map.classes)})


# --------------------------------------------------------------------------- cross-validation


def _xyg(df: pd.DataFrame, class_map: ClassMap, cols: list[str] | None = None) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:  # fmt: skip
    X = df[list(cols or FEATURES)]
    return X, encode(df["label"], class_map), df["vessel_key"].to_numpy()


def oof_predictions(
    name: str, hp: dict[str, Any] | None, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
    n_classes: int, params: dict[str, Any], grouped: bool, seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:  # fmt: skip
    """Out-of-fold predictions. Returns (predicted class, fold index, share of held-out
    segments whose vessel is also in the fitting part)."""
    k = int(params["cv_folds"])
    if grouped:
        folds = list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(X, y, groups))
    else:
        folds = list(StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y))
    pred = np.full(len(y), -1, dtype=np.int64)
    fold_of = np.full(len(y), -1, dtype=np.int64)
    overlap = 0
    for i, (tr, te) in enumerate(folds):
        if grouped:
            assert_group_disjoint(groups[tr], groups[te])
        overlap += int(np.isin(groups[te], groups[tr]).sum())
        model = fit_model(name, hp, X.iloc[tr], y[tr], n_classes, params)
        pred[te] = proba_full(model, X.iloc[te], n_classes).argmax(axis=1)
        fold_of[te] = i
    return pred, fold_of, overlap / len(y)


def stage_tune(paths: Paths, params: dict[str, Any], class_map: ClassMap) -> None:
    train = load_eval_sets(paths, params)["train"]
    X, y, g = _xyg(train, class_map)
    K, seed = len(class_map.classes), int(params["seed"])
    rows: list[dict[str, Any]] = []
    best: dict[str, Any] = {}
    for name in (*BASELINES, *MODELS):
        cands: list[dict[str, Any] | None] = (
            [None] if name in BASELINES else list(candidates(name, seed)))  # fmt: skip
        for ci, hp in enumerate(cands):
            t0 = time.time()
            pred, fold_of, _ = oof_predictions(name, hp, X, y, g, K, params, True, seed)
            f1 = [float(M.macro_f1(M.confusion(y[fold_of == f], pred[fold_of == f], K)))
                  for f in range(int(params["cv_folds"]))]  # fmt: skip
            ba = [float(M.balanced_accuracy(M.confusion(y[fold_of == f], pred[fold_of == f], K)))
                  for f in range(int(params["cv_folds"]))]  # fmt: skip
            rows.append({
                "model": name, "candidate": ci, "params": json.dumps(hp, sort_keys=True) if hp else "",
                "cv_macro_f1_mean": np.mean(f1), "cv_macro_f1_std": np.std(f1, ddof=1),
                "cv_balanced_accuracy_mean": np.mean(ba),
                "fold_macro_f1": json.dumps([round(v, 4) for v in f1]),
                "seconds": round(time.time() - t0, 1),
            })  # fmt: skip
            print(f"tune {name} #{ci}: {np.mean(f1):.4f}", flush=True)
    res = pd.DataFrame(rows)
    res["selected"] = False
    for name in MODELS:
        idx = int(res.loc[res["model"] == name, "cv_macro_f1_mean"].to_numpy().argmax())
        row_label = res.index[res["model"] == name][idx]
        res.loc[row_label, "selected"] = True
        best[name] = json.loads(str(res.loc[row_label, "params"]))
    res.loc[res["model"].isin(BASELINES), "selected"] = True
    res.to_csv(paths.results / "cv_results.csv", index=False)
    sel = res[res["selected"]].set_index("model")["cv_macro_f1_mean"]
    best_model = str(sel.loc[list(MODELS)].idxmax())
    (paths.results / "best_params.json").write_text(
        json.dumps({"best_model_by_cv": best_model, "params": best}, indent=2) + "\n",
        encoding="utf-8")  # fmt: skip
    write_metadata(paths.results, "tune", params,
                   {"train_vessels": int(len(np.unique(g))), "train_segments": int(len(y))})  # fmt: skip


def load_best(paths: Paths) -> tuple[str, dict[str, dict[str, Any]]]:
    d = json.loads((paths.results / "best_params.json").read_text(encoding="utf-8"))
    return d["best_model_by_cv"], d["params"]


def _ci_row(samples: np.ndarray) -> tuple[float, float]:
    return M.percentile_ci(samples)


def stage_leakage(
    paths: Paths, params: dict[str, Any], class_map: ClassMap, repeats: int = 3
) -> None:
    """RQ2 part 1: the same models scored with random-segment CV and vessel-grouped CV."""
    train = load_eval_sets(paths, params)["train"]
    X, y, g = _xyg(train, class_map)
    K, seed = len(class_map.classes), int(params["seed"])
    _, best = load_best(paths)
    n_groups = len(np.unique(g))
    w = M.bootstrap_weights(n_groups, int(params["bootstrap_resamples"]), seed)
    rows = []
    for name in ("speed_rule", *MODELS):
        cms: dict[str, np.ndarray] = {}
        per_rep: dict[str, list[float]] = {"random_segments": [], "grouped_by_vessel": []}
        shares: dict[str, list[float]] = {"random_segments": [], "grouped_by_vessel": []}
        for scheme, grouped in (("random_segments", False), ("grouped_by_vessel", True)):
            total = np.zeros((n_groups, K, K), dtype=np.int64)
            for r in range(repeats):
                pred, _, share = oof_predictions(
                    name, best.get(name), X, y, g, K, params, grouped, seed + r
                )
                per_rep[scheme].append(float(M.macro_f1(M.confusion(y, pred, K))))
                shares[scheme].append(share)
                total += M.group_confusions(y, pred, g, K)
            cms[scheme] = total
            print(f"leakage {name} {scheme}: {np.mean(per_rep[scheme]):.4f}", flush=True)
        boot = {s: M.bootstrap_metric(cms[s], w, M.macro_f1) for s in cms}
        diff = boot["random_segments"] - boot["grouped_by_vessel"]
        for scheme in cms:
            lo, hi = _ci_row(boot[scheme])
            rows.append({
                "model": name, "scheme": scheme, "repeats": repeats,
                "macro_f1": float(M.macro_f1(cms[scheme].sum(axis=0))),
                "ci_low": lo, "ci_high": hi,
                "macro_f1_per_repeat": json.dumps([round(v, 4) for v in per_rep[scheme]]),
                "share_heldout_segments_with_vessel_in_fit": float(np.mean(shares[scheme])),
            })  # fmt: skip
        lo, hi = _ci_row(diff)
        rows.append({
            "model": name, "scheme": "difference_random_minus_grouped", "repeats": repeats,
            "macro_f1": float(M.macro_f1(cms["random_segments"].sum(axis=0))
                              - M.macro_f1(cms["grouped_by_vessel"].sum(axis=0))),
            "ci_low": lo, "ci_high": hi, "macro_f1_per_repeat": "",
            "share_heldout_segments_with_vessel_in_fit": np.nan,
        })  # fmt: skip
    pd.DataFrame(rows).to_csv(paths.results / "leakage_cv.csv", index=False)
    write_metadata(paths.results, "leakage", params, {"repeats": repeats})


def stage_ablation(paths: Paths, params: dict[str, Any], class_map: ClassMap) -> None:
    """RQ4 part 1: drop one feature group, or keep only one, under vessel-grouped CV."""
    train = load_eval_sets(paths, params)["train"]
    K, seed = len(class_map.classes), int(params["seed"])
    _, best = load_best(paths)
    configs: dict[str, list[str]] = {"all": list(FEATURES)}
    for grp in FEATURE_GROUPS:
        configs[f"without_{grp}"] = features_without([grp])
    for grp in FEATURE_GROUPS:
        configs[f"only_{grp}"] = features_of([grp])
    y, g = encode(train["label"], class_map), train["vessel_key"].to_numpy()
    w = M.bootstrap_weights(len(np.unique(g)), int(params["bootstrap_resamples"]), seed)
    rows = []
    for name in MODELS:
        boots: dict[str, np.ndarray] = {}
        point: dict[str, float] = {}
        for cfg, cols in configs.items():
            pred, _, _ = oof_predictions(name, best[name], train[cols], y, g, K, params, True, seed)
            gc = M.group_confusions(y, pred, g, K)
            boots[cfg] = M.bootstrap_metric(gc, w, M.macro_f1)
            point[cfg] = float(M.macro_f1(gc.sum(axis=0)))
            print(f"ablation {name} {cfg}: {point[cfg]:.4f}", flush=True)
        for cfg, cols in configs.items():
            lo, hi = _ci_row(boots[cfg])
            dlo, dhi = _ci_row(boots[cfg] - boots["all"])
            rows.append({
                "model": name, "config": cfg, "n_features": len(cols),
                "cv_macro_f1": point[cfg], "ci_low": lo, "ci_high": hi,
                "diff_vs_all": point[cfg] - point["all"], "diff_ci_low": dlo, "diff_ci_high": dhi,
            })  # fmt: skip
    pd.DataFrame(rows).to_csv(paths.results / "ablation.csv", index=False)
    write_metadata(paths.results, "ablation", params)


# --------------------------------------------------------------------------- final


def _permutation_importance(
    model: Any, X: pd.DataFrame, y: np.ndarray, K: int, repeats: int, seed: int
) -> list[dict[str, Any]]:
    """Grouped permutation importance: all columns of a group are shuffled together."""
    base = float(M.macro_f1(M.confusion(y, proba_full(model, X, K).argmax(axis=1), K)))
    rng = np.random.default_rng(seed)
    rows = []
    for grp, cols in FEATURE_GROUPS.items():
        drops = []
        for _ in range(repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[list(cols)] = X[list(cols)].to_numpy()[perm]
            f1 = float(M.macro_f1(M.confusion(y, proba_full(model, Xp, K).argmax(axis=1), K)))
            drops.append(base - f1)
        d = np.asarray(drops)
        rows.append({
            "group": grp, "n_features": len(cols), "val_macro_f1": base,
            "mean_drop": float(d.mean()), "std_drop": float(d.std(ddof=1)),
            "p2_5": float(np.percentile(d, 2.5)), "p97_5": float(np.percentile(d, 97.5)),
            "repeats": repeats,
        })  # fmt: skip
    return rows


def _boot_ece(proba: np.ndarray, y: np.ndarray, groups: np.ndarray, n_bins: int,
              n_resamples: int, seed: int) -> tuple[float, float]:  # fmt: skip
    keys, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(keys))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_resamples):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(keys), len(keys))])
        vals.append(M.ece_top_label(proba[idx], y[idx], n_bins))
    return M.percentile_ci(np.asarray(vals))


def stage_final(paths: Paths, params: dict[str, Any], class_map: ClassMap, note: str = "") -> None:
    sets = load_eval_sets(paths, params)
    best_model, best = load_best(paths)
    classes, K, seed = class_map.classes, len(class_map.classes), int(params["seed"])
    B, nb = int(params["bootstrap_resamples"]), int(params["ece_bins"])
    Xtr, ytr, _ = _xyg(sets["train"], class_map)
    Xva, yva, _ = _xyg(sets["val"], class_map)

    # 1. Fit on the training vessels only.
    fitted: dict[str, Any] = {}
    for name in (*BASELINES, *MODELS):
        fitted[name] = fit_model(name, best.get(name), Xtr, ytr, K, params)
        print(f"fitted {name}", flush=True)

    # 2. Validation vessels: temperature per model, and grouped permutation importance.
    temps = {name: fit_temperature(proba_full(fitted[name], Xva, K), yva) for name in MODELS}
    perm_rows = []
    for name in MODELS:
        for r in _permutation_importance(
            fitted[name], Xva, yva, K, int(params["permutation_repeats"]), seed):  # fmt: skip
            perm_rows.append({"model": name, **r})
    pd.DataFrame(perm_rows).to_csv(paths.results / "permutation_importance.csv", index=False)

    # 3. The test sets are read from here on. Log the access first.
    cfg = config_hash(params, best, list(classes), class_map.raw_to_class)
    meta = run_metadata("final", params)
    log_path = paths.results / "test_access_log.csv"
    previous = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
    entry = pd.DataFrame([{
        "utc_time": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": meta["git_commit"], "git_dirty": meta["git_dirty"],
        "config_hash": cfg, "access_number": len(previous) + 1,
        "same_config_as_first_access": bool(previous.empty or previous["config_hash"].iloc[0] == cfg),
        "note": note,
    }])  # fmt: skip
    pd.concat([previous, entry]).to_csv(log_path, index=False)

    eval_names = ["test", *[n for n in sets if n.endswith(("_unseen", "_seen"))]]
    eval_sets = {n: sets[n] for n in eval_names}
    eval_sets["test_class_a_only"] = sets["test"][sets["test"]["transponder"] == "Class A"]
    met_rows, pc_rows, cm_rows, cal_rows, rel_rows, pair_rows, pred_frames = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    pairs = [("hist_gb", "logreg"), ("hist_gb", "random_forest"), ("random_forest", "logreg"),
             ("logreg", "speed_rule"), ("random_forest", "speed_rule"), ("hist_gb", "speed_rule")]  # fmt: skip
    for set_name, df in eval_sets.items():
        if len(df) == 0:
            continue
        X, y, g = _xyg(df, class_map)
        n_groups = len(np.unique(g))
        w = M.bootstrap_weights(n_groups, B, seed)
        seg_boot: dict[str, np.ndarray] = {}
        seg_point: dict[str, float] = {}
        for name in (*BASELINES, *MODELS):
            p_raw = proba_full(fitted[name], X, K)
            pred = p_raw.argmax(axis=1)
            cm = M.confusion(y, pred, K)
            gc = M.group_confusions(y, pred, g, K)
            # vessel level: one prediction per vessel from the mean log-probability
            vkeys, vp = M.aggregate_by_group(p_raw, g)
            vy = pd.Series(y).groupby(g).first().reindex(vkeys).to_numpy(dtype=np.int64)
            vgc = M.group_confusions(vy, vp.argmax(axis=1), vkeys, K)
            for level, gcm in (("segment", gc), ("vessel", vgc)):
                for metric, fn in M.METRICS.items():
                    boot = M.bootstrap_metric(gcm, w, fn)
                    if level == "segment" and metric == "macro_f1":
                        seg_boot[name] = boot
                        seg_point[name] = float(fn(gcm.sum(axis=0)))
                    lo, hi = _ci_row(boot)
                    met_rows.append({
                        "eval_set": set_name, "model": name, "level": level, "metric": metric,
                        "value": float(fn(gcm.sum(axis=0))), "ci_low": lo, "ci_high": hi,
                        "n_vessels": n_groups, "n_segments": len(y),
                    })  # fmt: skip
            prec, rec, f1, sup = M.per_class(cm)
            for i, cls in enumerate(classes):
                pc_rows.append({
                    "eval_set": set_name, "model": name, "class": cls, "precision": prec[i],
                    "recall": rec[i], "f1": f1[i], "support_segments": int(sup[i]),
                    "support_vessels": int(len(np.unique(g[y == i]))),
                })  # fmt: skip
                for j, pcls in enumerate(classes):
                    cm_rows.append({"eval_set": set_name, "model": name, "declared": cls,
                                    "predicted": pcls, "segments": int(cm[i, j])})  # fmt: skip
            if name in MODELS:
                p_cal = apply_temperature(p_raw, temps[name])
                for state, p in (("uncalibrated", p_raw), ("temperature_scaled", p_cal)):
                    lo, hi = _boot_ece(p, y, g, nb, min(B, 500), seed)
                    cal_rows.append({
                        "eval_set": set_name, "model": name, "state": state,
                        "temperature": 1.0 if state == "uncalibrated" else temps[name],
                        "ece": M.ece_top_label(p, y, nb), "ece_ci_low": lo, "ece_ci_high": hi,
                        "nll": M.nll(p, y), "brier": M.brier(p, y),
                        "mean_confidence": float(p.max(axis=1).mean()),
                        "accuracy": float((p.argmax(axis=1) == y).mean()),
                    })  # fmt: skip
                    for b, n, conf, acc in M.reliability_bins(p, y, nb):
                        rel_rows.append({"eval_set": set_name, "model": name, "state": state,
                                         "bin": b, "n": n, "mean_confidence": conf, "accuracy": acc})  # fmt: skip
                out = df[["day", "vessel_key", "trip_no", "win_no", "label", "transponder",
                          "t_start", "lat_mean", "lon_mean", *ERROR_STAT_COLUMNS]].copy()  # fmt: skip
                out["eval_set"], out["model"] = set_name, name
                out["predicted"] = [classes[i] for i in pred]
                out["confidence"] = p_cal.max(axis=1)
                pred_frames.append(out)
        for ma, mb in pairs:
            dd = seg_boot[ma] - seg_boot[mb]
            lo, hi = _ci_row(dd)
            pair_rows.append({
                "eval_set": set_name, "model_a": ma, "model_b": mb, "metric": "macro_f1",
                "level": "segment", "diff_a_minus_b": seg_point[ma] - seg_point[mb],
                "ci_low": lo, "ci_high": hi, "share_resamples_a_better": float((dd > 0).mean()),
            })  # fmt: skip
    pd.DataFrame(met_rows).to_csv(paths.results / "test_metrics.csv", index=False)
    pd.DataFrame(pc_rows).to_csv(paths.results / "per_class.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(paths.results / "confusion.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(paths.results / "calibration.csv", index=False)
    pd.DataFrame(rel_rows).to_csv(paths.results / "reliability_bins.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(paths.results / "paired_differences.csv", index=False)
    preds = pd.concat(pred_frames, ignore_index=True)
    preds.to_parquet(paths.processed / "predictions.parquet", index=False)

    # 4. Error analysis on the same-day test set for the model chosen by cross-validation.
    salt = get_salt(paths)
    te = preds[(preds["eval_set"] == "test") & (preds["model"] == best_model)].copy()
    te["vessel"] = [hashed_id(k, salt) for k in te["vessel_key"]]
    te["start_hour"] = pd.to_datetime(te["t_start"]).dt.hour
    te["area_lat"] = te["lat_mean"].round(0)
    te["area_lon"] = te["lon_mean"].round(0)
    wrong = te[te["predicted"] != te["label"]].sort_values("confidence", ascending=False)
    examples = wrong.groupby("label", sort=False).head(3).sort_values(
        ["label", "confidence"], ascending=[True, False])  # fmt: skip
    cols = ["vessel", "label", "predicted", "confidence", "start_hour", "area_lat", "area_lon",
            *ERROR_STAT_COLUMNS]  # fmt: skip
    examples[cols].rename(columns={"label": "declared"}).round(3).to_csv(
        paths.results / "error_examples.csv", index=False)  # fmt: skip
    # For the five largest confusions: medians of confused against correctly classified segments.
    pair_counts = wrong.groupby(["label", "predicted"]).size().sort_values(ascending=False).head(5)
    stat_rows = []
    for key, n in pair_counts.items():
        declared, predicted = str(key[0]), str(key[1])  # type: ignore[index]
        groups_ = {
            f"declared {declared}, predicted {predicted}": wrong[
                (wrong["label"] == declared) & (wrong["predicted"] == predicted)],
            f"declared {declared}, predicted {declared}": te[
                (te["label"] == declared) & (te["predicted"] == declared)],
            f"declared {predicted}, predicted {predicted}": te[
                (te["label"] == predicted) & (te["predicted"] == predicted)],
        }  # fmt: skip
        for desc, sub in groups_.items():
            row: dict[str, Any] = {
                "confusion": f"{declared} -> {predicted}", "confused_segments": int(n),
                "group": desc, "segments": len(sub), "vessels": int(sub["vessel_key"].nunique()),
            }  # fmt: skip
            for c in ERROR_STAT_COLUMNS:
                row[f"median_{c}"] = round(float(sub[c].median()), 3) if len(sub) else np.nan
            stat_rows.append(row)
    pd.DataFrame(stat_rows).to_csv(paths.results / "confusion_pair_stats.csv", index=False)

    meta.update({"best_model_by_cv": best_model, "temperatures": temps, "config_hash": cfg,
                 "best_params": best})  # fmt: skip
    (paths.results / "metadata_final.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8")  # fmt: skip
    print(f"final done; results in {paths.results.relative_to(ROOT)}", flush=True)
