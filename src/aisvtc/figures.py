"""All figures, drawn from the CSV files in the results folder."""

from __future__ import annotations

import json
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from aisvtc.config import ClassMap, Paths  # noqa: E402
from aisvtc.models import BASELINES, MODEL_LABELS, MODELS  # noqa: E402

# Colour-blind-safe categorical colours, always used in this order.
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
GREY = "#6b7280"


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "font.size": 9.5, "axes.titlesize": 10.5,
        "axes.labelsize": 9.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e5e7eb", "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False, "font.family": "DejaVu Sans",
        "figure.constrained_layout.use": True,
    })  # fmt: skip


def _save(fig: Any, paths: Paths, name: str) -> None:
    fig.savefig(paths.figures / name)
    plt.close(fig)


def set_label(name: str) -> str:
    fixed = {"train": "Train", "val": "Validation", "test": "Test, same day, new vessels",
             "test_class_a_only": "Test, Class A only"}  # fmt: skip
    if name in fixed:
        return fixed[name]
    day, kind = name.rsplit("_", 1)
    return f"{day}, {'new' if kind == 'unseen' else 'training'} vessels"


def cls_label(c: str) -> str:
    return c.replace("_", " / ") if c in ("tug_towing", "pleasure_sailing") else c


def fig_class_counts(paths: Paths, classes: tuple[str, ...]) -> None:
    df = pd.read_csv(paths.results / "class_counts.csv")
    sets = [s for s in df["eval_set"].unique() if not s.endswith("_seen")]
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    width = 0.8 / len(sets)
    x = np.arange(len(classes))
    for i, s in enumerate(sets):
        d = df[df["eval_set"] == s].set_index("class").loc[list(classes)]
        ax.bar(x + i * width - 0.4 + width / 2, d["vessels"], width, color=PALETTE[i],
               label=set_label(s))  # fmt: skip
    ax.set_xticks(x, [cls_label(c) for c in classes])
    ax.set_ylabel("Vessels with at least one moving segment")
    ax.set_title("Vessels per declared class and evaluation set")
    ax.grid(axis="x", visible=False)
    ax.legend(ncols=2, fontsize=8.5)
    _save(fig, paths, "class_counts.png")


def _dot_ci(ax: Any, y: float, row: Any, color: str, label: str | None = None, marker: str = "o") -> None:  # fmt: skip
    ax.errorbar(row["value"], y, xerr=[[row["value"] - row["ci_low"]], [row["ci_high"] - row["value"]]],
                fmt=marker, color=color, markersize=5.5, capsize=3, linewidth=1.4, label=label)  # fmt: skip


def fig_model_comparison(paths: Paths) -> None:
    df = pd.read_csv(paths.results / "test_metrics.csv")
    df = df[(df["level"] == "segment") & (df["metric"] == "macro_f1")]
    sets = ["test", *[s for s in df["eval_set"].unique() if s.endswith("_unseen")]]
    order = [*BASELINES, *MODELS]
    fig, axes = plt.subplots(
        1, len(sets), figsize=(3.3 * len(sets) + 1.6, 3.3), sharey=True, sharex=True
    )
    for ax, s in zip(np.atleast_1d(axes), sets, strict=True):
        d = df[df["eval_set"] == s].set_index("model")
        for i, m in enumerate(order):
            if m not in d.index:
                continue
            base = m in BASELINES
            first = (i == 0) or (i == len(BASELINES))
            _dot_ci(ax, len(order) - 1 - i, d.loc[m], GREY if base else PALETTE[0],
                    ("Baseline" if base else "Model") if first else None, "s" if base else "o")  # fmt: skip
        n = int(d["n_vessels"].iloc[0])
        ax.set_title(f"{set_label(s)}\n({n} vessels)", fontsize=9.5)
        ax.set_yticks(range(len(order)), [MODEL_LABELS[m] for m in reversed(order)])
        ax.set_xlim(0, 1.03)
        ax.set_xlabel("Macro-F1 (segments)")
        ax.grid(axis="y", visible=False)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, fontsize=8.5)
    fig.suptitle("Macro-F1 with 95% vessel-bootstrap intervals", fontsize=10.5)
    _save(fig, paths, "model_comparison.png")


def fig_generalisation(paths: Paths) -> None:
    df = pd.read_csv(paths.results / "test_metrics.csv")
    df = df[(df["level"] == "segment") & (df["metric"] == "macro_f1") & df["model"].isin(MODELS)]
    sets = [s for s in df["eval_set"].unique() if s != "test_class_a_only"]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    off = np.linspace(-0.3, 0.3, len(sets))
    for j, s in enumerate(sets):
        d = df[df["eval_set"] == s].set_index("model")
        for i, m in enumerate(MODELS):
            _dot_ci(ax, len(MODELS) - 1 - i - off[j], d.loc[m], PALETTE[j],
                    set_label(s) if i == 0 else None)  # fmt: skip
    ax.set_yticks(range(len(MODELS)), [MODEL_LABELS[m] for m in reversed(MODELS)])
    ax.set_xlabel("Macro-F1 (segments), 95% vessel-bootstrap interval")
    ax.set_title("Same model, different test sets")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8.5)
    _save(fig, paths, "generalisation.png")


def fig_leakage(paths: Paths) -> None:
    df = pd.read_csv(paths.results / "leakage_cv.csv")
    models = list(df["model"].unique())
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    schemes = [("random_segments", "Random split of segments", PALETTE[1], 0.14),
               ("grouped_by_vessel", "Split grouped by vessel", PALETTE[0], -0.14)]  # fmt: skip
    for scheme, label, color, dy in schemes:
        d = df[df["scheme"] == scheme].set_index("model")
        for i, m in enumerate(models):
            r = d.loc[m]
            ax.errorbar(r["macro_f1"], len(models) - 1 - i + dy,
                        xerr=[[r["macro_f1"] - r["ci_low"]], [r["ci_high"] - r["macro_f1"]]],
                        fmt="o", color=color, markersize=5.5, capsize=3, linewidth=1.4,
                        label=label if i == 0 else None)  # fmt: skip
    ax.set_yticks(range(len(models)), [MODEL_LABELS[m] for m in reversed(models)])
    ax.set_xlabel("Cross-validated macro-F1 on the training vessels")
    ax.set_title("Same data and models, two ways to split")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8.5)
    _save(fig, paths, "leakage_cv.png")


def fig_confusion(paths: Paths, classes: tuple[str, ...], best: str) -> None:
    df = pd.read_csv(paths.results / "confusion.csv")
    df = df[df["model"] == best]
    sets = ["test", *[s for s in df["eval_set"].unique() if s.endswith("_unseen")]][:2]
    fig, axes = plt.subplots(1, len(sets), figsize=(5.4 * len(sets), 4.9))
    labels = [cls_label(c) for c in classes]
    for ax, s in zip(np.atleast_1d(axes), sets, strict=True):
        cm = (df[df["eval_set"] == s].pivot(index="declared", columns="predicted", values="segments")
              .loc[list(classes), list(classes)].to_numpy(dtype=float))  # fmt: skip
        share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=8,
                        color="white" if share[i, j] > 0.55 else "#111827")  # fmt: skip
        ax.set_xticks(range(len(classes)), labels, rotation=40, ha="right")
        ax.set_yticks(range(len(classes)), labels)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Declared class")
        ax.set_title(f"{set_label(s)}", fontsize=10)
        ax.grid(visible=False)
    fig.colorbar(im, ax=axes, shrink=0.7, label="Share of the declared class (row)")
    fig.suptitle(f"{MODEL_LABELS[best]}: segments per declared and predicted class", fontsize=10.5)
    _save(fig, paths, "confusion.png")


def fig_reliability(paths: Paths) -> None:
    df = pd.read_csv(paths.results / "reliability_bins.csv")
    cal = pd.read_csv(paths.results / "calibration.csv")
    df, cal = df[df["eval_set"] == "test"], cal[cal["eval_set"] == "test"]
    fig, axes = plt.subplots(1, len(MODELS), figsize=(3.4 * len(MODELS), 4.2), sharey=True)
    states = [("uncalibrated", "As trained", PALETTE[1]),
              ("temperature_scaled", "Temperature scaled", PALETTE[0])]  # fmt: skip
    for ax, m in zip(axes, MODELS, strict=True):
        ax.plot(
            [0, 1], [0, 1], color=GREY, linestyle="--", linewidth=1, label="Perfect calibration"
        )
        notes = []
        for state, label, color in states:
            d = df[(df["model"] == m) & (df["state"] == state)]
            e = cal[(cal["model"] == m) & (cal["state"] == state)]["ece"].iloc[0]
            ax.plot(d["mean_confidence"], d["accuracy"], "o-", color=color, markersize=4,
                    linewidth=1.5, label=label)  # fmt: skip
            notes.append(f"ECE {label.lower()}: {e:.3f}")
        ax.text(0.03, 0.97, "\n".join(notes), transform=ax.transAxes, va="top", fontsize=8)
        ax.set_title(MODEL_LABELS[m], fontsize=10)
        ax.set_xlabel("Mean confidence in bin")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_aspect("equal")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=8.5)
    axes[0].set_ylabel("Share correct in bin")
    fig.suptitle("Reliability on the same-day test vessels (top predicted class)", fontsize=10.5)
    _save(fig, paths, "reliability.png")


def fig_permutation(paths: Paths) -> None:
    df = pd.read_csv(paths.results / "permutation_importance.csv")
    groups = list(df["group"].unique())
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    width = 0.8 / len(MODELS)
    x = np.arange(len(groups))
    for i, m in enumerate(MODELS):
        d = df[df["model"] == m].set_index("group").loc[groups]
        ax.bar(x + i * width - 0.4 + width / 2, d["mean_drop"], width, color=PALETTE[i],
               label=MODEL_LABELS[m],
               yerr=[d["mean_drop"] - d["p2_5"], d["p97_5"] - d["mean_drop"]],
               error_kw={"linewidth": 1, "capsize": 2, "ecolor": "#111827"})  # fmt: skip
    ax.axhline(0, color="#111827", linewidth=0.8)
    ax.set_xticks(x, [f"{g}\n({int(n)} features)" for g, n in
                      zip(groups, df.drop_duplicates("group")["n_features"], strict=True)])  # fmt: skip
    ax.set_ylabel("Drop in macro-F1 on validation vessels")
    ax.set_title(
        "Grouped permutation importance (bars: mean, lines: 2.5 to 97.5 percentile of repeats)"
    )
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8.5)
    _save(fig, paths, "permutation_importance.png")


def fig_ablation(paths: Paths, best: str) -> None:
    df = pd.read_csv(paths.results / "ablation.csv")
    df = df[(df["model"] == best) & (df["config"] != "all")]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.2))
    for ax, prefix, title, color in (
        (axes[0], "without_", "One group removed", PALETTE[1]),
        (axes[1], "only_", "One group alone", PALETTE[0]),
    ):
        d = df[df["config"].str.startswith(prefix)].iloc[::-1]
        y = np.arange(len(d))
        ax.errorbar(d["diff_vs_all"], y, xerr=[d["diff_vs_all"] - d["diff_ci_low"],
                                               d["diff_ci_high"] - d["diff_vs_all"]],
                    fmt="o", color=color, capsize=3, markersize=5.5, linewidth=1.4)  # fmt: skip
        ax.axvline(0, color="#111827", linewidth=0.8)
        ax.set_yticks(y, [c.removeprefix(prefix) for c in d["config"]])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Change in grouped-CV macro-F1")
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Feature-group ablation, {MODEL_LABELS[best]} (95% paired vessel-bootstrap interval)",
                 fontsize=10.5)  # fmt: skip
    _save(fig, paths, "ablation.png")


def fig_per_class(paths: Paths, classes: tuple[str, ...]) -> None:
    df = pd.read_csv(paths.results / "per_class.csv")
    df = df[df["eval_set"] == "test"]
    models = ["speed_rule", *MODELS]
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    width = 0.8 / len(models)
    x = np.arange(len(classes))
    for i, m in enumerate(models):
        d = df[df["model"] == m].set_index("class").loc[list(classes)]
        ax.bar(x + i * width - 0.4 + width / 2, d["f1"], width,
               color=GREY if m == "speed_rule" else PALETTE[i - 1], label=MODEL_LABELS[m])  # fmt: skip
    sup = df[df["model"] == models[0]].set_index("class").loc[list(classes)]
    ax.set_xticks(x, [f"{cls_label(c)}\n(n={int(v)} vessels)" for c, v in
                      zip(classes, sup["support_vessels"], strict=True)], fontsize=8.5)  # fmt: skip
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 (segments)")
    ax.set_title("Per-class F1 on the same-day test vessels")
    ax.grid(axis="x", visible=False)
    ax.legend(ncols=2, fontsize=8.5, loc="upper right")
    _save(fig, paths, "per_class_f1.png")


def make_all(paths: Paths, params: dict[str, Any], class_map: ClassMap) -> None:
    _style()
    paths.figures.mkdir(parents=True, exist_ok=True)
    best = json.loads((paths.results / "best_params.json").read_text(encoding="utf-8"))[
        "best_model_by_cv"
    ]
    fig_class_counts(paths, class_map.classes)
    fig_model_comparison(paths)
    fig_generalisation(paths)
    fig_leakage(paths)
    fig_confusion(paths, class_map.classes, best)
    fig_reliability(paths)
    fig_permutation(paths)
    fig_ablation(paths, best)
    fig_per_class(paths, class_map.classes)
    print(f"figures written to {paths.figures}")
