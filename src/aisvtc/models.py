"""Baselines, models and their fixed hyperparameter candidates."""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASELINES: tuple[str, ...] = ("majority", "stratified_random", "speed_rule")
MODELS: tuple[str, ...] = ("logreg", "random_forest", "hist_gb")
SPEED_RULE_FEATURE = "sog_median"

MODEL_LABELS: dict[str, str] = {
    "majority": "Majority class",
    "stratified_random": "Stratified random",
    "speed_rule": "Speed rule (tree on median speed)",
    "logreg": "Logistic regression",
    "random_forest": "Random forest",
    "hist_gb": "Gradient boosting (HistGB)",
}


def candidates(name: str, seed: int) -> list[dict[str, Any]]:
    """The hyperparameter settings tried for a model. Fixed lists, same on every run."""
    if name == "logreg":
        return list(
            ParameterGrid({"C": [0.01, 0.1, 1.0, 10.0, 100.0], "class_weight": [None, "balanced"]})
        )
    if name == "random_forest":
        return list(
            ParameterGrid(
                {
                    "max_features": ["sqrt", 0.5],
                    "min_samples_leaf": [1, 5, 20],
                    "class_weight": [None, "balanced_subsample"],
                }
            )
        )
    if name == "hist_gb":
        grid = {
            "learning_rate": [0.05, 0.1],
            "max_iter": [200, 400],
            "max_leaf_nodes": [7, 15, 31],
            "min_samples_leaf": [10, 30],
            "l2_regularization": [0.0, 1.0],
            "class_weight": [None, "balanced"],
        }
        return list(ParameterSampler(grid, n_iter=12, random_state=seed))
    raise ValueError(f"no candidates for {name}")


def make_model(
    name: str, params: dict[str, Any] | None, n_classes: int, seed: int, n_jobs: int = 2
) -> Pipeline:
    """Build an unfitted pipeline. Input is a DataFrame of movement features."""
    p = dict(params or {})
    if name == "majority":
        return Pipeline([("clf", DummyClassifier(strategy="most_frequent"))])
    if name == "stratified_random":
        return Pipeline([("clf", DummyClassifier(strategy="stratified", random_state=seed))])
    if name == "speed_rule":
        pick = ColumnTransformer(
            [("speed", SimpleImputer(strategy="median"), [SPEED_RULE_FEATURE])]
        )
        tree = DecisionTreeClassifier(max_leaf_nodes=n_classes, random_state=seed)
        return Pipeline([("pick", pick), ("clf", tree)])
    if name == "logreg":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=3000, random_state=seed, **p)),
            ]
        )
    if name == "random_forest":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(n_estimators=300, n_jobs=n_jobs, random_state=seed, **p),
                ),
            ]
        )
    if name == "hist_gb":
        clf = HistGradientBoostingClassifier(early_stopping=False, random_state=seed, **p)
        return Pipeline([("clf", clf)])
    raise ValueError(f"unknown model {name}")
