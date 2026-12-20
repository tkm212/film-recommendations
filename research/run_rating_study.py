"""Controlled comparison of personal Letterboxd rating models.

Writes research/results.json. Does not change the production model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from film_recommendations.constants import (  # noqa: E402
    EMBEDDING_CACHE_FILE,
    RANDOM_STATE,
    RATING_CLIP_MAX,
    RATING_CLIP_MIN,
    TARGET_COLUMN,
)
from film_recommendations.embeddings import add_merged_text, attach_embeddings  # noqa: E402
from film_recommendations.ml_fitting import create_transformed_features  # noqa: E402
from film_recommendations.model_specs import MODEL_BUILDERS  # noqa: E402

FEATURES = REPO / "outputs" / "ratings_with_tmdb_features.csv"
CACHE = REPO / "outputs" / EMBEDDING_CACHE_FILE
OUT = REPO / "research" / "results.json"
SNAP = 0.5


def _clip(pred: np.ndarray) -> np.ndarray:
    return np.clip(pred, RATING_CLIP_MIN, RATING_CLIP_MAX)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    pred = _clip(y_pred)
    snapped = np.round(pred / SNAP) * SNAP
    spearman = spearmanr(y_true, pred).correlation
    return {
        "mae": float(mean_absolute_error(y_true, pred)),
        "rmse": float(root_mean_squared_error(y_true, pred)),
        "r2": float(r2_score(y_true, pred)),
        "spearman": float(spearman) if spearman is not None and np.isfinite(spearman) else float("nan"),
        "exact_match": float((snapped == y_true).mean()),
        "within_half": float((np.abs(snapped - y_true) <= SNAP).mean()),
    }


def fold_metrics(X: pd.DataFrame, y: pd.Series, predict_fn, n_splits: int) -> dict[str, Any]:
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    y_np = y.to_numpy(dtype=float)
    oof = np.zeros(len(y_np))
    per_fold = []
    for train_idx, test_idx in cv.split(X):
        pred = predict_fn(X.iloc[train_idx], y.iloc[train_idx], X.iloc[test_idx])
        oof[test_idx] = pred
        per_fold.append(metrics(y_np[test_idx], pred))
    overall: dict[str, Any] = dict(metrics(y_np, oof))
    mae_folds = [row["mae"] for row in per_fold]
    overall["mae_fold_mean"] = float(np.mean(mae_folds))
    overall["mae_fold_std"] = float(np.std(mae_folds, ddof=1)) if len(mae_folds) > 1 else 0.0
    overall["folds"] = per_fold
    return overall


def model_predict(builder):
    def _predict(X_train, y_train, X_test):
        pipe = builder()
        pipe.fit(X_train, y_train)
        return pipe.predict(X_test)

    return _predict


def mean_predict(X_train, y_train, X_test):
    return np.full(len(X_test), float(y_train.mean()))


def crowd_predict(X_train, y_train, X_test):
    # TMDB vote_average is on a 0-10 scale; Letterboxd ratings are 0.5-5.
    del X_train, y_train
    return X_test["vote_average"].to_numpy(dtype=float) / 2.0


def neutralize(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = frame.copy()
    for col in columns:
        out[col] = float(out[col].median())
    return out


HALF_LIVES_YEARS = (1.0, 2.0, 3.0, 5.0)
PREDECLARED_HALF_LIFE = 2.0


def recency_weights(dates: pd.Series, half_life_years: float) -> np.ndarray:
    """Exponential decay: weight halves every ``half_life_years`` before the newest training date."""
    age_years = (dates.max() - dates).dt.total_seconds().to_numpy() / (365.25 * 24 * 3600)
    return np.power(0.5, age_years / half_life_years)


def effective_sample_size(weights: np.ndarray) -> float:
    total = float(weights.sum())
    return float(total**2 / np.square(weights).sum())


def weighted_model_predict(builder, half_life_years: float):
    def _predict(X_train, y_train, dates_train, X_test):
        weights = recency_weights(dates_train, half_life_years)
        pipe = builder()
        pipe.fit(X_train, y_train, model__sample_weight=weights)
        return pipe.predict(X_test), weights

    return _predict


def weighted_mean_predict(half_life_years: float):
    def _predict(X_train, y_train, dates_train, X_test):
        del X_train
        weights = recency_weights(dates_train, half_life_years)
        value = float(np.average(y_train.to_numpy(dtype=float), weights=weights))
        return np.full(len(X_test), value), weights

    return _predict


def temporal_holdout_weighted(X, y, dates, predict_fn, test_size: float = 0.2) -> dict[str, Any]:
    order = np.argsort(dates.to_numpy())
    cut = int(len(order) * (1 - test_size))
    train_idx, test_idx = order[:cut], order[cut:]
    pred, weights = predict_fn(X.iloc[train_idx], y.iloc[train_idx], dates.iloc[train_idx], X.iloc[test_idx])
    result: dict[str, Any] = dict(metrics(y.iloc[test_idx].to_numpy(dtype=float), pred))
    result["n_train"] = len(train_idx)
    result["n_test"] = len(test_idx)
    result["n_eff"] = effective_sample_size(weights)
    result["test_start"] = str(pd.Timestamp(dates.iloc[test_idx].min()).date())
    result["test_end"] = str(pd.Timestamp(dates.iloc[test_idx].max()).date())
    result["weight_at_train_start"] = float(weights[np.argmin(dates.iloc[train_idx].to_numpy())])
    return result


def temporal_holdout(
    X: pd.DataFrame, y: pd.Series, dates: pd.Series, predict_fn, test_size: float = 0.2
) -> dict[str, Any]:
    order = np.argsort(dates.to_numpy())
    cut = int(len(order) * (1 - test_size))
    train_idx, test_idx = order[:cut], order[cut:]
    pred = predict_fn(X.iloc[train_idx], y.iloc[train_idx], X.iloc[test_idx])
    result: dict[str, Any] = dict(metrics(y.iloc[test_idx].to_numpy(dtype=float), pred))
    result["n_train"] = len(train_idx)
    result["n_test"] = len(test_idx)
    result["test_start"] = str(pd.Timestamp(dates.iloc[test_idx].min()).date())
    result["test_end"] = str(pd.Timestamp(dates.iloc[test_idx].max()).date())
    return result


def dataset_summary(raw: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    ratings = y.to_numpy(dtype=float)
    counts = pd.Series(ratings).value_counts().sort_index()
    return {
        "n": len(raw),
        "date_min": str(pd.Timestamp(raw["Date"].min()).date()),
        "date_max": str(pd.Timestamp(raw["Date"].max()).date()),
        "rating_mean": float(ratings.mean()),
        "rating_std": float(ratings.std(ddof=1)),
        "rating_min": float(ratings.min()),
        "rating_max": float(ratings.max()),
        "n_languages": int(raw["original_language"].nunique()),
        "top_language": str(raw["original_language"].mode().iloc[0]),
        "top_language_share": float((raw["original_language"] == raw["original_language"].mode().iloc[0]).mean()),
        "histogram": {str(k): int(v) for k, v in counts.items()},
    }


def main() -> None:
    raw = pd.read_csv(FEATURES, parse_dates=["Date"])
    features, y = create_transformed_features(raw)
    features = attach_embeddings(features, CACHE)
    features = add_merged_text(features)
    dates = features["Date"]
    X = features.drop(columns=[TARGET_COLUMN])
    summary = dataset_summary(raw, y)

    results: dict[str, Any] = {"dataset": summary, "cv": {}, "temporal": {}, "ablation": {}}

    predictors = {
        "Train-mean baseline": mean_predict,
        "TMDB vote average / 2": crowd_predict,
        **{name: model_predict(builder) for name, builder in MODEL_BUILDERS.items()},
    }

    for n_splits in (3, 5):
        key = f"{n_splits}fold"
        results["cv"][key] = {}
        for name, fn in predictors.items():
            print(f"CV {n_splits} {name}", flush=True)
            results["cv"][key][name] = fold_metrics(X, y, fn, n_splits)

    crowd_cols = ["vote_average", "popularity", "vote_count", "log_vote_count"]
    X_personal = neutralize(X, crowd_cols)
    personal_names = [
        "Ridge + TF-IDF (baseline)",
        "Gradient boosting + TF-IDF + embeddings",
    ]
    results["ablation"]["neutralized_columns"] = crowd_cols
    results["ablation"]["5fold"] = {}
    for name in personal_names:
        print(f"Ablation {name}", flush=True)
        fn = model_predict(MODEL_BUILDERS[name])
        results["ablation"]["5fold"][name] = fold_metrics(X_personal, y, fn, 5)

    for name, fn in predictors.items():
        print(f"Temporal {name}", flush=True)
        results["temporal"][name] = temporal_holdout(X, y, dates, fn)
    results["temporal_personal"] = {}
    for name in personal_names:
        fn = model_predict(MODEL_BUILDERS[name])
        results["temporal_personal"][name] = temporal_holdout(X_personal, y, dates, fn)

    discount_models = {
        "Weighted mean": None,
        "Ridge (metadata only)": MODEL_BUILDERS["Ridge (metadata only)"],
        "Ridge + TF-IDF (baseline)": MODEL_BUILDERS["Ridge + TF-IDF (baseline)"],
        "Gradient boosting + TF-IDF + embeddings": MODEL_BUILDERS["Gradient boosting + TF-IDF + embeddings"],
    }
    discount_temporal: dict[str, Any] = {}
    for half_life in HALF_LIVES_YEARS:
        bucket: dict[str, Any] = {}
        for name, builder in discount_models.items():
            print(f"Discount temporal h={half_life} {name}", flush=True)
            predict = (
                weighted_mean_predict(half_life) if builder is None else weighted_model_predict(builder, half_life)
            )
            bucket[name] = temporal_holdout_weighted(X, y, dates, predict)
        discount_temporal[str(half_life)] = bucket
    results["discount"] = {
        "half_lives_years": list(HALF_LIVES_YEARS),
        "predeclared_half_life_years": PREDECLARED_HALF_LIFE,
        "reference": "newest training diary date",
        "temporal": discount_temporal,
    }

    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
