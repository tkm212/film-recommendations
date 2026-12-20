"""Random picks among unseen films the fitted model scores above a threshold."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .constants import RATING_CLIP_MAX, RATING_CLIP_MIN, TARGET_COLUMN
from .embeddings import add_merged_text
from .ml_fitting import create_transformed_features

logger = logging.getLogger(__name__)

DEFAULT_PICK_COUNT = 10
DEFAULT_PICK_THRESHOLD = 4.0


def predict_feature_frame(
    features_df: pd.DataFrame,
    embedding_cache: Path,
    model_path: Path,
) -> np.ndarray | None:
    """Score every row with the saved pipeline.

    Embeddings must already be cached at the same length as ``features_df``.
    Returns clipped predictions in row order, or None when the model or cache is missing.
    """
    if not model_path.exists():
        logger.warning("No saved model at %s; skipping catalog scores", model_path)
        return None
    if not embedding_cache.exists():
        logger.warning("No embedding cache at %s; skipping catalog scores", embedding_cache)
        return None

    frame = features_df.copy()
    if TARGET_COLUMN not in frame.columns:
        frame[TARGET_COLUMN] = np.nan

    embeddings = pd.read_csv(embedding_cache)
    if len(embeddings) != len(frame):
        logger.warning(
            "Embedding cache has %d rows but the catalog has %d; not scoring unseen films",
            len(embeddings),
            len(frame),
        )
        return None

    transformed, _y = create_transformed_features(frame)
    transformed = pd.concat(
        [transformed.reset_index(drop=True), embeddings.reset_index(drop=True)],
        axis=1,
    )
    transformed = add_merged_text(transformed)
    model_input = transformed.drop(columns=[TARGET_COLUMN])

    pipe = joblib.load(model_path)
    raw = pipe.predict(model_input)
    return np.clip(raw, RATING_CLIP_MIN, RATING_CLIP_MAX)


def fill_unseen_predictions(
    universe_df: pd.DataFrame,
    embedding_cache: Path,
    model_path: Path,
) -> pd.DataFrame:
    """Write model predictions onto rows that are not in the personal library."""
    out = universe_df.copy()
    if "pred" not in out.columns:
        out["pred"] = np.nan
    scored = predict_feature_frame(out, embedding_cache, model_path)
    if scored is None:
        return out
    unseen = ~out["in_library"].fillna(False).astype(bool) if "in_library" in out.columns else out["pred"].isna()
    out.loc[unseen, "pred"] = scored[unseen.to_numpy()]
    n_high = int(((out.loc[unseen, "pred"]) > DEFAULT_PICK_THRESHOLD).sum())
    logger.info(
        "Scored %d unseen films; %d predicted above %.1f",
        int(unseen.sum()),
        n_high,
        DEFAULT_PICK_THRESHOLD,
    )
    return out


def high_pick_pool(films_df: pd.DataFrame, threshold: float = DEFAULT_PICK_THRESHOLD) -> pd.DataFrame:
    """Unseen films whose predicted rating is strictly above ``threshold``."""
    frame = films_df
    if "in_library" in frame.columns:
        frame = frame.loc[~frame["in_library"].fillna(False).astype(bool)]
    scores = pd.to_numeric(frame.get("pred"), errors="coerce")
    return frame.loc[scores > threshold]


def sample_high_picks(
    films_df: pd.DataFrame,
    *,
    n: int = DEFAULT_PICK_COUNT,
    threshold: float = DEFAULT_PICK_THRESHOLD,
    seed: int | None = None,
) -> pd.DataFrame:
    """Draw ``n`` films at random from the above-threshold unseen pool."""
    pool = high_pick_pool(films_df, threshold)
    if pool.empty or n <= 0:
        return pool.iloc[0:0]
    rng = np.random.default_rng(seed)
    k = min(int(n), len(pool))
    chosen = rng.choice(len(pool), size=k, replace=False)
    return pool.iloc[chosen].reset_index(drop=True)
