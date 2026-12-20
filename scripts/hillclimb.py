"""Self-improving model search loop (features + estimators).

Examples:

    uv run python scripts/hillclimb.py --rounds 5
    uv run python scripts/hillclimb.py --loop --sleep-seconds 300
    uv run python scripts/hillclimb.py --rounds 1 --apply-best
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from film_recommendations.constants import EMBEDDING_CACHE_FILE, TARGET_COLUMN  # noqa: E402
from film_recommendations.embeddings import add_merged_text, attach_embeddings, embedding_column_names  # noqa: E402
from film_recommendations.ml_fitting import create_transformed_features, evaluate_rating_predictions  # noqa: E402
from film_recommendations.model_comparison import cross_validate_model  # noqa: E402
from film_recommendations.model_hillclimb import (  # noqa: E402
    DEFAULT_HISTORY_FILE,
    DEFAULT_STATE_FILE,
    build_recipe_pipeline,
    enrich_film_features,
    initialize_state,
    load_hillclimb_state,
    run_hillclimb_round,
    save_hillclimb_state,
)

FEATURES_FILE = REPO_ROOT / "outputs" / "ratings_with_tmdb_features.csv"
EMBEDDING_CACHE = REPO_ROOT / "outputs" / EMBEDDING_CACHE_FILE
MODEL_FILE = REPO_ROOT / "models" / "letterboxd_tmdb_rating_model.joblib"
FILMS_FILE = REPO_ROOT / "outputs" / "films_with_predictions.csv"
SELECTED_MODEL_FILE = REPO_ROOT / "outputs" / "selected_model.txt"
COMPARISON_NOTE_FILE = REPO_ROOT / "outputs" / "model_hillclimb_champion.txt"

logger = logging.getLogger(__name__)


def load_training_matrix() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Rated films with embeddings and merged text for search."""
    if not FEATURES_FILE.exists():
        msg = f"Missing {FEATURES_FILE}; run uv run python scripts/main.py --ingest (or --train) first."
        raise FileNotFoundError(msg)

    raw = pd.read_csv(FEATURES_FILE, parse_dates=["Date"])
    features_df, y = create_transformed_features(raw)
    features_df = attach_embeddings(features_df, EMBEDDING_CACHE)
    features_df = add_merged_text(features_df)
    X = features_df.drop(columns=[TARGET_COLUMN])
    return features_df, y, X


def apply_champion(state_path: Path = DEFAULT_STATE_FILE) -> None:
    """Fit the hillclimb champion on all data and refresh dashboard artifacts."""
    state = load_hillclimb_state(state_path)
    if state is None:
        msg = f"No hillclimb state at {state_path}; run at least one round first."
        raise FileNotFoundError(msg)

    _features_df, y, X = load_training_matrix()
    recipe = state.champion
    label = f"Hillclimb: {recipe.label()} (MAE {state.champion_mae:.3f})"
    enriched = enrich_film_features(X, recipe)
    pipe = build_recipe_pipeline(recipe)
    oof = cross_validate_model(pipe, enriched, y)
    pipe.fit(enriched, y)

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_FILE)
    SELECTED_MODEL_FILE.write_text(label, encoding="utf-8")
    COMPARISON_NOTE_FILE.write_text(label, encoding="utf-8")

    drop_cols = [c for c in embedding_column_names() if c in X.columns]
    films = X.drop(columns=[*(drop_cols or []), "merged_text"], errors="ignore").assign(
        Rating=y,
        pred=oof,
        err=oof - y,
    )
    if "merged_text" in films.columns:
        films = films.drop(columns=["merged_text"])
    films.to_csv(FILMS_FILE, index=False)
    results = evaluate_rating_predictions(y, oof, films)
    logger.info("Applied champion %s", label)
    logger.info("Exact match rate: %.1f%%", results["exact_match_rate"] * 100)
    logger.info("Saved model to %s and predictions to %s", MODEL_FILE, FILMS_FILE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hillclimb rating-model recipes.")
    parser.add_argument("--rounds", type=int, default=1, help="Search rounds per invocation (default: 1).")
    parser.add_argument("--trials", type=int, default=4, help="Candidates per round (default: 4).")
    parser.add_argument("--loop", action="store_true", help="Run forever with sleep between rounds.")
    parser.add_argument("--sleep-seconds", type=int, default=300, help="Pause between loop rounds (default: 300).")
    parser.add_argument("--state-file", type=Path, default=DEFAULT_STATE_FILE, help="Champion JSON path.")
    parser.add_argument("--history-file", type=Path, default=DEFAULT_HISTORY_FILE, help="Trial log CSV.")
    parser.add_argument("--apply-best", action="store_true", help="After search, fit champion and save artifacts.")
    parser.add_argument("--reset", action="store_true", help="Discard saved state and re-seed from default recipe.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    _, y, X = load_training_matrix()

    if args.reset and args.state_file.exists():
        args.state_file.unlink()
        logger.info("Cleared hillclimb state")

    state = load_hillclimb_state(args.state_file)
    if state is None:
        logger.info("Seeding hillclimb champion")
        state = initialize_state(X, y)

    def _log_round() -> None:
        logger.info(
            "Round %d | champion MAE=%.4f | %s | trials=%d improvements=%d stagnation=%d",
            state.round,
            state.champion_mae,
            state.champion.label(),
            state.trials,
            state.improvements,
            state.stagnation,
        )

    if args.loop:
        while True:
            state = run_hillclimb_round(state, X, y, trials=args.trials)
            save_hillclimb_state(state, args.state_file)
            _log_round()
            time.sleep(args.sleep_seconds)
    else:
        for _ in range(args.rounds):
            state = run_hillclimb_round(state, X, y, trials=args.trials)
            save_hillclimb_state(state, args.state_file)
            _log_round()

    if args.apply_best:
        apply_champion(args.state_file)


if __name__ == "__main__":
    main()
