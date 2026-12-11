"""Tests for film_recommendations.model_hillclimb."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from film_recommendations.model_hillclimb import (
    ModelRecipe,
    build_recipe_pipeline,
    enrich_film_features,
    evaluate_recipe,
    initialize_state,
    load_hillclimb_state,
    mutate_recipe,
    run_hillclimb_round,
    save_hillclimb_state,
)


@pytest.fixture
def tiny_embedding_features() -> pd.DataFrame:
    n = 12
    rng = np.random.default_rng(7)
    data = {
        "runtime": rng.uniform(80, 140, n),
        "popularity": rng.uniform(1, 10, n),
        "vote_average": rng.uniform(5, 8, n),
        "vote_count": rng.integers(100, 1000, n),
        "log_budget": rng.uniform(10, 15, n),
        "log_revenue": rng.uniform(12, 17, n),
        "log_vote_count": rng.uniform(4, 7, n),
        "genres_count": rng.integers(1, 4, n),
        "countries_count": rng.integers(1, 3, n),
        "release_year_tmdb": [1985.0, 1999.0, 2015.0] * 4,
        "original_language": ["en"] * n,
        "overview": ["neo noir drama"] * n,
        "keywords": ["city night"] * n,
        "people_text": ["Director A|Actor B"] * n,
        "genres": ["Drama|Crime"] * n,
        "production_countries": ["US"] * n,
        "merged_text": ["neo noir drama city night Director A"] * n,
    }
    for i in range(384):
        data[f"emb_{i}"] = rng.normal(size=n)
    return pd.DataFrame(data)


class TestEnrichFilmFeatures:
    def test_adds_era_columns(self, tiny_embedding_features: pd.DataFrame) -> None:
        recipe = ModelRecipe(use_film_era=True, use_years_since_1970=True)
        out = enrich_film_features(tiny_embedding_features, recipe)
        assert "film_era" in out.columns
        assert "years_since_1970" in out.columns


class TestRecipePipelines:
    @pytest.mark.parametrize(
        "family",
        ["ridge_metadata", "ridge_tfidf", "ridge_emb", "ridge_hybrid", "hgb_hybrid"],
    )
    def test_build_and_evaluate(self, tiny_embedding_features: pd.DataFrame, family: str) -> None:
        y = pd.Series(np.linspace(3.0, 4.5, len(tiny_embedding_features)))
        recipe = ModelRecipe(family=family)  # type: ignore[arg-type]
        pipe = build_recipe_pipeline(recipe)
        enriched = enrich_film_features(tiny_embedding_features, recipe)
        pipe.fit(enriched, y)
        metrics = evaluate_recipe(tiny_embedding_features, y, recipe, n_splits=3)
        assert metrics["mae"] >= 0.0


class TestSearchLoop:
    def test_mutate_stays_valid(self) -> None:
        base = ModelRecipe()
        rng = np.random.default_rng(0)
        child = mutate_recipe(base, rng)
        assert child.family in {
            "ridge_metadata",
            "ridge_tfidf",
            "ridge_emb",
            "ridge_hybrid",
            "hgb_hybrid",
        }

    def test_state_round_trip(self, tiny_embedding_features: pd.DataFrame, tmp_path: Path) -> None:
        y = pd.Series(np.linspace(3.0, 4.5, len(tiny_embedding_features)))
        state = initialize_state(tiny_embedding_features, y, seed=ModelRecipe(family="ridge_metadata"))
        path = tmp_path / "state.json"
        save_hillclimb_state(state, path)
        loaded = load_hillclimb_state(path)
        assert loaded is not None
        assert loaded.champion_mae == state.champion_mae
        assert json.loads(path.read_text())["champion"]["family"] == "ridge_metadata"

    def test_hillclimb_round_runs(self, tiny_embedding_features: pd.DataFrame) -> None:
        y = pd.Series(np.linspace(3.0, 4.5, len(tiny_embedding_features)))
        state = initialize_state(tiny_embedding_features, y, seed=ModelRecipe(family="ridge_metadata"))
        start_round = state.round
        next_state = run_hillclimb_round(state, tiny_embedding_features, y, trials=2)
        assert next_state.round == start_round + 1
        assert next_state.trials >= state.trials
