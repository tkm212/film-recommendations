"""Tests for taste_narrative."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from film_recommendations.taste_narrative import (
    build_narrative_context,
    clear_narrative_cache,
    generate_taste_narrative,
    narrative_cache_key,
)


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    clear_narrative_cache()


class TestNarrativeContext:
    def test_includes_clusters(self, sample_features_df: pd.DataFrame) -> None:
        df = sample_features_df.assign(
            Rating=4.0,
            pred=3.8,
            cluster=0,
            cluster_label="Cluster 1",
        )
        text = build_narrative_context(df, projection="pca", n_clusters=3)
        assert "Cluster 1" in text
        assert "Films in current filter" in text


class TestGenerateNarrative:
    def test_missing_api_key_returns_message(self, sample_features_df: pd.DataFrame) -> None:
        df = sample_features_df.assign(Rating=4.0, cluster=0, cluster_label="Cluster 1")
        with patch(
            "film_recommendations.taste_narrative.narrative_settings", return_value=(None, "gpt-4o-mini", "http://x")
        ):
            text, err = generate_taste_narrative(
                df, projection="pca", n_clusters=3, genres=None, languages=None, years=None, ratings=None
            )
        assert text == ""
        assert err is not None
        assert "OPENAI_API_KEY" in err

    def test_uses_cache(self, sample_features_df: pd.DataFrame) -> None:
        df = sample_features_df.assign(Rating=4.0, cluster=0, cluster_label="Cluster 1")
        mock_post = MagicMock()
        with (
            patch(
                "film_recommendations.taste_narrative.narrative_settings",
                return_value=("sk-test", "gpt-4o-mini", "http://x"),
            ),
            patch("film_recommendations.taste_narrative.requests.post", mock_post) as post,
        ):
            mock_response = MagicMock()
            mock_response.raise_for_status = MagicMock()
            mock_response.json.return_value = {"choices": [{"message": {"content": "You love cinema."}}]}
            post.return_value = mock_response

            first, err1 = generate_taste_narrative(
                df, projection="pca", n_clusters=3, genres=None, languages=None, years=None, ratings=None
            )
            second, err2 = generate_taste_narrative(
                df, projection="pca", n_clusters=3, genres=None, languages=None, years=None, ratings=None
            )
        assert err1 is None and err2 is None
        assert first == second == "You love cinema."
        assert post.call_count == 1

    def test_force_refresh_bypasses_cache(self, sample_features_df: pd.DataFrame) -> None:
        df = sample_features_df.assign(Rating=4.0, cluster=0, cluster_label="Cluster 1")
        with (
            patch(
                "film_recommendations.taste_narrative.narrative_settings",
                return_value=("sk-test", "gpt-4o-mini", "http://x"),
            ),
            patch("film_recommendations.taste_narrative.requests.post") as post,
        ):
            mock_response = MagicMock()
            mock_response.raise_for_status = MagicMock()
            mock_response.json.return_value = {"choices": [{"message": {"content": "Paragraph one."}}]}
            post.return_value = mock_response

            generate_taste_narrative(
                df, projection="pca", n_clusters=3, genres=None, languages=None, years=None, ratings=None
            )
            generate_taste_narrative(
                df,
                projection="pca",
                n_clusters=3,
                genres=None,
                languages=None,
                years=None,
                ratings=None,
                force_refresh=True,
            )
        assert post.call_count == 2


class TestCacheKey:
    def test_changes_with_filters(self) -> None:
        base = narrative_cache_key(
            n_clusters=6,
            projection="pca",
            genres=None,
            languages=None,
            years=[2000, 2020],
            ratings=[1.0, 5.0],
            film_count=10,
        )
        other = narrative_cache_key(
            n_clusters=6,
            projection="pca",
            genres=["Drama"],
            languages=None,
            years=[2000, 2020],
            ratings=[1.0, 5.0],
            film_count=10,
        )
        assert base != other
