"""Tests for stochastic high-rating picks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from film_recommendations.film_picks import high_pick_pool, sample_high_picks


def _catalog() -> pd.DataFrame:
    n = 30
    return pd.DataFrame({
        "Name": [f"Film {i}" for i in range(n)],
        "Year": [2000 + (i % 5) for i in range(n)],
        "in_library": [i < 8 for i in range(n)],
        "pred": np.where(np.arange(n) % 2 == 0, 4.4, 3.2),
        "genres": ["Drama"] * n,
    })


class TestHighPicks:
    def test_pool_is_unseen_and_above_four(self) -> None:
        pool = high_pick_pool(_catalog(), threshold=4.0)
        assert not pool.empty
        assert (~pool["in_library"]).all()
        assert (pool["pred"] > 4).all()

    def test_sample_size_and_exclusion(self) -> None:
        picks = sample_high_picks(_catalog(), n=10, seed=1)
        assert len(picks) == 10
        assert (~picks["in_library"]).all()
        assert (picks["pred"] > 4).all()

    def test_seeds_change_the_draw(self) -> None:
        a = sample_high_picks(_catalog(), n=10, seed=1)["Name"].tolist()
        b = sample_high_picks(_catalog(), n=10, seed=2)["Name"].tolist()
        assert a != b

    def test_same_seed_is_stable(self) -> None:
        a = sample_high_picks(_catalog(), n=10, seed=7)["Name"].tolist()
        b = sample_high_picks(_catalog(), n=10, seed=7)["Name"].tolist()
        assert a == b

    def test_short_pool_returns_all(self) -> None:
        films = _catalog().iloc[:10]
        picks = sample_high_picks(films, n=10, seed=0)
        assert len(picks) == len(high_pick_pool(films))
        assert len(picks) < 10
