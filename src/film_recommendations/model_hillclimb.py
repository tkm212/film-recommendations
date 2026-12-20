"""Self-improving search over rating-model recipes (features + estimator knobs)."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .constants import (
    CATEGORICAL_FEATURES,
    HGB_SVD_COMPONENTS,
    N_FOLDS,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    SPARSE_THRESHOLD,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
)
from .embeddings import embedding_column_names
from .ml_fitting import _identity, _split_on_pipe
from .model_comparison import cross_validate_model, evaluate_predictions
from .model_specs import AdaptiveTruncatedSVD, _embedding_branch

logger = logging.getLogger(__name__)

Family = Literal["ridge_metadata", "ridge_tfidf", "ridge_emb", "ridge_hybrid", "hgb_hybrid"]

FILM_ERA_COLUMN = "film_era"
RUNTIME_BUCKET_COLUMN = "runtime_bucket"

DEFAULT_STATE_FILE = Path("outputs/model_hillclimb_state.json")
DEFAULT_HISTORY_FILE = Path("outputs/model_hillclimb_history.csv")


def _years_since_1970_column() -> str:
    return "years_since_1970"


@dataclass(frozen=True)
class ModelRecipe:
    """Serializable hyperparameter and feature recipe for one candidate pipeline."""

    family: Family = "ridge_hybrid"
    ridge_alpha: float = 2.0
    emb_pca: int = 32
    tfidf_overview: int = 2500
    tfidf_keywords: int = 1500
    tfidf_people: int = 1500
    tfidf_genres: int = 800
    tfidf_countries: int = 400
    hgb_max_depth: int = 5
    hgb_learning_rate: float = 0.05
    hgb_max_iter: int = 500
    hgb_min_samples_leaf: int = 8
    hgb_svd_dim: int = HGB_SVD_COMPONENTS
    hgb_tfidf_max: int = 3000
    include_overview: bool = True
    include_keywords: bool = True
    include_people: bool = True
    include_genres: bool = True
    include_countries: bool = True
    use_film_era: bool = True
    use_years_since_1970: bool = True
    use_runtime_bucket: bool = False

    def label(self) -> str:
        bits = [self.family.replace("_", " ")]
        bits.append(f"alpha={self.ridge_alpha:g}" if "ridge" in self.family else "hgb")
        if self.family in {"ridge_emb", "ridge_hybrid", "hgb_hybrid"}:
            bits.append(f"emb_pca={self.emb_pca}")
        if self.use_film_era:
            bits.append("era")
        return " · ".join(bits)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelRecipe:
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in allowed}
        return cls(**filtered)


def _film_era(year: float) -> str:
    if year < 1930:
        return "silent_pre_1930"
    if year < 1960:
        return "classic_hollywood"
    if year < 1980:
        return "new_hollywood"
    if year < 2000:
        return "blockbuster_era"
    if year < 2010:
        return "digital_2000s"
    return "streaming_2010s"


def _runtime_bucket(minutes: float) -> str:
    if minutes < 85:
        return "short"
    if minutes < 110:
        return "standard"
    if minutes < 140:
        return "long"
    return "epic"


def enrich_film_features(X: pd.DataFrame, recipe: ModelRecipe) -> pd.DataFrame:
    """Derived film-culture columns toggled by the recipe."""
    out = X.copy()
    years = pd.to_numeric(out.get("release_year_tmdb"), errors="coerce").fillna(2000.0)
    if recipe.use_film_era:
        out[FILM_ERA_COLUMN] = years.map(_film_era)
    if recipe.use_years_since_1970:
        out[_years_since_1970_column()] = (years - 1970.0).clip(lower=0.0)
    if recipe.use_runtime_bucket:
        runtime = pd.to_numeric(out.get("runtime"), errors="coerce").fillna(100.0)
        out[RUNTIME_BUCKET_COLUMN] = runtime.map(_runtime_bucket)
    return out


def _numeric_columns(recipe: ModelRecipe) -> list[str]:
    cols = list(NUMERIC_FEATURES)
    if recipe.use_years_since_1970:
        cols.append(_years_since_1970_column())
    return cols


def _categorical_columns(recipe: ModelRecipe) -> list[str]:
    cols = list(CATEGORICAL_FEATURES)
    if recipe.use_film_era:
        cols.append(FILM_ERA_COLUMN)
    if recipe.use_runtime_bucket:
        cols.append(RUNTIME_BUCKET_COLUMN)
    return cols


def _pipe_tfidf(max_features: int) -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=max_features,
        tokenizer=_split_on_pipe,
        preprocessor=_identity,
        token_pattern=None,
    )


def _text_tfidf(max_features: int) -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=TFIDF_NGRAM_RANGE,
        min_df=TFIDF_MIN_DF,
    )


def _text_transformers(recipe: ModelRecipe) -> list[tuple[str, TfidfVectorizer, str]]:
    pairs: list[tuple[str, TfidfVectorizer, str]] = []
    if recipe.include_overview:
        pairs.append(("overview", _text_tfidf(recipe.tfidf_overview), "overview"))
    if recipe.include_keywords:
        pairs.append(("keywords", _text_tfidf(recipe.tfidf_keywords), "keywords"))
    if recipe.include_people:
        pairs.append(("people", _text_tfidf(recipe.tfidf_people), "people_text"))
    if recipe.include_genres:
        pairs.append(("genres", _pipe_tfidf(recipe.tfidf_genres), "genres"))
    if recipe.include_countries:
        pairs.append(("countries", _pipe_tfidf(recipe.tfidf_countries), "production_countries"))
    return pairs


def build_recipe_pipeline(recipe: ModelRecipe, emb_cols: list[str] | None = None) -> Pipeline:
    """Materialize a sklearn pipeline for a search recipe."""
    emb_cols = emb_cols or embedding_column_names()
    num_cols = _numeric_columns(recipe)
    cat_cols = _categorical_columns(recipe)

    if recipe.family == "ridge_metadata":
        preprocess = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_cols),
                ("lang", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ],
            remainder="drop",
            sparse_threshold=SPARSE_THRESHOLD,
        )
        model: Ridge | HistGradientBoostingRegressor = Ridge(alpha=recipe.ridge_alpha, random_state=RANDOM_STATE)
        return Pipeline([("preprocess", preprocess), ("model", model)])

    base: list[tuple[str, Any, list[str] | str]] = [
        ("num", Pipeline([("scale", StandardScaler(with_mean=False))]), num_cols),
        ("lang", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ]

    if recipe.family == "hgb_hybrid":
        transformers = [
            *base,
            ("emb", _embedding_branch(recipe.emb_pca), emb_cols),
            (
                "txt",
                Pipeline([
                    (
                        "tfidf",
                        TfidfVectorizer(
                            max_features=recipe.hgb_tfidf_max,
                            ngram_range=TFIDF_NGRAM_RANGE,
                            min_df=TFIDF_MIN_DF,
                        ),
                    ),
                    ("svd", AdaptiveTruncatedSVD(n_components=recipe.hgb_svd_dim, random_state=RANDOM_STATE)),
                ]),
                "merged_text",
            ),
        ]
        preprocess = ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.0)
        model = HistGradientBoostingRegressor(
            max_depth=recipe.hgb_max_depth,
            learning_rate=recipe.hgb_learning_rate,
            max_iter=recipe.hgb_max_iter,
            min_samples_leaf=recipe.hgb_min_samples_leaf,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        )
        return Pipeline([("preprocess", preprocess), ("model", model)])

    if recipe.family == "ridge_emb":
        transformers = [*base, ("emb", _embedding_branch(recipe.emb_pca), emb_cols)]
        preprocess = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            sparse_threshold=SPARSE_THRESHOLD,
        )
        return Pipeline([
            ("preprocess", preprocess),
            ("model", Ridge(alpha=recipe.ridge_alpha, random_state=RANDOM_STATE)),
        ])

    transformers = list(base)
    for name, vec, col in _text_transformers(recipe):
        transformers.append((name, vec, col))
    if recipe.family == "ridge_hybrid":
        transformers.append(("emb", _embedding_branch(recipe.emb_pca), emb_cols))

    # ridge_tfidf or ridge_hybrid
    preprocess = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=SPARSE_THRESHOLD,
    )
    return Pipeline([
        ("preprocess", preprocess),
        ("model", Ridge(alpha=recipe.ridge_alpha, random_state=RANDOM_STATE)),
    ])


def evaluate_recipe(
    X: pd.DataFrame,
    y: pd.Series,
    recipe: ModelRecipe,
    *,
    n_splits: int = N_FOLDS,
) -> dict[str, float]:
    """Cross-validate one recipe and return headline metrics."""
    enriched = enrich_film_features(X, recipe)
    pipe = build_recipe_pipeline(recipe)
    pred = cross_validate_model(pipe, enriched, y, n_splits=n_splits)
    return evaluate_predictions(y, pred)


@dataclass
class HillclimbState:
    """Persistent champion and search metadata."""

    champion: ModelRecipe
    champion_mae: float
    round: int = 0
    trials: int = 0
    improvements: int = 0
    stagnation: int = 0
    best_exact_match: float = 0.0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "champion": self.champion.to_dict(),
            "champion_mae": self.champion_mae,
            "round": self.round,
            "trials": self.trials,
            "improvements": self.improvements,
            "stagnation": self.stagnation,
            "best_exact_match": self.best_exact_match,
            "notes": self.notes[-20:],
            "updated_at": datetime.now(UTC).isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HillclimbState:
        return cls(
            champion=ModelRecipe.from_dict(data["champion"]),
            champion_mae=float(data["champion_mae"]),
            round=int(data.get("round", 0)),
            trials=int(data.get("trials", 0)),
            improvements=int(data.get("improvements", 0)),
            stagnation=int(data.get("stagnation", 0)),
            best_exact_match=float(data.get("best_exact_match", 0.0)),
            notes=list(data.get("notes", [])),
        )


def load_hillclimb_state(path: Path = DEFAULT_STATE_FILE) -> HillclimbState | None:
    if not path.exists():
        return None
    return HillclimbState.from_dict(json.loads(path.read_text(encoding="utf-8")))


def save_hillclimb_state(state: HillclimbState, path: Path = DEFAULT_STATE_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state.to_dict(), indent=2), encoding="utf-8")


def append_history_row(row: dict[str, Any], path: Path = DEFAULT_HISTORY_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([row])
    if path.exists():
        frame.to_csv(path, mode="a", header=False, index=False)
    else:
        frame.to_csv(path, index=False)


def default_seed_recipe() -> ModelRecipe:
    return ModelRecipe(family="ridge_hybrid", ridge_alpha=2.0, emb_pca=32)


_FAMILIES: tuple[Family, ...] = (
    "ridge_metadata",
    "ridge_tfidf",
    "ridge_emb",
    "ridge_hybrid",
    "hgb_hybrid",
)


def random_recipe(rng: np.random.Generator) -> ModelRecipe:
    """Uniform-ish random recipe — exploration."""
    family: Family = rng.choice(_FAMILIES)  # type: ignore[assignment]
    return ModelRecipe(
        family=family,
        ridge_alpha=float(10 ** rng.uniform(-1.0, 1.5)),
        emb_pca=int(rng.choice([16, 24, 32, 48, 64])),
        tfidf_overview=int(rng.integers(800, 4000)),
        tfidf_keywords=int(rng.integers(500, 2500)),
        tfidf_people=int(rng.integers(500, 2500)),
        tfidf_genres=int(rng.integers(200, 1200)),
        hgb_max_depth=int(rng.integers(3, 8)),
        hgb_learning_rate=float(10 ** rng.uniform(-2.0, -0.7)),
        hgb_max_iter=int(rng.integers(200, 800)),
        include_overview=bool(rng.random() > 0.1),
        include_keywords=bool(rng.random() > 0.15),
        include_people=bool(rng.random() > 0.2),
        include_genres=bool(rng.random() > 0.1),
        use_film_era=bool(rng.random() > 0.2),
        use_years_since_1970=bool(rng.random() > 0.3),
        use_runtime_bucket=bool(rng.random() > 0.5),
    )


def _mutate_bool(value: bool, rng: np.random.Generator, flip_prob: float = 0.25) -> bool:
    return not value if rng.random() < flip_prob else value


def mutate_recipe(champion: ModelRecipe, rng: np.random.Generator) -> ModelRecipe:
    """Perturb the champion — biased toward film-text and hybrid families."""
    data = champion.to_dict()
    family: Family = champion.family
    if rng.random() < 0.12:
        family = rng.choice(_FAMILIES)  # type: ignore[assignment]

    data["family"] = family
    data["ridge_alpha"] = float(np.clip(champion.ridge_alpha * 10 ** rng.uniform(-0.35, 0.35), 0.05, 80.0))
    data["emb_pca"] = int(rng.choice([16, 24, 32, 48, 64, champion.emb_pca]))
    for key in ("tfidf_overview", "tfidf_keywords", "tfidf_people", "tfidf_genres"):
        current = int(data[key])
        data[key] = int(np.clip(current + rng.integers(-400, 401), 200, 5000))

    if family == "hgb_hybrid":
        data["hgb_max_depth"] = int(np.clip(champion.hgb_max_depth + rng.integers(-1, 2), 2, 10))
        data["hgb_learning_rate"] = float(
            np.clip(champion.hgb_learning_rate * 10 ** rng.uniform(-0.25, 0.25), 0.01, 0.3)
        )
        data["hgb_max_iter"] = int(np.clip(champion.hgb_max_iter + rng.integers(-100, 101), 150, 1200))

    # Film-knowledge nudges: people_text and era often help taste models.
    if rng.random() < 0.35:
        data["include_people"] = True
    data["include_overview"] = _mutate_bool(champion.include_overview, rng)
    data["include_keywords"] = _mutate_bool(champion.include_keywords, rng)
    data["include_people"] = _mutate_bool(bool(data["include_people"]), rng)
    data["use_film_era"] = _mutate_bool(champion.use_film_era, rng, flip_prob=0.2)
    data["use_runtime_bucket"] = _mutate_bool(champion.use_runtime_bucket, rng, flip_prob=0.15)

    return ModelRecipe.from_dict(data)


def initialize_state(X: pd.DataFrame, y: pd.Series, seed: ModelRecipe | None = None) -> HillclimbState:
    """Bootstrap champion from a seed recipe or sensible default."""
    recipe = seed or default_seed_recipe()
    metrics = evaluate_recipe(X, y, recipe)
    return HillclimbState(
        champion=recipe,
        champion_mae=metrics["mae"],
        best_exact_match=metrics["exact_match_rate"],
        notes=["Initialized hillclimb search."],
    )


def run_hillclimb_round(
    state: HillclimbState,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    trials: int = 4,
    explore_prob: float = 0.25,
    seed: int = RANDOM_STATE,
) -> HillclimbState:
    """Try several mutated recipes; promote any that beat the champion MAE."""
    rng = np.random.default_rng(seed + state.round)
    state.round += 1
    improved_this_round = False

    for trial in range(trials):
        state.trials += 1
        if state.stagnation >= 6 or rng.random() < explore_prob:
            candidate = random_recipe(rng)
            origin = "explore"
        else:
            candidate = mutate_recipe(state.champion, rng)
            origin = "mutate"

        try:
            metrics = evaluate_recipe(X, y, candidate)
        except Exception as exc:
            logger.warning("Candidate failed (%s): %s", candidate.label(), exc)
            append_history_row({
                "round": state.round,
                "trial": trial,
                "origin": origin,
                "accepted": False,
                "mae": None,
                "family": candidate.family,
                "label": candidate.label(),
                "error": str(exc),
            })
            continue

        mae = metrics["mae"]
        accepted = mae < state.champion_mae - 1e-4
        append_history_row({
            "round": state.round,
            "trial": trial,
            "origin": origin,
            "accepted": accepted,
            "mae": mae,
            "rmse": metrics["rmse"],
            "exact_match_rate": metrics["exact_match_rate"],
            "family": candidate.family,
            "label": candidate.label(),
            "champion_mae": state.champion_mae,
        })

        if accepted:
            state.champion = candidate
            state.champion_mae = mae
            state.improvements += 1
            state.stagnation = 0
            improved_this_round = True
            state.best_exact_match = max(state.best_exact_match, metrics["exact_match_rate"])
            note = f"Round {state.round}: MAE {mae:.4f} ← {candidate.label()}"
            state.notes.append(note)
            logger.info("Hillclimb improved: %s", note)

    if not improved_this_round:
        state.stagnation += 1

    return state
