"""Generate a short LLM narrative from taste-map cluster statistics."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv

from .constants import (
    DEFAULT_OPENAI_CHAT_URL,
    DEFAULT_OPENAI_MODEL,
    OPENAI_API_BASE_ENV_VAR,
    OPENAI_API_KEY_ENV_VAR,
    OPENAI_MODEL_ENV_VAR,
    OPENAI_NARRATIVE_MAX_TOKENS,
    OPENAI_REQUEST_TIMEOUT_S,
)
from .film_taste_space import cluster_insights, cluster_summary, nonlinear_projection_label

logger = logging.getLogger(__name__)

_NARRATIVE_CACHE: dict[str, str] = {}

_SYSTEM_PROMPT = (
    "You write vivid, concise film-culture copy for a personal Letterboxd analytics dashboard. "
    "Ground every claim in the data provided. Do not invent films or statistics. "
    "Use second person (you). No bullet lists. Two or three short paragraphs, under 220 words total."
)


def narrative_settings() -> tuple[str | None, str, str]:
    """Return (api_key or None, model name, chat completions URL)."""
    load_dotenv()
    api_key = os.getenv(OPENAI_API_KEY_ENV_VAR)
    model = os.getenv(OPENAI_MODEL_ENV_VAR, DEFAULT_OPENAI_MODEL)
    base = os.getenv(OPENAI_API_BASE_ENV_VAR, DEFAULT_OPENAI_CHAT_URL).rstrip("/")
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    return api_key, model, url


def narrative_cache_key(
    *,
    n_clusters: int,
    projection: str,
    genres: list[str] | None,
    languages: list[str] | None,
    years: list[int] | None,
    ratings: list[float] | None,
    film_count: int,
) -> str:
    """Stable key for caching narratives across dashboard refreshes."""
    payload = {
        "n_clusters": n_clusters,
        "projection": projection,
        "genres": sorted(genres or []),
        "languages": sorted(languages or []),
        "years": years,
        "ratings": ratings,
        "film_count": film_count,
    }
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def _top_genres(df: pd.DataFrame, limit: int = 6) -> list[str]:
    tokens: list[str] = []
    for raw in df["genres"].fillna(""):
        tokens.extend(g for g in str(raw).split("|") if g)
    if not tokens:
        return []
    counts = pd.Series(tokens).value_counts()
    return counts.head(limit).index.tolist()


def _top_rated_titles(df: pd.DataFrame, limit: int = 5) -> list[str]:
    ratings = pd.to_numeric(df["Rating"], errors="coerce")
    ranked = df.assign(_rating=ratings).dropna(subset=["_rating"]).sort_values("_rating", ascending=False)
    lines: list[str] = []
    for _, row in ranked.head(limit).iterrows():
        lines.append(f"{row['Name']} ({int(row['Year'])}) — {row['_rating']:.1f}★")
    return lines


def build_narrative_context(
    films_df: pd.DataFrame,
    *,
    projection: str,
    n_clusters: int,
) -> str:
    """Serialize cluster stats and highlights for the LLM user message."""
    if films_df.empty:
        return ""

    summary = cluster_summary(films_df)
    insights = cluster_insights(films_df)
    ratings = pd.to_numeric(films_df["Rating"], errors="coerce").dropna()
    mean_rating = f"{ratings.mean():.2f}" if not ratings.empty else "n/a"
    proj_label = "PCA" if projection == "pca" else nonlinear_projection_label()

    lines = [
        f"Projection: {proj_label}; k-means clusters: {n_clusters}.",
        f"Films in current filter: {len(films_df)}; mean rating: {mean_rating}.",
        f"Top genres in view: {', '.join(_top_genres(films_df)) or 'mixed'}.",
    ]
    if top_rated := _top_rated_titles(films_df):
        lines.append("Highest-rated titles in view: " + "; ".join(top_rated) + ".")

    lines.append("Clusters:")
    insight_by_label = {card["cluster_label"]: card for card in insights}
    for _, row in summary.iterrows():
        label = str(row["cluster_label"])
        card = insight_by_label.get(label, {})
        kw = ", ".join(card.get("keywords", [])[:5]) or "—"
        people = ", ".join(card.get("people", [])[:4]) or "—"
        lines.append(
            f"- {label}: {int(row['films'])} films; mean rating {row['mean_rating']}; "
            f"mean predicted {row['mean_pred']}; lead genre {row['top_genre']}; "
            f"keywords {kw}; people {people}."
        )
    return "\n".join(lines)


def _chat_completion(
    *,
    api_key: str,
    model: str,
    url: str,
    user_prompt: str,
) -> str:
    response = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": OPENAI_NARRATIVE_MAX_TOKENS,
            "temperature": 0.65,
        },
        timeout=OPENAI_REQUEST_TIMEOUT_S,
    )
    response.raise_for_status()
    payload: dict[str, Any] = response.json()
    choices = payload.get("choices") or []
    if not choices:
        msg = "OpenAI response had no choices"
        raise ValueError(msg)
    message = choices[0].get("message") or {}
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        msg = "OpenAI response had empty content"
        raise ValueError(msg)
    return content.strip()


def generate_taste_narrative(
    films_df: pd.DataFrame,
    *,
    projection: str,
    n_clusters: int,
    genres: list[str] | None,
    languages: list[str] | None,
    years: list[int] | None,
    ratings: list[float] | None,
    force_refresh: bool = False,
) -> tuple[str, str | None]:
    """Return (narrative text, user-facing error or None).

    When OPENAI_API_KEY is missing, returns an empty narrative and an error message.
    """
    if films_df.empty:
        return "", "No films match the current filters."

    cache_key = narrative_cache_key(
        n_clusters=n_clusters,
        projection=projection,
        genres=genres,
        languages=languages,
        years=years,
        ratings=ratings,
        film_count=len(films_df),
    )
    if not force_refresh and cache_key in _NARRATIVE_CACHE:
        return _NARRATIVE_CACHE[cache_key], None

    api_key, model, url = narrative_settings()
    if not api_key:
        return (
            "",
            f"Set {OPENAI_API_KEY_ENV_VAR} in your .env file, then click Regenerate to create an AI summary.",
        )

    context = build_narrative_context(films_df, projection=projection, n_clusters=n_clusters)
    user_prompt = (
        "Summarize this viewer's taste from their clustered watch history in embedding space. "
        "Describe the overall palate, call out one or two distinct clusters, and end with a gentle "
        "discovery note (no specific title recommendations unless they appear in the data).\n\n"
        f"{context}"
    )

    try:
        text = _chat_completion(api_key=api_key, model=model, url=url, user_prompt=user_prompt)
    except requests.RequestException as exc:
        logger.warning("Taste narrative request failed: %s", exc)
        return "", f"Could not reach the language model ({exc}). Try again in a moment."
    except ValueError as exc:
        logger.warning("Taste narrative parse failed: %s", exc)
        return "", str(exc)

    _NARRATIVE_CACHE[cache_key] = text
    return text, None


def clear_narrative_cache() -> None:
    """Clear the in-process narrative cache (for tests)."""
    _NARRATIVE_CACHE.clear()
