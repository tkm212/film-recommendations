"""Discovery recommendations page with stochastic refreshes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from dash import Input, Output, State, callback, callback_context, dcc, html
from dash.exceptions import MissingCallbackContextException

from ...discovery import discover_recommendations
from ...film_picks import DEFAULT_PICK_COUNT, DEFAULT_PICK_THRESHOLD, high_pick_pool, sample_high_picks
from .. import data
from ..components import card, data_table, page_header, section_title
from ..theme import COLORS

PICK_COLUMNS = [
    {"name": "Film", "id": "Name"},
    {"name": "Year", "id": "Year"},
    {"name": "Predicted", "id": "pred"},
    {"name": "Genres", "id": "genres"},
]


def _format_picks(picks: pd.DataFrame) -> list[dict]:
    rows: list[dict] = []
    for _, row in picks.iterrows():
        pred = pd.to_numeric(row.get("pred"), errors="coerce")
        genres = str(row.get("genres", "") or "").replace("|", ", ")
        year = pd.to_numeric(row.get("Year"), errors="coerce")
        rows.append({
            "Name": row["Name"],
            "Year": int(year) if pd.notna(year) else "—",
            "pred": f"{pred:.2f}" if pd.notna(pred) else "—",
            "genres": genres[:80] + ("…" if len(genres) > 80 else ""),
        })
    return rows


TABLE_COLUMNS = [
    {"name": "Film", "id": "Name"},
    {"name": "Year", "id": "Year"},
    {"name": "Match", "id": "similarity", "type": "numeric", "format": {"specifier": ".3f"}},
    {"name": "Predicted", "id": "pred"},
    {"name": "Genres", "id": "genres"},
    {"name": "Because you liked", "id": "anchor"},
]


def _format_rows(recs: pd.DataFrame) -> list[dict]:
    rows: list[dict] = []
    for _, row in recs.iterrows():
        pred = pd.to_numeric(row.get("pred"), errors="coerce")
        genres = str(row.get("genres", "") or "").replace("|", ", ")
        anchor = row.get("anchor_film")
        anchor_year = row.get("anchor_year")
        because = f"{anchor} ({anchor_year})" if pd.notna(anchor_year) and anchor else "—"
        rows.append({
            "Name": row["Name"],
            "Year": row["Year"],
            "similarity": row.get("similarity"),
            "pred": f"{pred:.2f}" if pd.notna(pred) else "—",
            "genres": genres[:80] + ("…" if len(genres) > 80 else ""),
            "anchor": because,
        })
    return rows


def layout() -> html.Div:
    if not data.has_taste_space() or data.get_taste_embeddings() is None:
        return html.Div([
            page_header("Watch next", "Needs the taste-map universe and embeddings from ingest."),
            card([
                html.P(
                    "Run ingest and train so the taste-map universe and embeddings exist, then reload the dashboard.",
                    style={"color": COLORS["text_secondary"], "margin": 0},
                ),
            ]),
        ])

    toolbar = html.Div(
        className="toolbar",
        children=[
            html.Div(
                className="toolbar-item",
                children=[
                    html.Button("Shuffle picks", id="rec-refresh", n_clicks=0, className="btn"),
                ],
            ),
            html.Div(
                className="toolbar-item toolbar-slider",
                children=[
                    html.Span("How many", className="toolbar-label"),
                    dcc.Slider(id="rec-n", min=8, max=30, step=1, value=18, marks={8: "8", 18: "18", 30: "30"}),
                ],
            ),
            html.Div(
                className="toolbar-item toolbar-slider",
                children=[
                    html.Span("Surprise", className="toolbar-label"),
                    dcc.Slider(
                        id="rec-temp",
                        min=0.0,
                        max=0.35,
                        step=0.05,
                        value=0.12,
                        marks={0: "stable", 0.12: "mixed", 0.35: "wild"},
                    ),
                ],
            ),
            html.Div(className="toolbar-meta", children=[html.Span(id="rec-hint", className="filter-count")]),
        ],
    )

    return html.Div([
        page_header(
            "Watch next",
            "A random ten you have not seen, scored above 4, then neighbours of films you liked.",
        ),
        section_title("Predicted over 4"),
        html.Div(
            className="toolbar",
            children=[
                html.Div(
                    className="toolbar-item",
                    children=[html.Button("Shuffle ten", id="pick-refresh", n_clicks=0, className="btn")],
                ),
                html.Div(className="toolbar-meta", children=[html.Span(id="pick-hint", className="filter-count")]),
            ],
        ),
        dcc.Store(id="pick-seed"),
        card([data_table("pick-table", PICK_COLUMNS, page_size=10, sortable=True)]),
        section_title("Near films you liked"),
        toolbar,
        dcc.Store(id="rec-seed"),
        card([data_table("rec-table", TABLE_COLUMNS, page_size=8, sortable=True)]),
    ])


@callback(
    Output("rec-seed", "data"),
    Output("rec-table", "data"),
    Output("rec-hint", "children"),
    Input("rec-refresh", "n_clicks"),
    Input("rec-n", "value"),
    Input("rec-temp", "value"),
    State("rec-seed", "data"),
)
def refresh_recommendations(n_clicks, n_films, temperature, stored_seed):
    if not data.has_taste_space():
        return stored_seed, [], ""

    embeddings = data.get_taste_embeddings()
    if embeddings is None:
        return stored_seed, [], ""

    triggered = callback_context.triggered_id
    seed = stored_seed
    if triggered == "rec-refresh" or seed is None:
        seed = int(np.random.default_rng().integers(0, 2**31 - 1))

    universe = data.get_taste_films()
    library = data.library_films()
    exclude = data.library_film_keys()

    n_films = int(n_films or 18)
    temperature = float(temperature if temperature is not None else 0.12)

    recs = discover_recommendations(
        universe,
        embeddings,
        library,
        exclude,
        n=n_films,
        temperature=temperature,
        seed=int(seed),
    )

    hint = f"{len(recs)} picks · seed {seed} · shuffle for new anchors"
    return seed, _format_rows(recs), hint


@callback(
    Output("pick-seed", "data"),
    Output("pick-table", "data"),
    Output("pick-hint", "children"),
    Input("pick-refresh", "n_clicks"),
    State("pick-seed", "data"),
)
def refresh_high_picks(n_clicks, stored_seed):
    """New random draw from unseen films scored above 4."""
    if not data.has_taste_space():
        return stored_seed, [], ""

    universe = data.get_taste_films()
    pool = high_pick_pool(universe, DEFAULT_PICK_THRESHOLD)
    if pool.empty:
        return stored_seed, [], "No unseen films scored above 4 yet."

    try:
        triggered = callback_context.triggered_id
    except MissingCallbackContextException:
        triggered = None
    seed = stored_seed
    if triggered == "pick-refresh" or seed is None:
        seed = int(np.random.default_rng().integers(0, 2**31 - 1))

    picks = sample_high_picks(
        universe,
        n=DEFAULT_PICK_COUNT,
        threshold=DEFAULT_PICK_THRESHOLD,
        seed=int(seed),
    )
    hint = f"{len(picks)} of {len(pool)} unseen films predicted above 4 · seed {seed}"
    return seed, _format_picks(picks), hint
