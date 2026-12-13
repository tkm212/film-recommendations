"""Overview page: model metrics and charts with cross-filtering controls."""

import pandas as pd
from dash import Input, Output, callback, dcc, html
from dash.development.base_component import Component

from .. import data
from ..components import card, metric_card, metric_row, page_header
from ..figures import empty_figure, error_histogram_figure, mae_by_rating_figure, predicted_vs_actual_figure


def _toolbar_item(label: str, component: Component, extra_class: str = "") -> html.Div:
    return html.Div(
        className=f"toolbar-item {extra_class}".strip(),
        children=[html.Span(label, className="toolbar-label"), component],
    )


def layout() -> html.Div:
    """Build the overview page layout with filter controls and placeholders."""
    year_min, year_max = data.year_bounds()
    model_name = data.get_selected_model()
    subtitle = (
        f"Filtered view of the {model_name} out-of-fold scores."
        if model_name
        else "Filtered view of the out-of-fold scores."
    )

    toolbar = html.Div(
        className="toolbar",
        children=[
            _toolbar_item(
                "Genre",
                dcc.Dropdown(id="ov-genre", options=data.genre_options(), multi=True, placeholder="All"),
                "toolbar-dd",
            ),
            _toolbar_item(
                "Language",
                dcc.Dropdown(id="ov-lang", options=data.language_options(), multi=True, placeholder="All"),
                "toolbar-dd",
            ),
            _toolbar_item(
                "Year watched",
                dcc.RangeSlider(
                    id="ov-years",
                    min=year_min,
                    max=year_max,
                    step=1,
                    value=[year_min, year_max],
                    marks=None,
                    tooltip={"placement": "bottom"},
                    allowCross=False,
                ),
                "toolbar-slider",
            ),
            _toolbar_item(
                "Your rating",
                dcc.RangeSlider(
                    id="ov-rating",
                    min=0.5,
                    max=5.0,
                    step=0.5,
                    value=[0.5, 5.0],
                    marks=None,
                    tooltip={"placement": "bottom"},
                    allowCross=False,
                ),
                "toolbar-slider",
            ),
            html.Div(
                className="toolbar-meta",
                children=[
                    html.Span(id="ov-count", className="filter-count"),
                    html.Span(id="ov-selected", className="filter-selected"),
                ],
            ),
        ],
    )

    return html.Div([
        toolbar,
        page_header("Fit", subtitle),
        html.Div(id="ov-metrics"),
        html.Div(
            className="graph-grid-2",
            children=[
                card([dcc.Graph(id="ov-scatter", config={"displayModeBar": False})]),
                card([dcc.Graph(id="ov-hist", config={"displayModeBar": False})]),
            ],
        ),
        card([dcc.Graph(id="ov-mae", config={"displayModeBar": False})]),
    ])


def _metric_cards(df: pd.DataFrame) -> html.Div:
    """Metric card row for the filtered films (placeholders if too small)."""
    if len(df) < 2:
        values = dict.fromkeys(("mae", "rmse", "r2", "spearman", "exact", "half"), "—")
    else:
        m = data.compute_metrics(df)
        values = {
            "mae": f"{m['mae']:.3f}",
            "rmse": f"{m['rmse']:.3f}",
            "r2": f"{m['r2']:.3f}",
            "spearman": f"{m['spearman']:.3f}",
            "exact": f"{m['exact_match_rate']:.0%}",
            "half": f"{m['within_half_star']:.0%}",
        }
    return metric_row([
        metric_card("MAE", values["mae"], "mean absolute error"),
        metric_card("RMSE", values["rmse"], "root mean squared error"),
        metric_card("R²", values["r2"], "variance explained"),
        metric_card("Spearman", values["spearman"], "rank correlation"),
        metric_card("Exact match", values["exact"], "nearest half star"),
        metric_card("Within half star", values["half"], "of true rating"),
    ])


def _selected_film(click_data: dict | None, df: pd.DataFrame) -> tuple[str | None, str]:
    """Resolve a scatter click into (film name, summary text)."""
    if not click_data or not click_data.get("points"):
        return None, ""
    customdata = click_data["points"][0].get("customdata")
    if not customdata:
        return None, ""

    name = customdata[0]
    rows = df[df["Name"] == name]
    if rows.empty:
        return None, ""
    row = rows.iloc[0]
    return name, f"Selected: {name} ({row['Year']}) — you rated {row['Rating']:.1f}, model predicted {row['pred']:.2f}"


@callback(
    Output("ov-metrics", "children"),
    Output("ov-scatter", "figure"),
    Output("ov-hist", "figure"),
    Output("ov-mae", "figure"),
    Output("ov-count", "children"),
    Input("ov-genre", "value"),
    Input("ov-lang", "value"),
    Input("ov-years", "value"),
    Input("ov-rating", "value"),
)
def update_overview(genres, languages, years, ratings):
    """Re-render fit charts from the active filters. Clicks do not redraw them."""
    films = data.get_films()
    df = data.filter_films(films, genres, languages, years, ratings)
    count_text = f"Showing {len(df)} of {len(films)} films"
    if df.empty:
        empty = empty_figure()
        return _metric_cards(df), empty, empty, empty, count_text
    return (
        _metric_cards(df),
        predicted_vs_actual_figure(df),
        error_histogram_figure(df),
        mae_by_rating_figure(df),
        count_text,
    )


@callback(
    Output("ov-selected", "children"),
    Input("ov-scatter", "clickData"),
)
def update_overview_selection(click_data):
    """Name the clicked point without rebuilding the charts."""
    _name, selected_text = _selected_film(click_data, data.get_films())
    return selected_text
