"""Single scrolling dashboard: watch next, taste, fit, library, model."""

from dash import html

from . import data
from .components import metric_card, metric_row
from .pages import films, model, overview, recommendations, taste_map


def _hero() -> html.Header:
    films_df = data.get_films()
    model_name = data.get_selected_model() or "saved model"
    metrics = data.compute_metrics(films_df) if len(films_df) >= 2 else None
    cards = []
    if metrics is not None:
        cards = [
            metric_card("Films", f"{len(films_df)}", "rated in this diary"),
            metric_card("MAE", f"{metrics['mae']:.3f}", "out-of-fold stars"),
            metric_card("Within ½★", f"{metrics['within_half_star']:.0%}", "of your rating"),
            metric_card("Spearman", f"{metrics['spearman']:.2f}", "rank agreement"),
        ]
    return html.Header(
        className="hero",
        children=[
            html.P("Personal rating model", className="eyebrow"),
            html.H1("Film recommendations", className="hero-title"),
            html.P(
                f"{model_name}. Scores below are out-of-fold, so each film was predicted without being in that fold.",
                className="hero-sub",
            ),
            metric_row(cards) if cards else None,
        ],
    )


def layout() -> html.Div:
    """Full page, top to bottom."""
    return html.Div([
        _hero(),
        html.Section(recommendations.layout(), id="next", className="sheet"),
        html.Section(taste_map.layout(), id="taste", className="sheet"),
        html.Section(overview.layout(), id="fit", className="sheet"),
        html.Section(films.layout(), id="library", className="sheet"),
        html.Section(model.layout(), id="model", className="sheet"),
    ])
