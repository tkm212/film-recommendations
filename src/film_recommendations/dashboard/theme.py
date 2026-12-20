"""Design tokens and the plotly template used across all dashboard pages."""

import plotly.graph_objects as go
import plotly.io as pio

COLORS = {
    "background": "#07080d",
    "surface": "#12151e",
    "border": "#2c3348",
    "divider": "#232838",
    "text": "#f4f1ea",
    "text_secondary": "#a7b0c9",
    "primary": "#e8b86d",
    "primary_soft": "#2a2418",
    "success": "#6ee7b7",
    "success_soft": "#13261f",
    "danger": "#fb7185",
    "danger_soft": "#2a161c",
    "warning": "#fbbf24",
}

FONT_FAMILY = "'Instrument Sans', 'Segoe UI', system-ui, sans-serif"
FONT_URL = (
    "https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700"
    "&family=Instrument+Serif:ital@0;1&display=swap"
)

CHART_COLORWAY = ["#e8b86d", "#8eb4ff", "#5eead4", "#f0abfc", "#fb7185", "#c4f56c"]

PLOT_TEMPLATE = "film_dark"

_axis = {
    "gridcolor": "#262c3d",
    "zerolinecolor": "#343b50",
    "linecolor": "#343b50",
    "ticks": "",
    "tickfont": {"color": COLORS["text_secondary"]},
    "title": {"font": {"size": 12, "color": COLORS["text_secondary"]}},
}

pio.templates[PLOT_TEMPLATE] = go.layout.Template(
    layout={
        "font": {"family": FONT_FAMILY, "color": COLORS["text_secondary"], "size": 12},
        "title": {
            "font": {"family": FONT_FAMILY, "color": COLORS["text"], "size": 15},
            "x": 0.02,
            "xanchor": "left",
        },
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "colorway": CHART_COLORWAY,
        "xaxis": _axis,
        "yaxis": _axis,
        "margin": {"t": 56, "r": 16, "b": 48, "l": 56},
        "hoverlabel": {
            "bgcolor": "#1a1f2e",
            "bordercolor": "#3a4258",
            "font": {"family": FONT_FAMILY, "size": 12, "color": COLORS["text"]},
        },
        "legend": {
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 12, "color": COLORS["text_secondary"]},
        },
        "coloraxis": {
            "colorbar": {
                "tickfont": {"color": COLORS["text_secondary"]},
                "title": {"font": {"color": COLORS["text"]}},
            }
        },
    }
)
