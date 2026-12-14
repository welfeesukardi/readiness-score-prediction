"""Theme-aware Plotly styling and tasteful matchday sports-analytics color tokens."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

LIGHT_PALETTE = {
    "rf": "#0F7A5A",        # Stadium Pitch Emerald (hero model)
    "dt": "#D97706",        # Warm Matchday Gold
    "knn": "#2563EB",       # Clear Cobalt Blue
    "actual": "#334155",    # Deep Slate
    "muted": "#94A3B8",     # Cool Slate Gray
    "wellness": "#0F7A5A",
    "load": "#2563EB",
    "team_a": "#C53B3B",    # Tasteful Arsenal Crimson
    "team_b": "#2563EB",    # Tasteful Blaugrana Blue
    "low": "#C53B3B",       # Crimson Alert
    "mid": "#D97706",       # Warm Amber Gold
    "high": "#0F7A5A",      # Pitch Emerald
    "ref_line": "#64748B",
    "grid": "rgba(100, 116, 139, 0.16)",
    "text": "#0F172A",
    "subtext": "#475569",
    "hover_bg": "#FFFFFF",
    "hover_border": "#CBD5E1",
    "diverging": [
        [0.0, "#C53B3B"],
        [0.25, "#E89999"],
        [0.5, "#F7F9FC"],
        [0.75, "#93C5FD"],
        [1.0, "#1E40AF"],
    ],
    "sequential": [
        [0.0, "#D1FAE5"],
        [0.5, "#10B981"],
        [1.0, "#065F46"],
    ],
}

DARK_PALETTE = {
    "rf": "#22C58B",        # Crisp Pitch Emerald
    "dt": "#F5A623",        # Warm Matchday Gold
    "knn": "#5B9CF6",       # Clear Sky Cobalt
    "actual": "#E2E8F0",    # Crisp Light Slate
    "muted": "#64748B",     # Slate Gray
    "wellness": "#22C58B",
    "load": "#5B9CF6",
    "team_a": "#E05A5A",    # Tasteful Arsenal Crimson
    "team_b": "#5B9CF6",    # Tasteful Blaugrana Blue
    "low": "#E05A5A",       # Soft Crimson
    "mid": "#F5A623",       # Warm Gold
    "high": "#22C58B",      # Pitch Emerald
    "ref_line": "#94A3B8",
    "grid": "rgba(148, 163, 184, 0.15)",
    "text": "#F1F5F9",
    "subtext": "#94A3B8",
    "hover_bg": "#162233",
    "hover_border": "#334155",
    "diverging": [
        [0.0, "#E05A5A"],
        [0.25, "#7F3B42"],
        [0.5, "#162233"],
        [0.75, "#2D5282"],
        [1.0, "#5B9CF6"],
    ],
    "sequential": [
        [0.0, "#1B3B4B"],
        [0.5, "#1E947F"],
        [1.0, "#47C798"],
    ],
}

PLOTLY_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}


def is_dark_mode() -> bool:
    """Detect active Streamlit appearance mode safely."""
    theme = getattr(st.context, "theme", None)
    return getattr(theme, "type", "light") == "dark"


def get_palette() -> dict[str, object]:
    """Return sports-analytics palette matched to the active light/dark theme."""
    return DARK_PALETTE if is_dark_mode() else LIGHT_PALETTE


def style_plotly(
    fig: go.Figure,
    *,
    height: int = 380,
    margin: dict[str, int] | None = None,
    show_legend: bool = True,
    hovermode: str = "closest",
) -> go.Figure:
    """Apply clean, theme-aware sports-analytics defaults to a Plotly figure."""
    pal = get_palette()
    fig.update_layout(
        height=height,
        margin=margin or dict(l=12, r=16, t=34, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode=hovermode,
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            title_text="",
            font=dict(size=12, color=str(pal["subtext"])),
        ),
        font=dict(family="Fira Sans, sans-serif", size=12, color=str(pal["text"])),
        hoverlabel=dict(
            bgcolor=str(pal["hover_bg"]),
            bordercolor=str(pal["hover_border"]),
            font=dict(family="Fira Sans, sans-serif", size=12, color=str(pal["text"])),
        ),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=str(pal["grid"]),
        zeroline=False,
        linecolor=str(pal["grid"]),
        tickfont=dict(size=11, color=str(pal["subtext"])),
        title_font=dict(size=12, color=str(pal["subtext"])),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=str(pal["grid"]),
        zeroline=False,
        linecolor=str(pal["grid"]),
        tickfont=dict(size=11, color=str(pal["subtext"])),
        title_font=dict(size=12, color=str(pal["subtext"])),
    )
    return fig
