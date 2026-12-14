"""Shared UI helpers for the SoccerMon Readiness dashboard."""

from __future__ import annotations

from html import escape
import streamlit as st

APP_CSS = """
<style>
:root {
    --sm-canvas: #0E1114;
    --sm-surface: #15191E;
    --sm-elevated: #1C2229;
    --sm-sidebar: #0B0E11;
    --sm-border: #262C35;
    --sm-hairline: #1E242C;
    --sm-accent: #2EB886;
    --sm-sky: #5B9BD5;
    --sm-amber: #DFAA4B;
    --sm-red: #E06C6C;
    --sm-green: #3CC48D;
    --sm-text: #ECF0F4;
    --sm-body: #CBD4DF;
    --sm-muted: #9BA5B4;
}

::selection {
    background: rgba(46, 184, 134, 0.28);
    color: var(--sm-text);
}

:focus-visible {
    outline: 2px solid var(--sm-accent);
    outline-offset: 2px;
}

.stApp {
    background-color: var(--sm-canvas);
    color: var(--sm-text);
    caret-color: var(--sm-accent);
}

[data-testid="stSidebar"] {
    background-color: var(--sm-sidebar);
    border-right: 1px solid var(--sm-border);
}

[data-testid="stHeader"] {
    background-color: var(--sm-canvas);
    border-bottom: 1px solid var(--sm-border);
}

[data-testid="stTopNavLink"] {
    font-size: 13.5px;
    font-weight: 500;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--sm-surface);
    border: 1px solid var(--sm-border);
    border-radius: 8px;
}

[data-testid="stMetricValue"],
.sm-mono {
    font-family: 'IBM Plex Mono', monospace;
    font-variant-numeric: tabular-nums;
}

/* Sidebar */
.sm-brand-sub {
    font-size: 11.5px;
    color: var(--sm-muted);
    margin: -8px 0 16px 0;
}

.sm-side-block {
    padding: 14px 0;
    border-top: 1px solid var(--sm-hairline);
}
.sm-side-heading {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--sm-muted);
    margin-bottom: 8px;
}
.sm-side-model-name {
    font-size: 12.5px;
    font-weight: 500;
    color: var(--sm-body);
    margin-bottom: 8px;
}
.sm-side-r2-row {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    margin-bottom: 10px;
}
.sm-side-r2 {
    font-family: 'IBM Plex Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 22px;
    font-weight: 600;
    color: var(--sm-accent);
    letter-spacing: -0.02em;
}
.sm-side-tag {
    font-size: 11px;
    font-weight: 500;
    color: var(--sm-muted);
}
.sm-side-metrics {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
}
.sm-side-m-lbl {
    font-size: 10.5px;
    color: var(--sm-muted);
}
.sm-side-m-val {
    font-family: 'IBM Plex Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 13.5px;
    font-weight: 500;
    color: var(--sm-text);
}
.sm-side-row {
    font-size: 12.5px;
    color: var(--sm-body);
    padding: 3px 0;
    display: flex;
    justify-content: space-between;
}
.sm-side-meta {
    font-size: 12px;
    color: var(--sm-muted);
    line-height: 1.6;
}

/* Page Header */
.sm-page-header {
    padding-bottom: 16px;
    margin-bottom: 20px;
    border-bottom: 1px solid var(--sm-hairline);
}
.sm-page-title {
    font-size: 24px;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--sm-text);
    margin: 0 0 6px 0;
    line-height: 1.25;
}
.sm-page-sub {
    font-size: 14px;
    color: var(--sm-body);
    margin: 0 0 8px 0;
    max-width: 72ch;
    line-height: 1.5;
}
.sm-page-meta {
    font-size: 12px;
    color: var(--sm-muted);
    margin: 0;
}

/* KPI Row */
.sm-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 20px;
}
@media (max-width: 980px) {
    .sm-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.sm-kpi-card {
    background: var(--sm-surface);
    border: 1px solid var(--sm-border);
    border-radius: 8px;
    padding: 16px 18px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.sm-kpi-label {
    font-size: 12px;
    font-weight: 500;
    color: var(--sm-muted);
    margin-bottom: 8px;
}
.sm-kpi-value {
    font-family: 'IBM Plex Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 26px;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--sm-text);
    line-height: 1.15;
}
.sm-kpi-unit {
    font-size: 13px;
    font-weight: 400;
    color: var(--sm-muted);
}
.sm-kpi-delta {
    font-family: 'IBM Plex Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 11.5px;
    margin-top: 8px;
    color: var(--sm-muted);
}

/* Section / Card Header */
.sm-card-hdr {
    padding-bottom: 10px;
    margin-bottom: 12px;
    border-bottom: 1px solid var(--sm-hairline);
}
.sm-card-title {
    font-size: 15px;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: var(--sm-text);
    margin: 0;
    line-height: 1.3;
}
.sm-card-sub {
    font-size: 12.5px;
    color: var(--sm-muted);
    margin: 4px 0 0 0;
    line-height: 1.45;
}

/* Inline 3-column stat strip (flat, no nested card boxes) */
.sm-stat-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    border-top: 1px solid var(--sm-hairline);
    border-bottom: 1px solid var(--sm-hairline);
    padding: 10px 0;
    margin: 6px 0 14px 0;
}
.sm-stat-cell {
    padding: 0 12px;
    border-right: 1px solid var(--sm-hairline);
}
.sm-stat-cell:first-child { padding-left: 0; }
.sm-stat-cell:last-child { border-right: none; padding-right: 0; }
.sm-stat-lbl {
    font-size: 11px;
    font-weight: 500;
    color: var(--sm-muted);
    margin-bottom: 2px;
}
.sm-stat-val {
    font-family: 'IBM Plex Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 17px;
    font-weight: 600;
    color: var(--sm-text);
}

/* Flat callout note (full subtle border, no left-bar gimmick) */
.sm-callout {
    border-radius: 6px;
    padding: 12px 14px;
    margin: 10px 0;
    border: 1px solid var(--sm-border);
    background: var(--sm-elevated);
}
.sm-callout-amber {
    border-color: rgba(223, 170, 75, 0.35);
    background: rgba(223, 170, 75, 0.08);
}
.sm-callout-red {
    border-color: rgba(224, 108, 108, 0.38);
    background: rgba(224, 108, 108, 0.08);
}
.sm-callout-green {
    border-color: rgba(60, 196, 141, 0.35);
    background: rgba(60, 196, 141, 0.08);
}
.sm-callout-title {
    font-size: 12.5px;
    font-weight: 600;
    margin-bottom: 4px;
}
.sm-callout-body {
    font-size: 12.5px;
    color: var(--sm-body);
    line-height: 1.5;
    margin: 0;
}

/* Zone reference rows */
.sm-zone-list {
    margin-top: 8px;
    border-top: 1px solid var(--sm-hairline);
}
.sm-zone-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding: 8px 2px;
    border-bottom: 1px solid var(--sm-hairline);
    font-size: 12px;
}

/* Footer */
.sm-footer {
    margin-top: 28px;
    padding-top: 14px;
    border-top: 1px solid var(--sm-hairline);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 8px;
    font-size: 11.5px;
    color: var(--sm-muted);
}
</style>
"""

def fmt_int(value: int) -> str:
    """Format integers with Indonesian dot thousand separators."""
    return f"{value:,}".replace(",", ".")


def inject_app_styles() -> None:
    """Inject shared dashboard styles once per rerun."""
    st.html(APP_CSS)


def render_sidebar(r2: float, rmse: float, mae: float) -> None:
    """Render the persistent project and champion-model summary sidebar."""
    with st.sidebar:
        st.markdown("#### :material/sports_soccer: SoccerMon Readiness")
        st.html(
            f"""
            <div class="sm-brand-sub">S1 Sains Data · FMIPA UNESA · 2025-INT</div>

            <div class="sm-side-block">
                <div class="sm-side-heading">Model Terbaik</div>
                <div class="sm-side-model-name">Random Forest (41 fitur)</div>
                <div class="sm-side-r2-row">
                    <span class="sm-side-r2">{r2:.4f}</span>
                    <span class="sm-side-tag">R² Testing</span>
                </div>
                <div class="sm-side-metrics">
                    <div>
                        <div class="sm-side-m-lbl">RMSE</div>
                        <div class="sm-side-m-val">{rmse:.4f}</div>
                    </div>
                    <div>
                        <div class="sm-side-m-lbl">MAE</div>
                        <div class="sm-side-m-val">{mae:.4f}</div>
                    </div>
                </div>
            </div>

            <div class="sm-side-block">
                <div class="sm-side-heading">Tim Penyusun</div>
                <div class="sm-side-row"><span>Rava Dwi Andika</span><span class="sm-mono" style="color:#9BA5B4;">039</span></div>
                <div class="sm-side-row"><span>Welfee Putri S.</span><span class="sm-mono" style="color:#9BA5B4;">205</span></div>
                <div class="sm-side-row"><span>Tabrizzi Aqlia</span><span class="sm-mono" style="color:#9BA5B4;">008</span></div>
            </div>

            <div class="sm-side-block">
                <div class="sm-side-heading">Dataset &amp; Validasi</div>
                <div class="sm-side-meta">
                    SoccerMon Dataset (Zenodo)<br>
                    50 pemain · 731 hari (2020–2021)<br>
                    36.550 → 14.582 sampel pemodelan<br>
                    Split kronologis 70 / 15 / 15<br>
                    Fitur anti-leakage ≤ t-1 · Seed 77
                </div>
            </div>
            """
        )


def render_page_header(title: str, subtitle: str, meta_items: list[str]) -> None:
    """Render a clean page header with a single quiet metadata line."""
    meta_html = " · ".join(escape(item) for item in meta_items)
    st.html(
        f"""
        <div class="sm-page-header">
            <h1 class="sm-page-title">{escape(title)}</h1>
            <p class="sm-page-sub">{escape(subtitle)}</p>
            <p class="sm-page-meta">{meta_html}</p>
        </div>
        """
    )


def render_card_header(title: str, subtitle: str = "") -> None:
    """Render a clean sentence-case heading inside a bordered section."""
    sub_html = f'<p class="sm-card-sub">{escape(subtitle)}</p>' if subtitle else ""
    st.html(
        f"""
        <div class="sm-card-hdr">
            <h3 class="sm-card-title">{escape(title)}</h3>
            {sub_html}
        </div>
        """
    )


def render_kpi_grid(items: list[dict[str, str]]) -> None:
    """Render a 4-column KPI row with tabular numerals and uniform borders."""
    cards = []
    for item in items:
        val_color = item.get("value_color", "#ECF0F4")
        delta_color = item.get("delta_color", "#9BA5B4")
        unit_html = (
            f' <span class="sm-kpi-unit">{escape(item["unit"])}</span>'
            if item.get("unit")
            else ""
        )
        cards.append(
            f"""
            <div class="sm-kpi-card">
                <div class="sm-kpi-label">{escape(item['label'])}</div>
                <div class="sm-kpi-value" style="color:{val_color};">{escape(item['value'])}{unit_html}</div>
                <div class="sm-kpi-delta" style="color:{delta_color};">{escape(item['delta'])}</div>
            </div>
            """
        )
    st.html(f'<div class="sm-kpi-grid">{"".join(cards)}</div>')


def render_stat_strip(tiles: list[tuple[str, str, str]]) -> None:
    """Render a flat 3-column inline metric strip without nested card chrome."""
    cells = "".join(
        f"""
        <div class="sm-stat-cell">
            <div class="sm-stat-lbl">{escape(lbl)}</div>
            <div class="sm-stat-val" style="color:{color};">{escape(val)}</div>
        </div>
        """
        for lbl, val, color in tiles
    )
    st.html(f'<div class="sm-stat-strip">{cells}</div>')


def render_callout(title: str, body: str, variant: str = "neutral") -> None:
    """Render a restrained note or zone recommendation banner."""
    color_map = {
        "neutral": "#2EB886",
        "amber": "#DFAA4B",
        "red": "#E06C6C",
        "green": "#3CC48D",
    }
    cls = "" if variant == "neutral" else f" sm-callout-{variant}"
    accent = color_map.get(variant, "#2EB886")
    st.html(
        f"""
        <div class="sm-callout{cls}">
            <div class="sm-callout-title" style="color:{accent};">{escape(title)}</div>
            <p class="sm-callout-body">{escape(body)}</p>
        </div>
        """
    )


def render_footer(context_note: str) -> None:
    """Render a plain factual footer with project and data attribution."""
    st.html(
        f"""
        <div class="sm-footer">
            <span>UAS Kecerdasan Artifisial · S1 Sains Data FMIPA UNESA</span>
            <span>{escape(context_note)}</span>
        </div>
        """
    )
