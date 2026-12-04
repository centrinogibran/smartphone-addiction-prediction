"""Reusable UI components and visual styling for the Streamlit application."""

from __future__ import annotations

import base64
import html
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from utils.config import COLORS, DISCLAIMER, ROOT_DIR

CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
.stApp {
    background: #FFFFFF;
}
.block-container {
    padding-top: 2.0rem;
    padding-bottom: 2.6rem;
    max-width: 1240px;
}
header[data-testid="stHeader"] {
    background: rgba(255, 255, 255, 0.88);
    backdrop-filter: blur(8px);
}
#MainMenu, footer { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0B1F3A;
    border-right: 1px solid rgba(255, 255, 255, 0.08);
}
[data-testid="stSidebar"] * { color: #E2E8F0; }
[data-testid="stSidebarNav"] { padding-top: 0.1rem; }
[data-testid="stSidebarNav"] a {
    border-radius: 9px;
    margin: 2px 8px;
    padding: 8px 10px;
    color: #CBD5E1;
    transition: background 120ms ease;
}
[data-testid="stSidebarNav"] a:hover { background: rgba(37, 99, 235, 0.20); color: #FFFFFF; }
[data-testid="stSidebarNav"] a[aria-current="page"] {
    background: #2563EB;
    color: #FFFFFF;
    font-weight: 600;
}
[data-testid="stSidebarNav"] span { font-size: 0.88rem; }
[data-testid="stSidebarNav"] p {
    color: #93C5FD;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.10em;
    text-transform: uppercase;
}
.brand { display: flex; align-items: center; gap: 11px; padding: 4px 2px 12px; }
.brand img { width: 42px; height: 42px; border-radius: 11px; }
.brand-title { color: #FFFFFF; font-weight: 700; font-size: 0.96rem; line-height: 1.12; }
.brand-sub { color: #93C5FD; font-size: 0.67rem; letter-spacing: 0.08em; text-transform: uppercase; margin-top: 3px; }
.sidebar-rule { border-top: 1px solid rgba(255, 255, 255, 0.10); margin: 8px 0 10px; }
.sidebar-note {
    background: rgba(255, 255, 255, 0.055);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 11px;
    padding: 12px 13px;
    margin: 14px 2px 0;
}
.sidebar-note .label { color: #93C5FD; font-size: 0.64rem; text-transform: uppercase; letter-spacing: 0.10em; font-weight: 700; }
.sidebar-note .value { color: #FFFFFF; font-size: 0.86rem; font-weight: 600; margin-top: 4px; }
.sidebar-note .helper { color: #CBD5E1; font-size: 0.72rem; margin-top: 3px; line-height: 1.45; }
.sidebar-foot { color: #94A3B8; font-size: 0.68rem; line-height: 1.5; margin: 16px 2px 0; }

/* Typography */
.page-head { margin: 2px 0 18px; }
.eyebrow, .section-eyebrow {
    color: #2563EB;
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.13em;
    text-transform: uppercase;
}
.page-head h1 {
    color: #0B1F3A;
    font-size: 2.15rem;
    line-height: 1.16;
    letter-spacing: -0.025em;
    margin: 7px 0 8px;
    font-weight: 800;
}
.page-head p { color: #64748B; font-size: 0.96rem; line-height: 1.65; max-width: 850px; margin: 0; }
.section-title { color: #0B1F3A; font-size: 1.34rem; font-weight: 700; letter-spacing: -0.015em; margin: 3px 0 2px; }
.section-sub { color: #64748B; font-size: 0.88rem; line-height: 1.55; margin: 0 0 12px; }

/* Hero */
.hero {
    background: #0B1F3A;
    border-radius: 22px;
    padding: 38px 40px;
    color: #FFFFFF;
    position: relative;
    overflow: hidden;
    margin-bottom: 20px;
}
.hero:after {
    content: "";
    position: absolute;
    right: -90px;
    top: -110px;
    width: 360px;
    height: 360px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(37, 99, 235, 0.38), rgba(37, 99, 235, 0));
    pointer-events: none;
}
.hero .eyebrow { color: #93C5FD; }
.hero h1 {
    color: #FFFFFF;
    font-size: 2.45rem;
    line-height: 1.1;
    letter-spacing: -0.03em;
    margin: 10px 0 12px;
    font-weight: 800;
    max-width: 760px;
}
.hero p { color: #CBD5E1; max-width: 720px; font-size: 0.98rem; line-height: 1.68; margin: 0; }
.hero-badges { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 20px; }
.hero-badge {
    background: rgba(255, 255, 255, 0.075);
    border: 1px solid rgba(255, 255, 255, 0.14);
    color: #E2E8F0;
    padding: 6px 11px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 500;
}
.hero-badge strong { color: #FFFFFF; font-weight: 700; }

/* KPI cards */
.kpi {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 15px;
    padding: 16px 17px 15px;
    height: 100%;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.035);
}
.kpi .accent { width: 32px; height: 3px; background: #2563EB; border-radius: 2px; margin-bottom: 10px; }
.kpi .label { color: #64748B; font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 700; }
.kpi .value { color: #0B1F3A; font-size: 1.66rem; font-weight: 800; line-height: 1.2; margin-top: 4px; letter-spacing: -0.02em; }
.kpi .helper { color: #64748B; font-size: 0.76rem; line-height: 1.4; margin-top: 3px; }

/* Generic card */
.sp-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.035);
    height: 100%;
}
.sp-card h3 { color: #0B1F3A; font-size: 1.0rem; font-weight: 700; margin: 0 0 6px; }
.sp-card p { color: #64748B; font-size: 0.86rem; line-height: 1.6; margin: 0; }
.card-kicker { color: #2563EB; font-size: 0.68rem; font-weight: 700; letter-spacing: 0.10em; text-transform: uppercase; margin-bottom: 7px; }
.step-number { color: #2563EB; font-size: 0.72rem; font-weight: 800; letter-spacing: 0.10em; margin-bottom: 7px; }

/* Insight */
.insight {
    background: #EAF1FF;
    border-left: 4px solid #2563EB;
    border-radius: 10px;
    padding: 14px 17px;
    color: #1E3A8A;
    font-size: 0.87rem;
    line-height: 1.6;
    margin: 10px 0 14px;
}
.insight strong { color: #0B1F3A; }

/* Pills */
.pill { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 0.69rem; font-weight: 700; letter-spacing: 0.01em; white-space: nowrap; }
.pill.good { background: #E7F7F1; color: #0E7A56; }
.pill.warn { background: #FEF3C7; color: #92400E; }
.pill.bad { background: #FDECEC; color: #B91C1C; }
.pill.blue { background: #EAF1FF; color: #1D4ED8; }
.pill.gray { background: #F1F5F9; color: #475569; }

/* Tables */
.table-wrap { width: 100%; overflow-x: auto; border: 1px solid #E2E8F0; border-radius: 13px; }
.sp-table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 0.82rem; }
.sp-table th {
    text-align: left;
    color: #64748B;
    font-weight: 700;
    font-size: 0.66rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    padding: 10px 12px;
    border-bottom: 1px solid #E2E8F0;
    background: #F8FAFC;
    white-space: nowrap;
}
.sp-table td { padding: 10px 12px; border-bottom: 1px solid #F1F5F9; color: #334155; vertical-align: middle; white-space: nowrap; }
.sp-table tr:last-child td { border-bottom: none; }
.sp-table tr.best td { background: #F0F6FF; }
.sp-table tr.best td:first-child { box-shadow: inset 3px 0 0 #2563EB; }
.sp-table .muted { color: #94A3B8; }
.sp-table.wrap td, .sp-table.wrap th { white-space: normal; vertical-align: top; line-height: 1.55; }

/* Result */
.result-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 18px;
    padding: 24px 26px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
}
.result-card.high { border-left: 5px solid #DC2626; }
.result-card.low { border-left: 5px solid #0E9F6E; }
.result-kicker { color: #64748B; font-size: 0.70rem; font-weight: 700; letter-spacing: 0.10em; text-transform: uppercase; }
.result-title { color: #0B1F3A; font-size: 1.85rem; font-weight: 800; letter-spacing: -0.02em; margin: 5px 0 2px; }
.result-prob { color: #0B1F3A; font-size: 2.35rem; font-weight: 800; letter-spacing: -0.03em; margin: 2px 0 0; }
.result-note { color: #64748B; font-size: 0.84rem; line-height: 1.55; margin-top: 6px; }
.result-band { margin-top: 12px; }

/* Misc */
.small-muted { color: #94A3B8; font-size: 0.75rem; line-height: 1.5; }
.sp-footer {
    border-top: 1px solid #E2E8F0;
    margin-top: 34px;
    padding-top: 15px;
    color: #94A3B8;
    font-size: 0.74rem;
    display: flex;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
}
.sp-footer strong { color: #64748B; font-weight: 600; }
.divider { border-top: 1px solid #E2E8F0; margin: 18px 0; }

/* Streamlit controls */
.stButton > button, [data-testid="stFormSubmitButton"] button, .stLinkButton > a {
    border-radius: 10px;
    font-weight: 600;
    border-color: #CBD5E1;
}
[data-testid="stFormSubmitButton"] button[kind="primary"], .stButton > button[kind="primary"] {
    background: #2563EB;
    border-color: #2563EB;
    color: #FFFFFF;
}
[data-testid="stFormSubmitButton"] button[kind="primary"]:hover, .stButton > button[kind="primary"]:hover {
    background: #1D4ED8;
    border-color: #1D4ED8;
}
div[data-baseweb="select"] > div { border-radius: 9px; }
div[data-baseweb="input"] > div { border-radius: 9px; }
[data-testid="stSlider"] { padding-top: 0.1rem; }
[data-testid="stMetricValue"] { color: #0B1F3A; font-weight: 800; }
[data-testid="stMetricLabel"] { color: #64748B; }
[data-testid="stExpander"] { border: 1px solid #E2E8F0; border-radius: 12px; }
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 6px; }
[data-testid="stTabs"] [data-baseweb="tab"] {
    border-radius: 9px;
    padding: 8px 14px;
    color: #64748B;
    font-weight: 600;
    font-size: 0.84rem;
}
[data-testid="stTabs"] [aria-selected="true"] { background: #EAF1FF; color: #1D4ED8; }
[data-testid="stDataFrame"] { border: 1px solid #E2E8F0; border-radius: 12px; }

@media (max-width: 900px) {
    .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 1.4rem; }
    .hero { padding: 28px 24px; border-radius: 18px; }
    .hero h1 { font-size: 1.85rem; }
    .page-head h1 { font-size: 1.7rem; }
}
"""


def inject_css() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def _image_base64(path: Path) -> str:
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def render_sidebar_brand(metadata: dict) -> None:
    logo = ROOT_DIR / "assets" / "logo.png"
    encoded = _image_base64(logo)
    image_tag = f'<img src="data:image/png;base64,{encoded}" alt="Project logo">' if encoded else ""
    st.sidebar.markdown(
        f"""
        <div class="brand">
            {image_tag}
            <div>
                <div class="brand-title">Smartphone<br>Addiction Predictor</div>
                <div class="brand-sub">IS388 Final Project</div>
            </div>
        </div>
        <div class="sidebar-rule"></div>
        """,
        unsafe_allow_html=True,
    )

    best = metadata.get("best_model", {}) if metadata else {}
    test = best.get("test_metrics", {})
    if best:
        st.sidebar.markdown(
            f"""
            <div class="sidebar-note">
                <div class="label">Model in use</div>
                <div class="value">{html.escape(str(best.get("name", "Not trained")))}</div>
                <div class="helper">
                    Test F1 {test.get("f1", 0):.3f} &middot; ROC-AUC {test.get("roc_auc", 0):.3f}<br>
                    {html.escape(str(best.get("fit_status", "")))}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.sidebar.markdown(
            '<div class="sidebar-note"><div class="label">Model</div>'
            '<div class="value">Not trained</div>'
            '<div class="helper">Run python train.py to build the pipeline.</div></div>',
            unsafe_allow_html=True,
        )

    st.sidebar.markdown(
        """
        <div class="sidebar-foot">
            Data Analysis Practicum<br>
            Machine Learning Evaluation &amp; Deployment
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_header(eyebrow: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="page-head">
            <div class="eyebrow">{html.escape(eyebrow)}</div>
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hero(eyebrow: str, title: str, description: str, badges: list[str]) -> None:
    badge_html = "".join(f'<span class="hero-badge">{badge}</span>' for badge in badges)
    st.markdown(
        f"""
        <div class="hero">
            <div class="eyebrow">{html.escape(eyebrow)}</div>
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(description)}</p>
            <div class="hero-badges">{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title: str, subtitle: str | None = None, eyebrow: str | None = None) -> None:
    eyebrow_html = f'<div class="section-eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    subtitle_html = f'<div class="section-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'{eyebrow_html}<div class="section-title">{html.escape(title)}</div>{subtitle_html}',
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str, helper: str = "", accent: bool = True) -> str:
    accent_html = '<div class="accent"></div>' if accent else ""
    return f"""
    <div class="kpi">
        {accent_html}
        <div class="label">{html.escape(label)}</div>
        <div class="value">{html.escape(value)}</div>
        <div class="helper">{html.escape(helper)}</div>
    </div>
    """


def render_kpis(cards: list[dict]) -> None:
    columns = st.columns(len(cards))
    for column, card in zip(columns, cards):
        with column:
            st.markdown(
                kpi_card(
                    card.get("label", ""),
                    card.get("value", ""),
                    card.get("helper", ""),
                    card.get("accent", True),
                ),
                unsafe_allow_html=True,
            )


def insight_box(text: str, title: str = "Key insight") -> None:
    st.markdown(
        f'<div class="insight"><strong>{html.escape(title)}.</strong> {text}</div>',
        unsafe_allow_html=True,
    )


def card(kicker: str, title: str, body: str) -> str:
    return f"""
    <div class="sp-card">
        <div class="card-kicker">{html.escape(kicker)}</div>
        <h3>{html.escape(title)}</h3>
        <p>{body}</p>
    </div>
    """


def status_pill(status: str) -> str:
    normalized = status.lower()
    if "good" in normalized:
        css = "good"
    elif "over" in normalized:
        css = "bad"
    elif "under" in normalized:
        css = "warn"
    else:
        css = "gray"
    return f'<span class="pill {css}">{html.escape(status)}</span>'


def _format_cell(value, is_html: bool = False) -> str:
    if is_html:
        return str(value)
    if isinstance(value, float):
        return f"{value:.3f}"
    if isinstance(value, int):
        return f"{value:,}"
    return html.escape(str(value))


def html_table(
    df,
    columns: list[str],
    headers: list[str],
    html_columns: set[str] | None = None,
    best_mask=None,
    table_class: str = "sp-table",
) -> str:
    html_columns = html_columns or set()
    head = "".join(f"<th>{html.escape(header)}</th>" for header in headers)
    rows = []
    for position, (_, row) in enumerate(df.iterrows()):
        css_class = "best" if best_mask is not None and bool(best_mask.iloc[position]) else ""
        cells = "".join(
            f"<td>{_format_cell(row[column], column in html_columns)}</td>"
            for column in columns
        )
        rows.append(f'<tr class="{css_class}">{cells}</tr>')
    return (
        f'<div class="table-wrap"><table class="{table_class}">'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def style_figure(
    fig: go.Figure,
    height: int = 380,
    showlegend: bool = True,
    title: str | None = None,
    axes: bool = True,
) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=8, r=8, t=54 if title else 18, b=8),
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#475569"),
        title=dict(
            text=title,
            x=0,
            xanchor="left",
            font=dict(size=15, color="#0B1F3A"),
        )
        if title
        else None,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=10),
            bgcolor="rgba(0,0,0,0)",
        )
        if showlegend
        else {},
        showlegend=showlegend,
        paper_bgcolor="white",
        plot_bgcolor="white",
        hoverlabel=dict(
            bgcolor="white",
            font=dict(family="Inter", size=12),
            bordercolor="#E2E8F0",
        ),
    )
    if axes:
        fig.update_xaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False, linecolor="#E2E8F0")
        fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False, linecolor="#E2E8F0")
    return fig


def donut_chart(labels: list[str], values: list[int], colors: list[str], title: str = "") -> go.Figure:
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.62,
                marker=dict(colors=colors, line=dict(color="white", width=2)),
                textinfo="percent",
                hovertemplate="%{label}<br>%{value:,} records (%{percent})<extra></extra>",
                sort=False,
            )
        ]
    )
    fig.update_layout(
        annotations=[
            dict(
                text=f"<b>{sum(values):,}</b><br><span style='font-size:11px;color:#64748B'>records</span>",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=18, color="#0B1F3A"),
            )
        ]
    )
    return style_figure(fig, height=320, showlegend=True, title=title, axes=False)


def render_footer() -> None:
    st.markdown(
        f"""
        <div class="sp-footer">
            <div><strong>Smartphone Usage &amp; Addiction Prediction</strong> &middot; Data Analysis Practicum (IS388)</div>
            <div>Educational machine learning project &middot; {html.escape(DISCLAIMER)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
