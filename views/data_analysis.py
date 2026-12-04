"""Interactive exploratory data analysis page."""

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.artifacts import load_dataset, load_metadata
from utils.config import (
    CATEGORICAL_FEATURES,
    COLORS,
    DATASET_SOURCE,
    FEATURE_DESCRIPTIONS,
    FEATURE_LABELS,
    FEATURE_UNITS,
    ID_COLUMNS,
    LEAKAGE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from utils.ui import (
    donut_chart,
    html_table,
    insight_box,
    page_header,
    render_kpis,
    section_header,
    style_figure,
)

metadata = load_metadata()
df = load_dataset()
target_counts = metadata["dataset"]["target_counts"]
target_shares = metadata["dataset"]["target_shares_pct"]

page_header(
    "Exploration",
    "Data understanding and exploratory analysis",
    "The application uses the Kaggle Smartphone Usage and Addiction Prediction dataset. "
    "This page summarizes the real records, feature distributions, relationships, and "
    "data-quality checks that informed preprocessing and model design.",
)

render_kpis(
    [
        {"label": "Records", "value": f"{df.shape[0]:,}", "helper": "One row per participant"},
        {"label": "Columns", "value": str(df.shape[1]), "helper": "Raw dataset fields"},
        {"label": "Predictors", "value": str(len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)), "helper": "Used by the model"},
        {"label": "Missing cells", "value": f"{int(df.isna().sum().sum()):,}", "helper": "Only addiction_level"},
        {"label": "Duplicate rows", "value": f"{int(df.duplicated().sum()):,}", "helper": "No duplicate records"},
    ]
)

tabs = st.tabs(["Overview", "Distributions", "Relationships", "Data quality"])

with tabs[0]:
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        fig = donut_chart(
            ["Not addicted", "Addicted"],
            [target_counts["0"], target_counts["1"]],
            [COLORS["sky"], COLORS["navy"]],
            title="Target distribution",
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with right:
        section_header(
            "What the dataset contains",
            "The target is binary; the predictors describe usage volume, lifestyle, and self-reported impact.",
            eyebrow="Dataset overview",
        )
        st.markdown(
            f"""
            <div class="sp-card">
                <p style="font-size:0.9rem;color:#475569;line-height:1.7;">
                    The file has <strong>{df.shape[0]:,} rows</strong> and
                    <strong>{df.shape[1]} columns</strong>. After removing the two identifier
                    columns and the leaky <code>addiction_level</code> column, the model uses
                    <strong>{len(NUMERIC_FEATURES)} numeric</strong> and
                    <strong>{len(CATEGORICAL_FEATURES)} categorical</strong> predictors.
                    The target <code>addicted_label</code> is imbalanced:
                    <strong>{target_shares['1']:.1f}%</strong> addicted and
                    <strong>{target_shares['0']:.1f}%</strong> not addicted. A stratified
                    split and balanced class weights are therefore used.
                </p>
                <p style="font-size:0.78rem;color:#94A3B8;margin-top:12px;">
                    Source: <a href="{DATASET_SOURCE}" target="_blank">Kaggle dataset page</a>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    section_header(
        "Column dictionary",
        "Roles and descriptions for every field in the raw file.",
        eyebrow="Schema",
    )
    role_map = {}
    for column in ID_COLUMNS:
        role_map[column] = "Identifier (excluded)"
    for column in LEAKAGE_COLUMNS:
        role_map[column] = "Excluded: target leakage"
    role_map[TARGET_COLUMN] = "Target"
    for column in NUMERIC_FEATURES:
        role_map[column] = "Numeric feature"
    for column in CATEGORICAL_FEATURES:
        role_map[column] = "Categorical feature"

    descriptions = dict(FEATURE_DESCRIPTIONS)
    descriptions.update(
        {
            "transaction_id": "Unique transaction identifier; not predictive.",
            "user_id": "Unique participant identifier; not predictive.",
            "addiction_level": "Ordinal label (None/Mild/Moderate/Severe) with 819 missing values; excluded because it directly encodes the target.",
            "addicted_label": "Binary target: 0 = not addicted, 1 = addicted.",
        }
    )
    schema = pd.DataFrame(
        [
            {
                "Column": column,
                "Type": str(df[column].dtype),
                "Role": role_map.get(column, "Field"),
                "Description": descriptions.get(column, ""),
            }
            for column in df.columns
        ]
    )
    st.markdown(
        html_table(
            schema,
            columns=["Column", "Type", "Role", "Description"],
            headers=["Column", "Type", "Role", "Description"],
        ),
        unsafe_allow_html=True,
    )

    insight_box(
        f"The positive class is the majority class ({target_shares['1']:.1f}%). "
        "This is why the project reports precision, recall, and F1 for the addicted class "
        "instead of relying on accuracy alone, and why the split is stratified.",
        title="Class balance",
    )

with tabs[1]:
    section_header(
        "Numeric feature distributions",
        "Compare the shape of each feature for the two classes.",
        eyebrow="Distributions",
    )
    numeric_feature = st.selectbox(
        "Choose a numeric feature",
        options=NUMERIC_FEATURES,
        format_func=lambda value: FEATURE_LABELS.get(value, value),
        index=1,
    )
    hist_col, box_col = st.columns([1.4, 1], gap="large")
    with hist_col:
        fig = go.Figure()
        for label, color, name in [
            (0, COLORS["sky"], "Not addicted"),
            (1, COLORS["navy"], "Addicted"),
        ]:
            subset = df.loc[df[TARGET_COLUMN] == label, numeric_feature]
            fig.add_trace(
                go.Histogram(
                    x=subset,
                    name=name,
                    marker_color=color,
                    opacity=0.66,
                    nbinsx=28,
                    hovertemplate="%{x}<br>%{y} records<extra>" + name + "</extra>",
                )
            )
        fig.update_layout(barmode="overlay")
        fig.update_xaxes(title=f"{FEATURE_LABELS[numeric_feature]} ({FEATURE_UNITS.get(numeric_feature, '')})")
        fig.update_yaxes(title="Records")
        fig = style_figure(fig, height=380, showlegend=True)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with box_col:
        fig = go.Figure()
        for label, color, name in [
            (0, COLORS["sky"], "Not addicted"),
            (1, COLORS["navy"], "Addicted"),
        ]:
            subset = df.loc[df[TARGET_COLUMN] == label, numeric_feature]
            fig.add_trace(
                go.Box(
                    y=subset,
                    name=name,
                    marker_color=color,
                    boxpoints="outliers",
                    line=dict(width=1.5),
                    hovertemplate="%{y}<extra>" + name + "</extra>",
                )
            )
        fig.update_yaxes(title=FEATURE_LABELS[numeric_feature])
        fig.update_xaxes(title="")
        fig = style_figure(fig, height=380, showlegend=False)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    stats = (
        df.groupby(TARGET_COLUMN)[numeric_feature]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
    )
    stats["Class"] = stats[TARGET_COLUMN].map({0: "Not addicted", 1: "Addicted"})
    st.markdown(
        html_table(
            stats,
            columns=["Class", "count", "mean", "median", "std", "min", "max"],
            headers=["Class", "Count", "Mean", "Median", "Std. dev.", "Min", "Max"],
        ),
        unsafe_allow_html=True,
    )
    means = df.groupby(TARGET_COLUMN)[numeric_feature].mean()
    insight_box(
        f"For {FEATURE_LABELS[numeric_feature].lower()}, the mean is {means[0]:.2f} for the "
        f"not-addicted group and {means[1]:.2f} for the addicted group "
        f"(difference {means[1] - means[0]:+.2f}). "
        + (
            "The two distributions overlap heavily, so this feature carries little signal on its own."
            if abs(means[1] - means[0]) < 0.25 * max(df[numeric_feature].std(), 1e-9)
            else "The shift between classes is visible, which is consistent with the model's reliance on this feature."
        ),
        title="Class comparison",
    )

    st.write("")
    section_header(
        "Categorical feature distributions",
        "Counts and addiction rate for each category.",
        eyebrow="Categories",
    )
    categorical_feature = st.selectbox(
        "Choose a categorical feature",
        options=CATEGORICAL_FEATURES,
        format_func=lambda value: FEATURE_LABELS.get(value, value),
        index=0,
    )
    counts = pd.crosstab(df[categorical_feature], df[TARGET_COLUMN])
    fig = go.Figure()
    for label, color, name in [
        (0, COLORS["sky"], "Not addicted"),
        (1, COLORS["navy"], "Addicted"),
    ]:
        if label in counts.columns:
            fig.add_trace(
                go.Bar(
                    x=counts.index.astype(str),
                    y=counts[label],
                    name=name,
                    marker_color=color,
                    hovertemplate="%{x}<br>%{y:,} records<extra>" + name + "</extra>",
                )
            )
    fig.update_layout(barmode="group")
    fig.update_xaxes(title=FEATURE_LABELS[categorical_feature])
    fig.update_yaxes(title="Records")
    fig = style_figure(fig, height=360, showlegend=True)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    rate = (
        df.groupby(categorical_feature)[TARGET_COLUMN]
        .agg(["count", "mean"])
        .reset_index()
        .rename(columns={"count": "Records", "mean": "Addiction rate"})
    )
    rate["Addiction rate"] = (rate["Addiction rate"] * 100).round(1)
    rate.columns = ["Category", "Records", "Addiction rate (%)"]
    st.markdown(
        html_table(
            rate,
            columns=["Category", "Records", "Addiction rate (%)"],
            headers=["Category", "Records", "Addiction rate (%)"],
        ),
        unsafe_allow_html=True,
    )
    insight_box(
        "The addiction rate is almost identical across gender, stress level, and academic "
        "impact. These categorical variables therefore add little predictive value once the "
        "usage-volume features are included, which matches their low permutation importance.",
        title="Categorical signal",
    )

with tabs[2]:
    section_header(
        "Correlation structure",
        "Pearson correlation among numeric features and the binary target.",
        eyebrow="Relationships",
    )
    corr = df[NUMERIC_FEATURES + [TARGET_COLUMN]].corr(numeric_only=True)
    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            colorscale="Blues",
            zmin=-1,
            zmax=1,
            text=corr.round(2).values,
            texttemplate="%{text}",
            hovertemplate="%{y} vs %{x}<br>r = %{z:.2f}<extra></extra>",
            colorbar=dict(title="r", thickness=12),
        )
    )
    fig.update_xaxes(tickangle=-35)
    fig = style_figure(fig, height=560, showlegend=False, axes=False)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    target_corr = corr[TARGET_COLUMN].drop(TARGET_COLUMN).sort_values(ascending=False)
    top_three = target_corr.head(3)
    insight_box(
        "The strongest correlations with the target are "
        + ", ".join(f"{FEATURE_LABELS[name].lower()} (r = {value:.2f})" for name, value in top_three.items())
        + ". Daily and weekend screen time are also strongly correlated with each other, "
        "which is why their importance is shared in tree-based models.",
        title="Correlation with addiction",
    )

    st.write("")
    scatter_left, scatter_right = st.columns(2, gap="large")
    with scatter_left:
        fig = go.Figure()
        for label, color, name in [
            (0, COLORS["sky"], "Not addicted"),
            (1, COLORS["navy"], "Addicted"),
        ]:
            subset = df[df[TARGET_COLUMN] == label]
            fig.add_trace(
                go.Scatter(
                    x=subset["daily_screen_time_hours"],
                    y=subset["weekend_screen_time"],
                    mode="markers",
                    name=name,
                    marker=dict(color=color, size=5, opacity=0.48),
                    hovertemplate="Daily %{x:.2f}h<br>Weekend %{y:.2f}h<extra>" + name + "</extra>",
                )
            )
        fig.update_xaxes(title="Daily screen time (hours)")
        fig.update_yaxes(title="Weekend screen time (hours)")
        fig = style_figure(fig, height=400, showlegend=True, title="Daily vs weekend screen time")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with scatter_right:
        fig = go.Figure()
        for label, color, name in [
            (0, COLORS["sky"], "Not addicted"),
            (1, COLORS["navy"], "Addicted"),
        ]:
            subset = df[df[TARGET_COLUMN] == label]
            fig.add_trace(
                go.Scatter(
                    x=subset["social_media_hours"],
                    y=subset["daily_screen_time_hours"],
                    mode="markers",
                    name=name,
                    marker=dict(color=color, size=5, opacity=0.48),
                    hovertemplate="Social media %{x:.2f}h<br>Daily %{y:.2f}h<extra>" + name + "</extra>",
                )
            )
        fig.update_xaxes(title="Social media (hours/day)")
        fig.update_yaxes(title="Daily screen time (hours)")
        fig = style_figure(fig, height=400, showlegend=True, title="Social media vs daily screen time")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

with tabs[3]:
    section_header(
        "Data quality checks",
        "Missing values, duplicates, leakage, and outliers.",
        eyebrow="Quality control",
    )
    missing = df.isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0]
    if missing.empty:
        st.success("No missing values were found in any column.")
    else:
        missing_df = pd.DataFrame(
            {
                "Column": missing.index,
                "Missing": missing.values,
                "Share (%)": (missing.values / len(df) * 100).round(2),
            }
        )
        st.markdown(
            html_table(
                missing_df,
                columns=["Column", "Missing", "Share (%)"],
                headers=["Column", "Missing records", "Share of dataset (%)"],
            ),
            unsafe_allow_html=True,
        )
        st.caption(
            "Only addiction_level has missing values (819 records). It is excluded from the "
            "predictors because it is a direct ordinal encoding of the target."
        )

    st.write("")
    section_header(
        "Target leakage check",
        "addiction_level is almost a copy of the target and must not be used as a predictor.",
        eyebrow="Leakage",
    )
    leakage = pd.crosstab(df["addiction_level"].fillna("Missing"), df[TARGET_COLUMN])
    leakage.columns = ["Not addicted (0)", "Addicted (1)"]
    leakage = leakage.reset_index().rename(columns={"addiction_level": "addiction_level"})
    st.markdown(
        html_table(
            leakage,
            columns=["addiction_level", "Not addicted (0)", "Addicted (1)"],
            headers=["addiction_level", "Not addicted (0)", "Addicted (1)"],
        ),
        unsafe_allow_html=True,
    )
    insight_box(
        "Mild and Missing map only to label 0; Moderate and Severe map only to label 1. "
        "Keeping this column would let the model read the answer, so it is dropped before "
        "the train-test split.",
        title="Why the column is excluded",
    )

    st.write("")
    section_header(
        "Outlier analysis",
        "Interquartile-range (IQR) counts for each numeric feature.",
        eyebrow="Outliers",
    )
    outlier_rows = []
    for column in NUMERIC_FEATURES:
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((df[column] < lower) | (df[column] > upper)).sum())
        outlier_rows.append(
            {
                "Feature": FEATURE_LABELS[column],
                "Q1": q1,
                "Q3": q3,
                "Lower fence": lower,
                "Upper fence": upper,
                "Outliers": count,
                "Share (%)": round(count / len(df) * 100, 2),
            }
        )
    outlier_df = pd.DataFrame(outlier_rows).sort_values("Outliers", ascending=False)
    st.markdown(
        html_table(
            outlier_df,
            columns=["Feature", "Q1", "Q3", "Lower fence", "Upper fence", "Outliers", "Share (%)"],
            headers=["Feature", "Q1", "Q3", "Lower fence", "Upper fence", "Outliers", "Share (%)"],
        ),
        unsafe_allow_html=True,
    )
    st.caption(
        "The flagged values are plausible heavy-use observations, not impossible values. "
        "They were retained because tree-based models are robust to monotonic outliers and "
        "removing them would discard genuine high-usage participants. All app inputs are "
        "bounded by the observed dataset ranges."
    )
