"""Dashboard / home page."""

import html

import plotly.graph_objects as go
import streamlit as st

from utils.artifacts import (
    load_comparison,
    load_dataset,
    load_feature_importance,
    load_metadata,
)
from utils.config import (
    COLORS,
    DATASET_SOURCE,
    DISCLAIMER,
    FEATURE_LABELS,
    PROJECT_SUBTITLE,
    PROJECT_TITLE,
)
from utils.ui import (
    donut_chart,
    hero,
    insight_box,
    render_kpis,
    section_header,
    status_pill,
    style_figure,
)

metadata = load_metadata()
comparison = load_comparison()
importance = load_feature_importance()
df = load_dataset()

best = metadata["best_model"]
test = best["test_metrics"]
train = best["train_metrics"]
split = metadata["split"]
target_counts = metadata["dataset"]["target_counts"]

hero(
    "Data Analysis Practicum (IS388) · Final Project",
    PROJECT_TITLE,
    PROJECT_SUBTITLE,
    [
        f"<strong>{metadata['dataset']['rows']:,}</strong> records",
        f"<strong>{metadata['dataset']['feature_count']}</strong> predictors",
        "<strong>6</strong> algorithms compared",
        f"<strong>{html.escape(best['name'])}</strong> selected",
    ],
)

render_kpis(
    [
        {
            "label": "Dataset records",
            "value": f"{metadata['dataset']['rows']:,}",
            "helper": "Kaggle smartphone usage dataset",
        },
        {
            "label": "Predictors used",
            "value": str(metadata["dataset"]["feature_count"]),
            "helper": "9 numeric · 3 categorical",
        },
        {
            "label": "Final model",
            "value": best["name"],
            "helper": "Selected by cross-validation",
        },
        {
            "label": "Test F1-score",
            "value": f"{test['f1']:.3f}",
            "helper": f"ROC-AUC {test['roc_auc']:.3f} · accuracy {test['accuracy']:.3f}",
        },
    ]
)

st.write("")

left, right = st.columns([1.55, 1], gap="large")

with left:
    section_header(
        "Project objective",
        "Estimate smartphone addiction risk from everyday usage and lifestyle patterns.",
        eyebrow="What this application does",
    )
    st.markdown(
        f"""
        <div class="sp-card">
            <p style="font-size:0.92rem;color:#475569;line-height:1.7;">
                Smartphone overuse can affect sleep, study, work, and wellbeing. This project
                uses the Kaggle <em>Smartphone Usage and Addiction Prediction</em> dataset to
                learn the relationship between usage habits and a binary addiction label.
                Six classification algorithms were trained on the same stratified split and
                compared with accuracy, precision, recall, F1-score, ROC-AUC, confusion
                matrices, and 5-fold cross-validation.
            </p>
            <p style="font-size:0.92rem;color:#475569;line-height:1.7;margin-top:12px;">
                The selected model is packaged with its preprocessing pipeline and served
                through this Streamlit application, so a new profile can be scored without
                retraining. The result is a screening estimate for learning purposes, not a
                clinical diagnosis.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    st.page_link(
        "views/prediction.py",
        label="Open the prediction form",
        icon=":material/arrow_forward:",
    )

with right:
    rows = [
        ("Accuracy", f"{test['accuracy']:.3f}"),
        ("Precision", f"{test['precision']:.3f}"),
        ("Recall", f"{test['recall']:.3f}"),
        ("F1-score", f"{test['f1']:.3f}"),
        ("ROC-AUC", f"{test['roc_auc']:.3f}"),
    ]
    rows_html = "".join(
        f'<tr><td class="muted">{label}</td><td style="text-align:right;font-weight:600;">{value}</td></tr>'
        for label, value in rows
    )
    st.markdown(
        f"""
        <div class="sp-card">
            <div class="card-kicker">Model snapshot</div>
            <h3>{html.escape(best['name'])}</h3>
            <p style="margin-bottom:12px;">300 trees · balanced class weights · 5-fold cross-validation</p>
            <table class="sp-table" style="font-size:0.82rem;">
                <tbody>{rows_html}</tbody>
            </table>
            <div style="margin-top:13px;">{status_pill(best['fit_status'])}</div>
            <p style="font-size:0.75rem;color:#94A3B8;margin-top:10px;line-height:1.5;">
                Held-out test set: {split['test_rows']:,} records. Training set: {split['train_rows']:,} records.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")
section_header(
    "How it works",
    "Three steps from a usage profile to an interpretable risk estimate.",
    eyebrow="Application flow",
)
step_columns = st.columns(3, gap="large")
steps = [
    (
        "01 · Describe",
        "Enter a usage profile",
        "Provide age, gender, screen time, social media, gaming, sleep, notifications, "
        "app opens, stress, and academic or work impact.",
    ),
    (
        "02 · Estimate",
        "Score the profile",
        "The saved preprocessing and Random Forest pipeline converts the inputs into "
        "a probability of belonging to the addicted class.",
    ),
    (
        "03 · Interpret",
        "Review the drivers",
        "A local sensitivity analysis shows which reported habits raise or lower the "
        "estimate relative to a typical profile in the training data.",
    ),
]
for column, (kicker, title, body) in zip(step_columns, steps):
    with column:
        st.markdown(
            f"""
            <div class="sp-card">
                <div class="step-number">{kicker}</div>
                <h3>{html.escape(title)}</h3>
                <p>{html.escape(body)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.write("")
section_header(
    "Dataset at a glance",
    "A quick look at the real records used for training and evaluation.",
    eyebrow="Data preview",
)
st.dataframe(
    df.head(6)[
        [
            "age",
            "gender",
            "daily_screen_time_hours",
            "social_media_hours",
            "weekend_screen_time",
            "stress_level",
            "addicted_label",
        ]
    ].rename(
        columns={
            **FEATURE_LABELS,
            "addicted_label": "Addiction label",
        }
    ),
    hide_index=True,
    use_container_width=True,
)
st.caption(
    f"First 6 of {metadata['dataset']['rows']:,} records. "
    "Target: addicted_label (0 = not addicted, 1 = addicted). "
    f"Source: [Kaggle dataset]({DATASET_SOURCE})."
)

st.write("")
chart_left, chart_right = st.columns([1, 1.35], gap="large")

with chart_left:
    fig = donut_chart(
        ["Not addicted", "Addicted"],
        [target_counts["0"], target_counts["1"]],
        [COLORS["sky"], COLORS["navy"]],
        title="Target class balance",
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

with chart_right:
    top = importance.sort_values("model_importance_pct", ascending=True).tail(6)
    fig = go.Figure(
        go.Bar(
            x=top["model_importance_pct"],
            y=top["label"],
            orientation="h",
            marker=dict(color=COLORS["blue"], line=dict(color="white", width=0.5)),
            text=[f"{value:.1f}%" for value in top["model_importance_pct"]],
            textposition="outside",
            hovertemplate="%{y}<br>%{x:.1f}% of split-based importance<extra></extra>",
        )
    )
    fig.update_xaxes(title="Share of model-based importance (%)", range=[0, max(top["model_importance_pct"]) * 1.22])
    fig.update_yaxes(title="")
    fig = style_figure(fig, height=320, showlegend=False, title="What the model relies on")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

top_unique = importance.sort_values("permutation_mean", ascending=False).head(2)
insight_box(
    f"Daily screen time and social media use are the strongest unique predictors: "
    f"shuffling either feature on the test set lowers F1 by about "
    f"{top_unique.iloc[0]['permutation_mean']:.3f} and {top_unique.iloc[1]['permutation_mean']:.3f} respectively. "
    "Weekend screen time also receives high split-based importance, but it is strongly "
    "correlated with daily screen time, so its unique contribution is smaller.",
    title="Signal in the data",
)

st.markdown(
    f'<p class="small-muted" style="margin-top:10px;">{html.escape(DISCLAIMER)}</p>',
    unsafe_allow_html=True,
)
