"""Single-profile prediction page."""

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.artifacts import load_metadata, load_model
from utils.config import (
    CATEGORICAL_OPTIONS,
    COLORS,
    DISCLAIMER,
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    FEATURE_UNITS,
    INPUT_RANGES,
    LABEL_NAMES,
)
from utils.prediction import (
    explanation_sentence,
    local_sensitivity,
    predict_one,
    top_sensitivity_factors,
)
from utils.ui import (
    html_table,
    page_header,
    section_header,
    status_pill,
    style_figure,
)

metadata = load_metadata()
model = load_model()
best = metadata["best_model"]
test = best["test_metrics"]
reference = metadata["reference_values"]

page_header(
    "Prediction",
    "Score a smartphone usage profile",
    "Enter the habits that were used to train the model. The saved preprocessing and "
    "Random Forest pipeline will estimate the probability that the profile belongs to "
    "the addicted class.",
)


def format_value(feature: str, value) -> str:
    if feature in FEATURE_UNITS:
        unit = FEATURE_UNITS[feature]
        if feature in {"notifications_per_day", "app_opens_per_day"}:
            return f"{int(value):,} {unit}"
        return f"{float(value):.1f} {unit}"
    return str(value)


with st.form("prediction_form", clear_on_submit=False):
    st.markdown('<div class="card-kicker">About you</div>', unsafe_allow_html=True)
    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        age = st.slider(
            "Age",
            min_value=INPUT_RANGES["age"]["min"],
            max_value=INPUT_RANGES["age"]["max"],
            value=INPUT_RANGES["age"]["default"],
            step=INPUT_RANGES["age"]["step"],
            help="Participant age in years.",
        )
    with col_b:
        gender = st.selectbox(
            "Gender",
            options=CATEGORICAL_OPTIONS["gender"],
            index=0,
            help="Self-reported gender category.",
        )

    st.markdown('<div class="card-kicker" style="margin-top:8px;">Daily smartphone habits</div>', unsafe_allow_html=True)
    col_c, col_d, col_e = st.columns(3, gap="large")
    with col_c:
        daily_screen_time = st.slider(
            "Daily screen time (hours)",
            min_value=float(INPUT_RANGES["daily_screen_time_hours"]["min"]),
            max_value=float(INPUT_RANGES["daily_screen_time_hours"]["max"]),
            value=float(INPUT_RANGES["daily_screen_time_hours"]["default"]),
            step=float(INPUT_RANGES["daily_screen_time_hours"]["step"]),
            format="%.1f",
            help="Average weekday smartphone screen time.",
        )
        social_media = st.slider(
            "Social media (hours/day)",
            min_value=float(INPUT_RANGES["social_media_hours"]["min"]),
            max_value=float(INPUT_RANGES["social_media_hours"]["max"]),
            value=float(INPUT_RANGES["social_media_hours"]["default"]),
            step=float(INPUT_RANGES["social_media_hours"]["step"]),
            format="%.1f",
            help="Average daily time spent on social media.",
        )
        work_study = st.slider(
            "Work / study (hours/day)",
            min_value=float(INPUT_RANGES["work_study_hours"]["min"]),
            max_value=float(INPUT_RANGES["work_study_hours"]["max"]),
            value=float(INPUT_RANGES["work_study_hours"]["default"]),
            step=float(INPUT_RANGES["work_study_hours"]["step"]),
            format="%.1f",
            help="Average daily time spent working or studying.",
        )
    with col_d:
        weekend_screen_time = st.slider(
            "Weekend screen time (hours)",
            min_value=float(INPUT_RANGES["weekend_screen_time"]["min"]),
            max_value=float(INPUT_RANGES["weekend_screen_time"]["max"]),
            value=float(INPUT_RANGES["weekend_screen_time"]["default"]),
            step=float(INPUT_RANGES["weekend_screen_time"]["step"]),
            format="%.1f",
            help="Average smartphone screen time on a weekend day.",
        )
        gaming = st.slider(
            "Gaming (hours/day)",
            min_value=float(INPUT_RANGES["gaming_hours"]["min"]),
            max_value=float(INPUT_RANGES["gaming_hours"]["max"]),
            value=float(INPUT_RANGES["gaming_hours"]["default"]),
            step=float(INPUT_RANGES["gaming_hours"]["step"]),
            format="%.1f",
            help="Average daily gaming time on the phone.",
        )
        sleep = st.slider(
            "Sleep (hours/night)",
            min_value=float(INPUT_RANGES["sleep_hours"]["min"]),
            max_value=float(INPUT_RANGES["sleep_hours"]["max"]),
            value=float(INPUT_RANGES["sleep_hours"]["default"]),
            step=float(INPUT_RANGES["sleep_hours"]["step"]),
            format="%.1f",
            help="Average nightly sleep duration.",
        )
    with col_e:
        notifications = st.slider(
            "Notifications per day",
            min_value=INPUT_RANGES["notifications_per_day"]["min"],
            max_value=INPUT_RANGES["notifications_per_day"]["max"],
            value=INPUT_RANGES["notifications_per_day"]["default"],
            step=INPUT_RANGES["notifications_per_day"]["step"],
            help="Push notifications received per day.",
        )
        app_opens = st.slider(
            "App opens per day",
            min_value=INPUT_RANGES["app_opens_per_day"]["min"],
            max_value=INPUT_RANGES["app_opens_per_day"]["max"],
            value=INPUT_RANGES["app_opens_per_day"]["default"],
            step=INPUT_RANGES["app_opens_per_day"]["step"],
            help="Times the phone is unlocked or an app is opened per day.",
        )

    st.markdown('<div class="card-kicker" style="margin-top:8px;">Engagement and impact</div>', unsafe_allow_html=True)
    col_f, col_g, col_h = st.columns(3, gap="large")
    with col_f:
        stress = st.selectbox(
            "Stress level",
            options=CATEGORICAL_OPTIONS["stress_level"],
            index=1,
            help="Self-reported stress level.",
        )
    with col_g:
        academic_impact = st.selectbox(
            "Academic / work impact",
            options=CATEGORICAL_OPTIONS["academic_work_impact"],
            index=0,
            help="Whether phone use is reported to affect academic or work performance.",
        )
    with col_h:
        st.write("")
        st.caption(
            "All inputs are required. The model uses the same 12 features that were "
            "available during training."
        )

    submitted = st.form_submit_button(
        "Estimate addiction risk",
        type="primary",
        use_container_width=True,
    )

user_input = {
    "age": int(age),
    "gender": gender,
    "daily_screen_time_hours": float(daily_screen_time),
    "social_media_hours": float(social_media),
    "gaming_hours": float(gaming),
    "work_study_hours": float(work_study),
    "sleep_hours": float(sleep),
    "notifications_per_day": int(notifications),
    "app_opens_per_day": int(app_opens),
    "weekend_screen_time": float(weekend_screen_time),
    "stress_level": stress,
    "academic_work_impact": academic_impact,
}

if not submitted:
    st.write("")
    info_left, info_right = st.columns([1.5, 1], gap="large")
    with info_left:
        section_header(
            "Before you submit",
            "The form mirrors the exact feature set used by the trained pipeline.",
            eyebrow="How to use this page",
        )
        st.markdown(
            """
            <div class="sp-card">
                <p style="font-size:0.9rem;color:#475569;line-height:1.7;">
                    Use your own recent habits, or a realistic profile you want to explore.
                    Keep the values within the ranges shown in the form: they match the
                    minimum and maximum values observed in the Kaggle dataset. After you
                    submit, the page shows the predicted class, the estimated probability,
                    and a local sensitivity analysis that compares your inputs with a
                    typical training profile.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<p class="small-muted" style="margin-top:10px;">{html.escape(DISCLAIMER)}</p>',
            unsafe_allow_html=True,
        )
    with info_right:
        st.markdown(
            f"""
            <div class="sp-card">
                <div class="card-kicker">Model card</div>
                <h3>{html.escape(best['name'])}</h3>
                <p>Preprocessing + classifier saved as one pipeline.</p>
                <table class="sp-table" style="font-size:0.8rem;margin-top:10px;">
                    <tbody>
                        <tr><td class="muted">Test accuracy</td><td style="text-align:right;font-weight:600;">{test['accuracy']:.3f}</td></tr>
                        <tr><td class="muted">Test F1-score</td><td style="text-align:right;font-weight:600;">{test['f1']:.3f}</td></tr>
                        <tr><td class="muted">Test ROC-AUC</td><td style="text-align:right;font-weight:600;">{test['roc_auc']:.3f}</td></tr>
                        <tr><td class="muted">Decision threshold</td><td style="text-align:right;font-weight:600;">0.50</td></tr>
                    </tbody>
                </table>
                <div style="margin-top:12px;">{status_pill(best['fit_status'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

else:
    result = predict_one(model, user_input)
    sensitivity = local_sensitivity(model, user_input, reference)
    factors = top_sensitivity_factors(sensitivity)
    probability = result["probability"]
    probability_pct = probability * 100
    result_class = "high" if result["label"] == 1 else "low"
    bar_color = COLORS["danger"] if result["label"] == 1 else COLORS["success"]
    band_pill_class = "bad" if result["label"] == 1 else "good"

    st.write("")
    section_header(
        "Prediction result",
        "The estimate below comes from the saved pipeline and the exact inputs you submitted.",
        eyebrow="Model output",
    )

    st.markdown(
        f"""
        <div class="result-card {result_class}">
            <div class="result-kicker">Estimated classification</div>
            <div class="result-title">{html.escape(result['label_name'])}</div>
            <div class="result-prob">{probability:.1%}</div>
            <div class="result-note">{html.escape(explanation_sentence(result))}</div>
            <div class="result-band"><span class="pill {band_pill_class}">{html.escape(result['risk_band'])}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    gauge_col, meaning_col = st.columns([1, 1.25], gap="large")
    with gauge_col:
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=probability_pct,
                number={"suffix": "%", "font": {"size": 40, "color": "#0B1F3A"}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 0, "tickcolor": "#94A3B8"},
                    "bar": {"color": bar_color, "thickness": 0.30},
                    "bgcolor": "white",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 35], "color": "#E7F7F1"},
                        {"range": [35, 55], "color": "#FEF3C7"},
                        {"range": [55, 75], "color": "#FFEDD5"},
                        {"range": [75, 100], "color": "#FDECEC"},
                    ],
                    "threshold": {
                        "line": {"color": "#0B1F3A", "width": 3},
                        "thickness": 0.75,
                        "value": 50,
                    },
                },
                title={"text": "Estimated probability of addiction", "font": {"size": 13, "color": "#64748B"}},
            )
        )
        gauge = style_figure(gauge, height=300, showlegend=False, axes=False)
        st.plotly_chart(gauge, use_container_width=True, config={"displayModeBar": False})
        st.caption("The dark marker at 50% is the classification threshold.")

    with meaning_col:
        st.markdown(
            f"""
            <div class="sp-card">
                <div class="card-kicker">What this means</div>
                <h3>{html.escape(result['risk_band'])}</h3>
                <p style="margin-bottom:10px;">{html.escape(result['risk_text'])}</p>
                <table class="sp-table" style="font-size:0.82rem;">
                    <tbody>
                        <tr><td class="muted">Predicted class</td><td style="text-align:right;font-weight:600;">{html.escape(result['label_name'])}</td></tr>
                        <tr><td class="muted">Probability</td><td style="text-align:right;font-weight:600;">{probability:.1%}</td></tr>
                        <tr><td class="muted">Risk band</td><td style="text-align:right;font-weight:600;">{html.escape(result['risk_band'])}</td></tr>
                        <tr><td class="muted">Model</td><td style="text-align:right;font-weight:600;">{html.escape(best['name'])}</td></tr>
                    </tbody>
                </table>
                <p style="font-size:0.76rem;color:#94A3B8;margin-top:12px;line-height:1.5;">
                    Base rate in the training data: {metadata['dataset']['target_shares_pct']['1']:.1f}% addicted.
                    The label and the probability should be read together; a 0.52 estimate is
                    much less decisive than a 0.95 estimate.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    section_header(
        "Factors behind this estimate",
        "Local sensitivity: each bar shows how the probability changes when one input is replaced by the dataset-typical value.",
        eyebrow="Interpretation",
    )

    factors_sorted = factors.sort_values("delta")
    colors = [COLORS["danger"] if value > 0 else COLORS["success"] for value in factors_sorted["delta"]]
    factor_fig = go.Figure(
        go.Bar(
            x=factors_sorted["delta"] * 100,
            y=factors_sorted["label"],
            orientation="h",
            marker=dict(color=colors),
            customdata=[
                [format_value(row["feature"], row["user_value"]), format_value(row["feature"], row["typical_value"])]
                for _, row in factors_sorted.iterrows()
            ],
            hovertemplate=(
                "%{y}<br>Your value: %{customdata[0]}"
                "<br>Typical value: %{customdata[1]}"
                "<br>Change: %{x:+.1f} percentage points<extra></extra>"
            ),
        )
    )
    factor_fig.add_vline(x=0, line_width=1, line_color="#94A3B8")
    factor_fig.update_xaxes(title="Change in estimated probability (percentage points)")
    factor_fig.update_yaxes(title="")
    factor_fig = style_figure(factor_fig, height=330, showlegend=False)
    st.plotly_chart(factor_fig, use_container_width=True, config={"displayModeBar": False})
    st.caption(
        "Positive bars mean the reported value raises the estimate relative to a typical "
        "training profile; negative bars lower it. This is a sensitivity check, not a causal effect."
    )

    display = factors.copy()
    display["Your value"] = [
        format_value(row["feature"], row["user_value"]) for _, row in display.iterrows()
    ]
    display["Typical value"] = [
        format_value(row["feature"], row["typical_value"]) for _, row in display.iterrows()
    ]
    display["Effect"] = [f"{value * 100:+.1f} pp" for value in display["delta"]]
    display["Direction"] = [
        f'<span class="pill {"bad" if value > 0 else "good"}">{html.escape(direction)}</span>'
        for value, direction in zip(display["delta"], display["direction"])
    ]
    st.markdown(
        html_table(
            display,
            columns=["label", "Your value", "Typical value", "Effect", "Direction"],
            headers=["Factor", "Your value", "Typical value", "Effect", "Direction"],
            html_columns={"Direction"},
        ),
        unsafe_allow_html=True,
    )

    with st.expander("View all inputs and dataset-typical values"):
        full = sensitivity.copy()
        full["Your value"] = [
            format_value(row["feature"], row["user_value"]) for _, row in full.iterrows()
        ]
        full["Typical value"] = [
            format_value(row["feature"], row["typical_value"]) for _, row in full.iterrows()
        ]
        full["Effect"] = [f"{value * 100:+.1f} pp" for value in full["delta"]]
        st.markdown(
            html_table(
                full,
                columns=["label", "Your value", "Typical value", "Effect"],
                headers=["Feature", "Your value", "Typical value", "Effect"],
            ),
            unsafe_allow_html=True,
        )

    st.write("")
    section_header(
        "Suggested next steps",
        "General, non-clinical suggestions based on the estimated risk band.",
        eyebrow="Practical guidance",
    )
    if result["label"] == 1:
        guidance = [
            "Review the two or three factors with the largest positive bars and decide which ones are realistic to change first.",
            "Protect sleep and study or work time by scheduling phone-free blocks and disabling non-essential notifications.",
            "If phone use is interfering with daily life, consider speaking with a counselor or health professional.",
        ]
    else:
        guidance = [
            "The reported pattern is closer to the non-addicted group; keep the habits that are working for you.",
            "Continue monitoring daily and weekend screen time, especially during busy academic periods.",
            "If your usage rises sharply, re-run the profile to see how the estimate changes.",
        ]
    for item in guidance:
        st.markdown(f"- {item}")

    st.markdown(
        f'<p class="small-muted" style="margin-top:14px;">{html.escape(DISCLAIMER)}</p>',
        unsafe_allow_html=True,
    )
