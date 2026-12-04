"""Model comparison, evaluation, and fit-diagnosis page."""

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.artifacts import (
    load_classification_report,
    load_comparison,
    load_confusion_matrices,
    load_feature_importance,
    load_metadata,
    load_roc_curves,
)
from utils.config import COLORS
from utils.ui import (
    html_table,
    insight_box,
    page_header,
    render_kpis,
    section_header,
    status_pill,
    style_figure,
)

metadata = load_metadata()
comparison = load_comparison().sort_values("rank").reset_index(drop=True)
roc_curves = load_roc_curves()
confusion_matrices = load_confusion_matrices()
classification_report = load_classification_report()
importance = load_feature_importance()
best = metadata["best_model"]
test = best["test_metrics"]
train = best["train_metrics"]
best_name = best["name"]
best_matrix = np.array(confusion_matrices[best_name])

page_header(
    "Evaluation",
    "Model performance and fit diagnosis",
    "Every number on this page is produced by train.py from the held-out test set and "
    "5-fold cross-validation. Accuracy is reported, but model selection and fit diagnosis "
    "also use precision, recall, F1-score, and ROC-AUC.",
)

render_kpis(
    [
        {"label": "Accuracy", "value": f"{test['accuracy']:.3f}", "helper": "Correct classifications"},
        {"label": "Precision", "value": f"{test['precision']:.3f}", "helper": "Addicted predictions that were correct"},
        {"label": "Recall", "value": f"{test['recall']:.3f}", "helper": "Addicted cases that were found"},
        {"label": "F1-score", "value": f"{test['f1']:.3f}", "helper": "Balance of precision and recall"},
        {"label": "ROC-AUC", "value": f"{test['roc_auc']:.3f}", "helper": "Probability-ranking quality"},
    ]
)

st.write("")
insight_box(
    f"<strong>{html.escape(best_name)}</strong> is the final model. It was selected with "
    f"training-only evidence: the mean of 5-fold CV F1 and 5-fold CV ROC-AUC "
    f"(score {best['selection_score']:.3f}). The test set was kept out of model selection. "
    f"On the {metadata['split']['test_rows']:,} held-out records it reaches "
    f"{test['accuracy']:.1%} accuracy, {test['f1']:.1%} F1, and {test['roc_auc']:.1%} ROC-AUC.",
    title="Selection summary",
)

tabs = st.tabs(
    [
        "Model comparison",
        "ROC curves",
        "Confusion matrix",
        "Classification report",
        "Fit analysis",
        "Feature importance",
    ]
)

with tabs[0]:
    section_header(
        "All algorithms on the same split",
        "Six required algorithms plus the tuned Random Forest. Sorted by the composite cross-validation score.",
        eyebrow="Comparison table",
    )
    table = comparison.copy()
    table["rank"] = table["rank"].astype(str)
    table["fit_status"] = table["fit_status"].map(status_pill)
    st.markdown(
        html_table(
            table,
            columns=[
                "rank",
                "model",
                "selection_score",
                "accuracy_test",
                "precision_test",
                "recall_test",
                "f1_test",
                "roc_auc_test",
                "cv_f1_mean",
                "fit_status",
            ],
            headers=[
                "Rank",
                "Model",
                "Selection score",
                "Accuracy",
                "Precision",
                "Recall",
                "F1",
                "ROC-AUC",
                "CV F1",
                "Fit",
            ],
            html_columns={"fit_status"},
            best_mask=table["is_best"],
        ),
        unsafe_allow_html=True,
    )
    st.caption(
        "Selection score = 0.5 × 5-fold CV F1 + 0.5 × 5-fold CV ROC-AUC. "
        "The Decision Tree had a marginally higher CV F1 (0.9530 vs 0.9526) but a much "
        "weaker ROC-AUC (0.919 vs 0.989), so it was not selected."
    )

    plot_df = comparison.sort_values("selection_score", ascending=True)
    fig = go.Figure()
    for column, label, color in [
        ("accuracy_test", "Accuracy", COLORS["sky"]),
        ("f1_test", "F1-score", COLORS["blue"]),
        ("roc_auc_test", "ROC-AUC", COLORS["navy"]),
    ]:
        fig.add_trace(
            go.Bar(
                x=plot_df[column],
                y=plot_df["model"],
                orientation="h",
                name=label,
                marker_color=color,
                hovertemplate=f"{label}: %{{x:.3f}}<extra>%{{y}}</extra>",
            )
        )
    fig.update_xaxes(title="Test score", range=[0.80, 1.01])
    fig.update_yaxes(title="")
    fig.update_layout(barmode="group")
    fig = style_figure(fig, height=420, showlegend=True)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

with tabs[1]:
    section_header(
        "ROC curves",
        "A curve closer to the top-left corner indicates better separation between the two classes.",
        eyebrow="Discrimination",
    )
    fig = go.Figure()
    palette = ["#94A3B8", "#60A5FA", "#2563EB", "#1D4ED8", "#0B1F3A", "#7C3AED", "#0E9F6E"]
    for color, (name, curve) in zip(palette, roc_curves.items()):
        is_best = name == best_name
        fig.add_trace(
            go.Scatter(
                x=curve["fpr"],
                y=curve["tpr"],
                mode="lines",
                name=f"{name} (AUC {curve['auc']:.3f})",
                line=dict(color=color, width=2.6 if is_best else 1.4),
                opacity=1.0 if is_best else 0.78,
                hovertemplate="FPR %{x:.3f}<br>TPR %{y:.3f}<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random classifier",
            line=dict(color="#CBD5E1", width=1, dash="dash"),
            hoverinfo="skip",
        )
    )
    fig.update_xaxes(title="False positive rate", range=[0, 1])
    fig.update_yaxes(title="True positive rate", range=[0, 1.01])
    fig = style_figure(fig, height=500, showlegend=True)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    insight_box(
        f"The selected model has a test ROC-AUC of {test['roc_auc']:.3f}. This means that, "
        "for a randomly chosen addicted record and a randomly chosen non-addicted record, "
        "the model assigns a higher addiction probability to the addicted record about "
        f"{test['roc_auc']:.1%} of the time.",
        title="Reading ROC-AUC",
    )

with tabs[2]:
    section_header(
        f"Confusion matrix · {best_name}",
        "Counts on the 1,500 held-out records at the 0.50 decision threshold.",
        eyebrow="Error analysis",
    )
    tn, fp, fn, tp = best_matrix.ravel()
    text = [
        [f"{tn:,}<br>True negative", f"{fp:,}<br>False positive"],
        [f"{fn:,}<br>False negative", f"{tp:,}<br>True positive"],
    ]
    fig = go.Figure(
        go.Heatmap(
            z=best_matrix,
            x=["Predicted: not addicted", "Predicted: addicted"],
            y=["Actual: not addicted", "Actual: addicted"],
            colorscale=[[0, "#F8FAFC"], [0.5, "#93C5FD"], [1, "#0B1F3A"]],
            showscale=False,
            text=text,
            texttemplate="%{text}",
            hovertemplate="%{y}<br>%{x}<br>%{z:,} records<extra></extra>",
            textfont=dict(size=15, color="#0B1F3A"),
        )
    )
    fig.update_xaxes(title="Predicted label", side="bottom")
    fig.update_yaxes(title="Actual label", autorange="reversed")
    fig = style_figure(fig, height=430, showlegend=False, axes=False)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("True negatives", f"{tn:,}")
    c2.metric("False positives", f"{fp:,}")
    c3.metric("False negatives", f"{fn:,}")
    c4.metric("True positives", f"{tp:,}")
    insight_box(
        f"Of {tp + fn:,} addicted records in the test set, the model detected {tp:,} "
        f"({tp / (tp + fn):.1%}) and missed {fn:,}. Of {tn + fp:,} non-addicted records, "
        f"it correctly cleared {tn:,} and raised {fp:,} false alarms. This trade-off is "
        "consistent with the high precision and slightly lower recall in the report.",
        title="What the errors mean",
    )

with tabs[3]:
    section_header(
        "Classification report",
        "Per-class precision, recall, and F1-score on the held-out test set.",
        eyebrow="Detailed metrics",
    )
    report_rows = []
    for label in ["Not addicted", "Addicted", "macro avg", "weighted avg"]:
        if label not in classification_report:
            continue
        row = classification_report[label]
        report_rows.append(
            {
                "Class": label,
                "Precision": float(row["precision"]),
                "Recall": float(row["recall"]),
                "F1-score": float(row["f1-score"]),
                "Support": int(row["support"]),
            }
        )
    report_df = pd.DataFrame(report_rows)
    st.markdown(
        html_table(
            report_df,
            columns=["Class", "Precision", "Recall", "F1-score", "Support"],
            headers=["Class", "Precision", "Recall", "F1-score", "Support"],
        ),
        unsafe_allow_html=True,
    )
    st.caption(
        f"Overall accuracy: {classification_report.get('accuracy', test['accuracy']):.3f}. "
        "The positive class is 'Addicted'."
    )
    insight_box(
        f"Precision for the addicted class is {test['precision']:.3f}, meaning that when "
        "the model predicts addiction it is almost always correct. Recall is "
        f"{test['recall']:.3f}, so it still misses about {1 - test['recall']:.1%} of "
        "addicted records. In a screening context, recall is often the metric to watch.",
        title="Precision vs recall",
    )

with tabs[4]:
    section_header(
        "Training vs testing performance",
        "A large gap between training and test scores signals overfitting; low scores on both signals underfitting.",
        eyebrow="Fit diagnosis",
    )
    fit_table = comparison.copy()
    fit_table["fit_status"] = fit_table["fit_status"].map(status_pill)
    st.markdown(
        html_table(
            fit_table,
            columns=[
                "model",
                "f1_train",
                "f1_test",
                "train_test_f1_gap",
                "roc_auc_train",
                "roc_auc_test",
                "train_test_auc_gap",
                "cv_f1_mean",
                "fit_status",
            ],
            headers=[
                "Model",
                "Train F1",
                "Test F1",
                "F1 gap",
                "Train AUC",
                "Test AUC",
                "AUC gap",
                "CV F1",
                "Diagnosis",
            ],
            html_columns={"fit_status"},
            best_mask=fit_table["is_best"],
        ),
        unsafe_allow_html=True,
    )

    plot_df = comparison.sort_values("selection_score", ascending=True)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=plot_df["f1_train"],
            y=plot_df["model"],
            orientation="h",
            name="Training F1",
            marker_color=COLORS["sky"],
            hovertemplate="Training F1: %{x:.3f}<extra>%{y}</extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=plot_df["f1_test"],
            y=plot_df["model"],
            orientation="h",
            name="Test F1",
            marker_color=COLORS["navy"],
            hovertemplate="Test F1: %{x:.3f}<extra>%{y}</extra>",
        )
    )
    fig.update_xaxes(title="F1-score (addicted class)", range=[0.80, 1.01])
    fig.update_yaxes(title="")
    fig.update_layout(barmode="group")
    fig = style_figure(fig, height=440, showlegend=True)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    insight_box(
        f"<strong>{html.escape(best_name)} is a good fit with mild optimistic training bias.</strong> "
        f"Training F1 is {train['f1']:.3f} because a fully grown forest can fit the training "
        f"records, but test F1 is still {test['f1']:.3f} (gap {best['train_test_f1_gap']:.3f}) "
        f"and the ROC-AUC gap is only {best['train_test_auc_gap']:.3f}. Five-fold CV F1 is "
        f"{best['cv_f1_mean']:.3f} ± {best['cv_f1_std']:.3f}, so the result is stable rather "
        "than a lucky split.",
        title="Best model diagnosis",
    )

    definition_columns = st.columns(3)
    definitions = [
        (
            "Underfitting",
            "Training and test F1 are both below 0.80. The model is too simple and misses the pattern.",
        ),
        (
            "Overfitting",
            "The training-test F1 gap or ROC-AUC gap is above 0.05. The model memorises the training data.",
        ),
        (
            "Good fit",
            "Training and test scores are close, cross-validation is stable, and test performance is strong.",
        ),
    ]
    for column, (title, body) in zip(definition_columns, definitions):
        with column:
            st.markdown(
                f'<div class="sp-card"><h3>{html.escape(title)}</h3><p>{html.escape(body)}</p></div>',
                unsafe_allow_html=True,
            )

    st.write("")
    overfit_models = comparison[comparison["fit_status"].str.contains("Overfitting", case=False, na=False)]
    if not overfit_models.empty:
        names = ", ".join(overfit_models["model"].tolist())
        st.markdown(
            f"**Models flagged as overfitting:** {html.escape(names)}. "
            "The unpruned Decision Tree memorises the training set and its probability "
            "ranking degrades sharply on test data (ROC-AUC gap above 0.05). K-Nearest "
            "Neighbors shows a training-test F1 gap above 0.05. Logistic Regression, "
            "SVM, Gradient Boosting, and the tuned Random Forest are classified as good fits."
        )

with tabs[5]:
    section_header(
        "What drives the predictions",
        "Two complementary views: split-based importance inside the forest and permutation importance on the test set.",
        eyebrow="Feature importance",
    )
    chart_left, chart_right = st.columns(2, gap="large")

    with chart_left:
        top_model = importance.sort_values("model_importance_pct", ascending=True).tail(8)
        fig = go.Figure(
            go.Bar(
                x=top_model["model_importance_pct"],
                y=top_model["label"],
                orientation="h",
                marker_color=COLORS["blue"],
                hovertemplate="%{y}<br>%{x:.1f}% of split-based importance<extra></extra>",
            )
        )
        fig.update_xaxes(title="Share of model-based importance (%)")
        fig.update_yaxes(title="")
        fig = style_figure(fig, height=380, showlegend=False, title="Random Forest split importance")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with chart_right:
        top_perm = importance.sort_values("permutation_mean", ascending=True).tail(8)
        fig = go.Figure(
            go.Bar(
                x=top_perm["permutation_mean"],
                y=top_perm["label"],
                orientation="h",
                marker_color=COLORS["navy"],
                error_x=dict(type="data", array=top_perm["permutation_std"], color="#94A3B8", thickness=1.2),
                hovertemplate="%{y}<br>Mean F1 decrease: %{x:.4f}<extra></extra>",
            )
        )
        fig.update_xaxes(title="Mean decrease in test F1 when shuffled")
        fig.update_yaxes(title="")
        fig = style_figure(fig, height=380, showlegend=False, title="Permutation importance (test set)")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown(
        html_table(
            importance,
            columns=[
                "label",
                "model_importance_pct",
                "permutation_mean",
                "permutation_std",
            ],
            headers=[
                "Feature",
                "Split importance (%)",
                "Permutation mean",
                "Permutation std",
            ],
        ),
        unsafe_allow_html=True,
    )
    insight_box(
        "Daily screen time and social media use dominate both views. Weekend screen time "
        "has high split-based importance (about 20.7%) because the forest uses it in many "
        "splits, but its permutation importance is small: it is strongly correlated with "
        "daily screen time, so shuffling it alone removes little unique signal. The "
        "categorical and lifestyle variables contribute little once usage volume is known.",
        title="Interpretation",
    )
    st.caption(
        "Permutation importance measures how much the test F1 drops when one feature is "
        "randomly shuffled. Split importance counts how much a feature reduces impurity "
        "inside the forest; it can share credit between correlated features."
    )
