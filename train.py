"""Train, evaluate, compare, and export the smartphone addiction models.

Run from the project root:

    python train.py

The script writes the fitted pipeline, comparison tables, evaluation metrics,
and figures used by the Streamlit application. Every number displayed in the
app is produced here from the real Kaggle dataset.
"""

from __future__ import annotations

import json
import time
import warnings
from datetime import datetime, timezone

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from utils.config import (
    BEST_MODEL_PATH,
    CATEGORICAL_FEATURES,
    CLASSIFICATION_REPORT_PATH,
    COLORS,
    COMPARISON_PATH,
    CONFUSION_MATRICES_PATH,
    CV_FOLDS,
    DATA_PATH,
    DATASET_FILE,
    DATASET_NAME,
    DATASET_SOURCE,
    ENCODED_IMPORTANCE_PATH,
    FEATURE_COLUMNS,
    FEATURE_IMPORTANCE_PATH,
    FEATURE_LABELS,
    FIGURES_DIR,
    LABEL_NAMES,
    LEAKAGE_COLUMNS,
    METADATA_PATH,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    ROC_CURVES_PATH,
    TARGET_COLUMN,
    TEST_PREDICTIONS_PATH,
    TEST_SIZE,
    TRAINING_LOG_PATH,
    TUNING_FOLDS,
)
from utils.preprocessing import (
    build_preprocessor,
    clean_data,
    dataset_overview,
    get_transformed_feature_names,
    load_data,
    make_train_test_split,
    original_feature_from_encoded,
    split_features_target,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

RNG = np.random.default_rng(RANDOM_STATE)
LOG_LINES: list[str] = []


def log(message: str) -> None:
    stamp = datetime.now().strftime("%H:%M:%S")
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    LOG_LINES.append(line)


def to_python(value):
    """Convert numpy/pandas scalars to JSON-serialisable Python values."""
    if isinstance(value, dict):
        return {str(k): to_python(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_python(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return value


def configure_plots() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": COLORS["border"],
            "axes.labelcolor": "#334155",
            "text.color": "#0F172A",
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.8,
            "savefig.bbox": "tight",
        }
    )


def save_figure(fig, filename: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / filename, dpi=170, facecolor="white")
    plt.close(fig)


def eda_summary(df: pd.DataFrame) -> dict:
    target_counts = df[TARGET_COLUMN].value_counts().sort_index()
    numeric_stats = df[NUMERIC_FEATURES].describe().T
    categorical_stats = {
        column: {
            "counts": df[column].value_counts().to_dict(),
            "shares": (df[column].value_counts(normalize=True) * 100).round(2).to_dict(),
        }
        for column in CATEGORICAL_FEATURES
    }
    correlations = (
        df[NUMERIC_FEATURES + [TARGET_COLUMN]]
        .corr(numeric_only=True)[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .sort_values(ascending=False)
    )
    group_means = df.groupby(TARGET_COLUMN)[NUMERIC_FEATURES].mean().T
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "feature_count": len(FEATURE_COLUMNS),
        "target_counts": {int(k): int(v) for k, v in target_counts.items()},
        "target_shares_pct": {
            int(k): round(float(v) * 100, 2) for k, v in df[TARGET_COLUMN].value_counts(normalize=True).sort_index().items()
        },
        "missing": {column: int(value) for column, value in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_describe": numeric_stats.round(3).to_dict(orient="index"),
        "categorical": categorical_stats,
        "correlations_with_target": {k: round(float(v), 4) for k, v in correlations.items()},
        "group_means_by_target": group_means.round(3).to_dict(orient="index"),
        "leakage_check": {
            "column": "addiction_level",
            "reason": (
                "addiction_level is a direct ordinal encoding of addicted_label "
                "(None/Mild -> 0, Moderate/Severe -> 1) and has 819 missing values. "
                "It is excluded from the predictors to prevent target leakage."
            ),
            "crosstab": {
                str(level): {str(label): int(count) for label, count in row.items()}
                for level, row in pd.crosstab(
                    df["addiction_level"].fillna("Missing"), df[TARGET_COLUMN]
                ).iterrows()
            },
        },
    }


def save_eda_figures(df: pd.DataFrame, summary: dict) -> None:
    log("Generating EDA figures ...")

    # 1. Target distribution
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    labels = [LABEL_NAMES[int(i)] for i in counts.index]
    bars = ax.bar(labels, counts.values, color=[COLORS["blue"], COLORS["navy"]], width=0.55)
    total = counts.sum()
    for bar, value in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.012,
            f"{value:,}\n({value / total:.1%})",
            ha="center",
            va="bottom",
            fontsize=10,
            color="#0F172A",
        )
    ax.set_ylim(0, counts.max() * 1.22)
    ax.set_ylabel("Number of records")
    ax.set_title("Target distribution: addicted_label")
    ax.grid(axis="x", visible=False)
    save_figure(fig, "target_distribution.png")

    # 2. Missing values
    missing = df.isna().sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    sns.barplot(x=missing.values, y=missing.index, color=COLORS["sky"], ax=ax)
    for index, value in enumerate(missing.values):
        if value:
            ax.text(value + 8, index, f"{value:,}", va="center", fontsize=9)
    ax.set_title("Missing values by column")
    ax.set_xlabel("Missing records")
    ax.set_ylabel("")
    ax.set_xlim(0, max(missing.max() * 1.18, 10))
    save_figure(fig, "missing_values.png")

    # 3. Correlation heatmap
    corr = df[NUMERIC_FEATURES + [TARGET_COLUMN]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10.8, 8.2))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=-1,
        vmax=1,
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"shrink": 0.78},
        ax=ax,
    )
    ax.set_title("Correlation matrix of numeric features and target")
    plt.xticks(rotation=40, ha="right")
    plt.yticks(rotation=0)
    save_figure(fig, "correlation_heatmap.png")

    # 4. Numeric distributions by class
    fig, axes = plt.subplots(3, 3, figsize=(14, 10.5))
    axes = axes.ravel()
    for ax, column in zip(axes, NUMERIC_FEATURES):
        bins = np.linspace(df[column].min(), df[column].max(), 28)
        for label, color, name in [
            (0, COLORS["sky"], "Not addicted"),
            (1, COLORS["navy"], "Addicted"),
        ]:
            subset = df.loc[df[TARGET_COLUMN] == label, column]
            ax.hist(subset, bins=bins, alpha=0.62, color=color, label=name, edgecolor="white", linewidth=0.4)
        ax.set_title(FEATURE_LABELS[column], fontsize=10.5)
        ax.set_ylabel("Count")
        ax.legend(fontsize=7.5, frameon=False)
    fig.suptitle("Numeric feature distributions by addiction class", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_figure(fig, "numeric_distributions.png")

    # 5. Categorical distributions
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, column in zip(axes, CATEGORICAL_FEATURES):
        table = pd.crosstab(df[column], df[TARGET_COLUMN])
        table.columns = [LABEL_NAMES[int(c)] for c in table.columns]
        table.plot(
            kind="bar",
            ax=ax,
            color=[COLORS["sky"], COLORS["navy"]],
            width=0.72,
            edgecolor="white",
        )
        ax.set_title(FEATURE_LABELS[column], fontsize=11)
        ax.set_xlabel("")
        ax.set_ylabel("Records")
        ax.tick_params(axis="x", rotation=0)
        ax.legend(fontsize=7.5, frameon=False, title=None)
    fig.suptitle("Categorical feature distribution by class", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_figure(fig, "categorical_distributions.png")

    # 6. Boxplots by class
    fig, axes = plt.subplots(3, 3, figsize=(14, 10.5))
    axes = axes.ravel()
    for ax, column in zip(axes, NUMERIC_FEATURES):
        sns.boxplot(
            data=df,
            x=TARGET_COLUMN,
            y=column,
            hue=TARGET_COLUMN,
            palette={0: COLORS["sky"], 1: COLORS["navy"]},
            width=0.48,
            ax=ax,
            legend=False,
        )
        ax.set_title(FEATURE_LABELS[column], fontsize=10.5)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticks([0, 1], ["Not addicted", "Addicted"], fontsize=8.5)
    fig.suptitle("Outlier and spread check by addiction class", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_figure(fig, "boxplots_by_class.png")

    # 7. Scatter: daily vs weekend screen time
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    for label, color, name in [
        (0, COLORS["sky"], "Not addicted"),
        (1, COLORS["navy"], "Addicted"),
    ]:
        subset = df[df[TARGET_COLUMN] == label]
        ax.scatter(
            subset["daily_screen_time_hours"],
            subset["weekend_screen_time"],
            s=18,
            alpha=0.45,
            color=color,
            label=name,
            edgecolors="none",
        )
    ax.set_xlabel("Daily screen time (hours)")
    ax.set_ylabel("Weekend screen time (hours)")
    ax.set_title("Daily vs weekend screen time by addiction class")
    ax.legend(frameon=False)
    save_figure(fig, "scatter_usage.png")

    # 8. Leakage check
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    table = pd.crosstab(df["addiction_level"].fillna("Missing"), df[TARGET_COLUMN])
    table.columns = [LABEL_NAMES[int(c)] for c in table.columns]
    table.plot(kind="bar", stacked=True, color=[COLORS["sky"], COLORS["navy"]], ax=ax, edgecolor="white")
    ax.set_title("Why addiction_level is excluded (target leakage)")
    ax.set_xlabel("addiction_level")
    ax.set_ylabel("Records")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(frameon=False, fontsize=8)
    save_figure(fig, "leakage_check.png")

    log("EDA figures saved.")


def build_models() -> dict[str, Pipeline]:
    """Define the six required algorithms with leakage-safe pipelines."""
    definitions = {
        "logistic_regression": (
            "Logistic Regression",
            LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
        "decision_tree": (
            "Decision Tree",
            DecisionTreeClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
        "random_forest": (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=400,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        "knn": (
            "K-Nearest Neighbors",
            KNeighborsClassifier(
                n_neighbors=15,
                weights="distance",
                n_jobs=-1,
            ),
        ),
        "svm": (
            "Support Vector Machine",
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                probability=True,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
        "gradient_boosting": (
            "Gradient Boosting",
            GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                random_state=RANDOM_STATE,
            ),
        ),
    }

    return {
        key: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", classifier),
            ]
        )
        for key, (_, classifier) in definitions.items()
    }


def model_display_names() -> dict[str, str]:
    return {
        "logistic_regression": "Logistic Regression",
        "decision_tree": "Decision Tree",
        "random_forest": "Random Forest",
        "knn": "K-Nearest Neighbors",
        "svm": "Support Vector Machine",
        "gradient_boosting": "Gradient Boosting",
        "random_forest_tuned": "Random Forest (Tuned)",
    }


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def diagnose_fit(
    train_f1: float,
    test_f1: float,
    cv_f1: float,
    cv_std: float,
    train_auc: float,
    test_auc: float,
) -> dict:
    """Classify the fit using F1, ROC-AUC, and cross-validation consistency.

    Accuracy alone is not used. F1 is the primary metric because the positive
    class (addicted) is the class the application is meant to identify, and
    ROC-AUC is used as a second signal because the app reports probabilities.
    """
    f1_gap = train_f1 - test_f1
    auc_gap = train_auc - test_auc
    if train_f1 < 0.80 and test_f1 < 0.80:
        status = "Underfitting"
        explanation = (
            f"Both training F1 ({train_f1:.3f}) and test F1 ({test_f1:.3f}) are below 0.80. "
            "The model is too simple to capture the pattern in the data."
        )
    elif f1_gap > 0.05 or auc_gap > 0.05:
        status = "Overfitting"
        reason = []
        if f1_gap > 0.05:
            reason.append(f"training F1 is {f1_gap:.3f} higher than test F1")
        if auc_gap > 0.05:
            reason.append(f"training ROC-AUC is {auc_gap:.3f} higher than test ROC-AUC")
        explanation = (
            f"The model memorises the training data: {' and '.join(reason)}. "
            "Its performance on unseen records is therefore less reliable."
        )
    else:
        status = "Good fit"
        explanation = (
            f"Training F1 ({train_f1:.3f}) and test F1 ({test_f1:.3f}) differ by only {f1_gap:.3f}; "
            f"the ROC-AUC gap is {auc_gap:.3f}, and 5-fold CV F1 is {cv_f1:.3f} +/- {cv_std:.3f}. "
            "Performance is stable across unseen data."
        )
    return {
        "status": status,
        "train_test_f1_gap": float(f1_gap),
        "train_test_auc_gap": float(auc_gap),
        "cv_f1": float(cv_f1),
        "cv_f1_std": float(cv_std),
        "explanation": explanation,
    }


def evaluate_pipeline(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    train_pred = pipeline.predict(X_train)
    test_pred = pipeline.predict(X_test)
    train_prob = pipeline.predict_proba(X_train)[:, 1]
    test_prob = pipeline.predict_proba(X_test)[:, 1]
    return {
        "train": evaluate_predictions(y_train, train_pred, train_prob),
        "test": evaluate_predictions(y_test, test_pred, test_prob),
        "train_pred": train_pred,
        "test_pred": test_pred,
        "test_prob": test_prob,
        "confusion_matrix": confusion_matrix(y_test, test_pred).tolist(),
        "classification_report": classification_report(
            y_test, test_pred, target_names=["Not addicted", "Addicted"], output_dict=True, zero_division=0
        ),
        "roc_curve": {
            "fpr": roc_curve(y_test, test_prob)[0].tolist(),
            "tpr": roc_curve(y_test, test_prob)[1].tolist(),
        },
    }


def cross_validate_pipeline(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series, folds: int) -> dict:
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise",
    )
    return {
        metric: {
            "mean": float(np.mean(results[f"test_{metric}"])),
            "std": float(np.std(results[f"test_{metric}"])),
        }
        for metric in scoring
    }


def feature_importance_tables(best_pipeline: Pipeline, X_test, y_test) -> tuple[pd.DataFrame, pd.DataFrame]:
    preprocessor = best_pipeline.named_steps["preprocessor"]
    classifier = best_pipeline.named_steps["classifier"]
    encoded_names = get_transformed_feature_names(preprocessor)

    model_values = None
    if hasattr(classifier, "feature_importances_"):
        model_values = np.asarray(classifier.feature_importances_, dtype=float)
    elif hasattr(classifier, "coef_"):
        model_values = np.abs(np.asarray(classifier.coef_, dtype=float)).ravel()

    encoded_table = pd.DataFrame()
    if model_values is not None and len(model_values) == len(encoded_names):
        encoded_table = pd.DataFrame(
            {
                "encoded_feature": encoded_names,
                "source_feature": [original_feature_from_encoded(name) for name in encoded_names],
                "importance": model_values,
            }
        )
        encoded_table = encoded_table.sort_values("importance", ascending=False).reset_index(drop=True)
        encoded_table["importance_pct"] = (
            encoded_table["importance"] / encoded_table["importance"].sum() * 100
        ).round(2)

    log("Computing permutation importance on the test set ...")
    permutation = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        scoring="f1",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    aggregated = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "permutation_mean": permutation.importances_mean,
            "permutation_std": permutation.importances_std,
        }
    )
    aggregated["label"] = aggregated["feature"].map(FEATURE_LABELS)

    if not encoded_table.empty:
        model_agg = (
            encoded_table.groupby("source_feature", as_index=False)["importance"]
            .sum()
            .rename(columns={"source_feature": "feature", "importance": "model_importance"})
        )
        aggregated = aggregated.merge(model_agg, on="feature", how="left")
        aggregated["model_importance_pct"] = (
            aggregated["model_importance"] / aggregated["model_importance"].sum() * 100
        ).round(2)
    else:
        aggregated["model_importance"] = np.nan
        aggregated["model_importance_pct"] = np.nan

    aggregated = aggregated.sort_values("permutation_mean", ascending=False).reset_index(drop=True)
    return aggregated, encoded_table


def save_model_figures(
    comparison: pd.DataFrame,
    roc_curves: dict,
    confusion_matrices: dict,
    best_key: str,
    best_name: str,
    importance: pd.DataFrame,
) -> None:
    log("Generating model evaluation figures ...")

    # Model comparison: test accuracy, F1, ROC-AUC
    plot_df = comparison.sort_values("cv_f1_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    y_pos = np.arange(len(plot_df))
    height = 0.25
    ax.barh(y_pos - height, plot_df["accuracy_test"], height=height, color=COLORS["sky"], label="Accuracy")
    ax.barh(y_pos, plot_df["f1_test"], height=height, color=COLORS["blue"], label="F1-score")
    ax.barh(y_pos + height, plot_df["roc_auc_test"], height=height, color=COLORS["navy"], label="ROC-AUC")
    ax.set_yticks(y_pos, plot_df["model"])
    ax.set_xlim(0.70, 1.0)
    ax.set_xlabel("Test score")
    ax.set_title("Model comparison on the held-out test set")
    ax.legend(frameon=False, loc="lower right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7.2, padding=2)
    save_figure(fig, "model_comparison.png")

    # Train vs test F1
    plot_df = comparison.sort_values("cv_f1_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    y_pos = np.arange(len(plot_df))
    ax.barh(y_pos - 0.19, plot_df["f1_train"], height=0.36, color=COLORS["sky"], label="Training F1")
    ax.barh(y_pos + 0.19, plot_df["f1_test"], height=0.36, color=COLORS["navy"], label="Test F1")
    ax.set_yticks(y_pos, plot_df["model"])
    ax.set_xlim(0.70, 1.02)
    ax.set_xlabel("F1-score (addicted class)")
    ax.set_title("Training vs testing F1: fit diagnosis")
    ax.legend(frameon=False, loc="lower right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7.2, padding=2)
    save_figure(fig, "train_vs_test.png")

    # CV F1 with error bars
    plot_df = comparison.sort_values("cv_f1_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(10.6, 5.8))
    ax.errorbar(
        plot_df["cv_f1_mean"],
        np.arange(len(plot_df)),
        xerr=plot_df["cv_f1_std"],
        fmt="o",
        color=COLORS["navy"],
        ecolor=COLORS["sky"],
        elinewidth=2,
        capsize=4,
        markersize=7,
    )
    ax.set_yticks(np.arange(len(plot_df)), plot_df["model"])
    ax.set_xlabel("5-fold cross-validation F1-score")
    ax.set_title("Cross-validation stability on the training set")
    ax.set_xlim(max(0.70, plot_df["cv_f1_mean"].min() - 0.06), min(1.0, plot_df["cv_f1_mean"].max() + 0.04))
    for index, value in enumerate(plot_df["cv_f1_mean"]):
        ax.text(value, index + 0.16, f"{value:.3f}", ha="center", fontsize=8)
    save_figure(fig, "cv_f1.png")

    # ROC curves
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    palette = [
        "#94A3B8",
        "#60A5FA",
        "#2563EB",
        "#1D4ED8",
        "#0B1F3A",
        "#7C3AED",
        "#0E9F6E",
    ]
    for color, (name, curve) in zip(palette, roc_curves.items()):
        ax.plot(
            curve["fpr"],
            curve["tpr"],
            label=f"{name} (AUC = {curve['auc']:.3f})",
            linewidth=2.0 if name == best_name else 1.35,
            color=color,
            alpha=1.0 if name == best_name else 0.8,
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#CBD5E1", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on the held-out test set")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save_figure(fig, "roc_curves.png")

    # Confusion matrix for the best model
    matrix = np.array(confusion_matrices[best_name])
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=",d",
        cmap="Blues",
        cbar=False,
        square=True,
        linewidths=1,
        linecolor="white",
        xticklabels=["Not addicted", "Addicted"],
        yticklabels=["Not addicted", "Addicted"],
        ax=ax,
        annot_kws={"fontsize": 13, "fontweight": "bold"},
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title(f"Confusion matrix: {best_name}")
    save_figure(fig, "confusion_matrix_best.png")

    # Feature importance
    top = importance.head(10).sort_values("permutation_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(9.4, 5.8))
    colors = [COLORS["sky"] if value < top["permutation_mean"].max() else COLORS["blue"] for value in top["permutation_mean"]]
    ax.barh(top["label"], top["permutation_mean"], color=colors, xerr=top["permutation_std"], capsize=3, ecolor=COLORS["slate"])
    ax.set_xlabel("Mean decrease in test F1 when the feature is shuffled")
    ax.set_title(f"Permutation feature importance: {best_name}")
    ax.grid(axis="y", visible=False)
    save_figure(fig, "feature_importance.png")

    log("Model evaluation figures saved.")


def main() -> None:
    start_time = time.time()
    configure_plots()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    log("Loading dataset ...")
    raw = load_data(DATA_PATH)
    df = clean_data(raw)
    overview = dataset_overview(df)
    log(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    log(f"Target distribution: {overview['target_counts']}")
    log(f"Duplicate rows after cleaning: {overview['duplicate_rows']}")

    summary = eda_summary(df)
    save_eda_figures(df, summary)

    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = make_train_test_split(X, y)
    log(f"Train rows: {len(X_train):,} | Test rows: {len(X_test):,} | Features: {X.shape[1]}")

    models = build_models()
    names = model_display_names()
    results: list[dict] = []
    fitted: dict[str, Pipeline] = {}
    roc_curves: dict[str, dict] = {}
    confusion_matrices: dict[str, list] = {}

    for key, pipeline in models.items():
        name = names[key]
        log(f"Training {name} ...")
        fold_start = time.time()
        cv_scores = cross_validate_pipeline(pipeline, X_train, y_train, CV_FOLDS)
        log(
            f"  CV F1 {cv_scores['f1']['mean']:.4f} +/- {cv_scores['f1']['std']:.4f} "
            f"({time.time() - fold_start:.1f}s)"
        )
        pipeline.fit(X_train, y_train)
        evaluation = evaluate_pipeline(pipeline, X_train, y_train, X_test, y_test)
        fit = diagnose_fit(
            evaluation["train"]["f1"],
            evaluation["test"]["f1"],
            cv_scores["f1"]["mean"],
            cv_scores["f1"]["std"],
            evaluation["train"]["roc_auc"],
            evaluation["test"]["roc_auc"],
        )
        fitted[key] = pipeline
        roc_curves[name] = {
            "fpr": evaluation["roc_curve"]["fpr"],
            "tpr": evaluation["roc_curve"]["tpr"],
            "auc": evaluation["test"]["roc_auc"],
        }
        confusion_matrices[name] = evaluation["confusion_matrix"]
        results.append(
            {
                "key": key,
                "model": name,
                "accuracy_train": evaluation["train"]["accuracy"],
                "precision_train": evaluation["train"]["precision"],
                "recall_train": evaluation["train"]["recall"],
                "f1_train": evaluation["train"]["f1"],
                "roc_auc_train": evaluation["train"]["roc_auc"],
                "accuracy_test": evaluation["test"]["accuracy"],
                "precision_test": evaluation["test"]["precision"],
                "recall_test": evaluation["test"]["recall"],
                "f1_test": evaluation["test"]["f1"],
                "roc_auc_test": evaluation["test"]["roc_auc"],
                "cv_accuracy_mean": cv_scores["accuracy"]["mean"],
                "cv_accuracy_std": cv_scores["accuracy"]["std"],
                "cv_precision_mean": cv_scores["precision"]["mean"],
                "cv_precision_std": cv_scores["precision"]["std"],
                "cv_recall_mean": cv_scores["recall"]["mean"],
                "cv_recall_std": cv_scores["recall"]["std"],
                "cv_f1_mean": cv_scores["f1"]["mean"],
                "cv_f1_std": cv_scores["f1"]["std"],
                "cv_roc_auc_mean": cv_scores["roc_auc"]["mean"],
                "cv_roc_auc_std": cv_scores["roc_auc"]["std"],
                "fit_status": fit["status"],
                "fit_explanation": fit["explanation"],
                "train_test_f1_gap": fit["train_test_f1_gap"],
                "train_test_auc_gap": fit["train_test_auc_gap"],
                "classification_report": evaluation["classification_report"],
                "confusion_matrix": evaluation["confusion_matrix"],
                "test_prob": evaluation["test_prob"],
                "test_pred": evaluation["test_pred"],
            }
        )

    # Tune the most promising ensemble (Random Forest) with 3-fold CV.
    log("Tuning Random Forest with GridSearchCV ...")
    tuning_start = time.time()
    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    param_grid = {
        "classifier__n_estimators": [300, 500],
        "classifier__max_depth": [10, 16, None],
        "classifier__min_samples_leaf": [1, 3],
        "classifier__max_features": ["sqrt"],
    }
    search = GridSearchCV(
        rf_pipeline,
        param_grid=param_grid,
        cv=StratifiedKFold(n_splits=TUNING_FOLDS, shuffle=True, random_state=RANDOM_STATE),
        scoring="f1",
        n_jobs=1,
        refit=True,
        verbose=0,
    )
    search.fit(X_train, y_train)
    tuned_pipeline = search.best_estimator_
    log(f"  Best parameters: {search.best_params_}")
    log(f"  Tuning CV F1 (3-fold): {search.best_score_:.4f} ({time.time() - tuning_start:.1f}s)")

    tuned_cv = cross_validate_pipeline(tuned_pipeline, X_train, y_train, CV_FOLDS)
    tuned_evaluation = evaluate_pipeline(tuned_pipeline, X_train, y_train, X_test, y_test)
    tuned_fit = diagnose_fit(
        tuned_evaluation["train"]["f1"],
        tuned_evaluation["test"]["f1"],
        tuned_cv["f1"]["mean"],
        tuned_cv["f1"]["std"],
        tuned_evaluation["train"]["roc_auc"],
        tuned_evaluation["test"]["roc_auc"],
    )
    tuned_name = names["random_forest_tuned"]
    fitted["random_forest_tuned"] = tuned_pipeline
    roc_curves[tuned_name] = {
        "fpr": tuned_evaluation["roc_curve"]["fpr"],
        "tpr": tuned_evaluation["roc_curve"]["tpr"],
        "auc": tuned_evaluation["test"]["roc_auc"],
    }
    confusion_matrices[tuned_name] = tuned_evaluation["confusion_matrix"]
    results.append(
        {
            "key": "random_forest_tuned",
            "model": tuned_name,
            "accuracy_train": tuned_evaluation["train"]["accuracy"],
            "precision_train": tuned_evaluation["train"]["precision"],
            "recall_train": tuned_evaluation["train"]["recall"],
            "f1_train": tuned_evaluation["train"]["f1"],
            "roc_auc_train": tuned_evaluation["train"]["roc_auc"],
            "accuracy_test": tuned_evaluation["test"]["accuracy"],
            "precision_test": tuned_evaluation["test"]["precision"],
            "recall_test": tuned_evaluation["test"]["recall"],
            "f1_test": tuned_evaluation["test"]["f1"],
            "roc_auc_test": tuned_evaluation["test"]["roc_auc"],
            "cv_accuracy_mean": tuned_cv["accuracy"]["mean"],
            "cv_accuracy_std": tuned_cv["accuracy"]["std"],
            "cv_precision_mean": tuned_cv["precision"]["mean"],
            "cv_precision_std": tuned_cv["precision"]["std"],
            "cv_recall_mean": tuned_cv["recall"]["mean"],
            "cv_recall_std": tuned_cv["recall"]["std"],
            "cv_f1_mean": tuned_cv["f1"]["mean"],
            "cv_f1_std": tuned_cv["f1"]["std"],
            "cv_roc_auc_mean": tuned_cv["roc_auc"]["mean"],
            "cv_roc_auc_std": tuned_cv["roc_auc"]["std"],
            "fit_status": tuned_fit["status"],
            "fit_explanation": tuned_fit["explanation"],
            "train_test_f1_gap": tuned_fit["train_test_f1_gap"],
            "train_test_auc_gap": tuned_fit["train_test_auc_gap"],
            "classification_report": tuned_evaluation["classification_report"],
            "confusion_matrix": tuned_evaluation["confusion_matrix"],
            "test_prob": tuned_evaluation["test_prob"],
            "test_pred": tuned_evaluation["test_pred"],
            "best_params": search.best_params_,
            "tuning_cv_f1": float(search.best_score_),
        }
    )

    # Select using training-only evidence: a balanced composite of CV F1 and
    # CV ROC-AUC. F1 alone would pick a tree whose probabilities rank poorly;
    # ROC-AUC alone would ignore the positive-class precision/recall balance.
    # The held-out test set is not used for model selection.
    comparison = pd.DataFrame(
        [
            {key: value for key, value in row.items() if key not in {"classification_report", "confusion_matrix", "test_prob", "test_pred"}}
            for row in results
        ]
    )
    comparison["selection_score"] = (
        0.5 * comparison["cv_f1_mean"] + 0.5 * comparison["cv_roc_auc_mean"]
    )
    comparison = comparison.sort_values(
        ["selection_score", "cv_f1_mean"], ascending=[False, False]
    ).reset_index(drop=True)
    best_key = str(comparison.iloc[0]["key"])
    best_row = next(row for row in results if row["key"] == best_key)
    best_name = best_row["model"]
    best_pipeline = fitted[best_key]
    comparison["is_best"] = comparison["key"] == best_key
    comparison["rank"] = np.arange(1, len(comparison) + 1)

    log(f"Best model by composite CV score (F1 + ROC-AUC): {best_name}")
    log(
        f"  Test accuracy {best_row['accuracy_test']:.4f} | precision {best_row['precision_test']:.4f} | "
        f"recall {best_row['recall_test']:.4f} | F1 {best_row['f1_test']:.4f} | ROC-AUC {best_row['roc_auc_test']:.4f}"
    )
    log(f"  Fit diagnosis: {best_row['fit_status']} (gap {best_row['train_test_f1_gap']:.4f})")

    # Save the full preprocessing + model pipeline.
    joblib.dump(best_pipeline, BEST_MODEL_PATH)
    log(f"Saved best pipeline to {BEST_MODEL_PATH}")

    # Save comparison table and reports.
    comparison.to_csv(COMPARISON_PATH, index=False)

    with ROC_CURVES_PATH.open("w", encoding="utf-8") as handle:
        json.dump(to_python(roc_curves), handle, indent=2)

    with CONFUSION_MATRICES_PATH.open("w", encoding="utf-8") as handle:
        json.dump(to_python(confusion_matrices), handle, indent=2)

    with CLASSIFICATION_REPORT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(to_python(best_row["classification_report"]), handle, indent=2)

    # Feature importance.
    importance, encoded_importance = feature_importance_tables(best_pipeline, X_test, y_test)
    importance.to_csv(FEATURE_IMPORTANCE_PATH, index=False)
    if not encoded_importance.empty:
        encoded_importance.to_csv(ENCODED_IMPORTANCE_PATH, index=False)
    log("Feature importance saved.")

    # Save test predictions for error analysis and reproducibility checks.
    prediction_frame = pd.DataFrame(
        {
            "actual": y_test.to_numpy(),
            "predicted": best_row["test_pred"],
            "probability_addicted": best_row["test_prob"],
        }
    )
    prediction_frame["correct"] = prediction_frame["actual"] == prediction_frame["predicted"]
    prediction_frame.to_csv(TEST_PREDICTIONS_PATH, index=False)

    # Reference values for local sensitivity analysis in the app.
    reference_values = {}
    for column in NUMERIC_FEATURES:
        reference_values[column] = float(X_train[column].median())
    for column in CATEGORICAL_FEATURES:
        reference_values[column] = str(X_train[column].mode().iloc[0])

    metadata = {
        "project": {
            "title": "Smartphone Usage & Addiction Prediction",
            "course": "Data Analysis Practicum (IS388)",
            "dataset_name": DATASET_NAME,
            "dataset_source": DATASET_SOURCE,
            "dataset_file": DATASET_FILE,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "cv_folds": CV_FOLDS,
        },
        "dataset": {
            **overview,
            "target_column": TARGET_COLUMN,
            "target_labels": {str(k): v for k, v in LABEL_NAMES.items()},
            "target_shares_pct": summary["target_shares_pct"],
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "feature_labels": FEATURE_LABELS,
            "excluded_columns": LEAKAGE_COLUMNS,
        },
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_target_counts": {int(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
            "test_target_counts": {int(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
        },
        "best_model": {
            "key": best_key,
            "name": best_name,
            "selection_rule": (
                "Highest mean of 5-fold CV F1 and 5-fold CV ROC-AUC "
                "(0.5 * CV F1 + 0.5 * CV ROC-AUC). The test set was not used "
                "for model selection."
            ),
            "selection_score": float(comparison.iloc[0]["selection_score"]),
            "cv_f1_mean": float(best_row["cv_f1_mean"]),
            "cv_f1_std": float(best_row["cv_f1_std"]),
            "cv_roc_auc_mean": float(best_row["cv_roc_auc_mean"]),
            "cv_roc_auc_std": float(best_row["cv_roc_auc_std"]),
            "train_metrics": {
                metric: float(best_row[f"{metric}_train"])
                for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]
            },
            "test_metrics": {
                metric: float(best_row[f"{metric}_test"])
                for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]
            },
            "fit_status": best_row["fit_status"],
            "fit_explanation": best_row["fit_explanation"],
            "train_test_f1_gap": float(best_row["train_test_f1_gap"]),
            "train_test_auc_gap": float(best_row["train_test_auc_gap"]),
            "best_params": best_row.get("best_params", {}),
            "confusion_matrix": best_row["confusion_matrix"],
            "classification_report": best_row["classification_report"],
        },
        "reference_values": reference_values,
        "eda": summary,
        "feature_importance": importance.head(12).to_dict(orient="records"),
        "versions": {
            "python": "3.14",
            "scikit_learn": __import__("sklearn").__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "comparison": comparison.to_dict(orient="records"),
    }
    with METADATA_PATH.open("w", encoding="utf-8") as handle:
        json.dump(to_python(metadata), handle, indent=2)
    log(f"Saved metadata to {METADATA_PATH}")

    save_model_figures(
        comparison,
        roc_curves,
        confusion_matrices,
        best_key,
        best_name,
        importance,
    )

    # Persist a plain-text training log.
    elapsed = time.time() - start_time
    LOG_LINES.append("")
    LOG_LINES.append(f"Total training time: {elapsed:.1f} seconds")
    TRAINING_LOG_PATH.write_text("\n".join(LOG_LINES), encoding="utf-8")

    print("\n" + "=" * 78)
    print("MODEL COMPARISON (sorted by composite CV score: F1 + ROC-AUC)")
    print("=" * 78)
    display_columns = [
        "rank",
        "model",
        "selection_score",
        "accuracy_test",
        "precision_test",
        "recall_test",
        "f1_test",
        "roc_auc_test",
        "cv_f1_mean",
        "cv_f1_std",
        "cv_roc_auc_mean",
        "fit_status",
    ]
    print(comparison[display_columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=" * 78)
    print(f"Best model: {best_name}")
    print(f"Saved pipeline: {BEST_MODEL_PATH}")
    print(f"Total time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
