"""Data loading, validation, splitting, and leakage-safe preprocessing."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils.config import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    FEATURE_COLUMNS,
    ID_COLUMNS,
    LEAKAGE_COLUMNS,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)


def load_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load the Kaggle dataset and validate its expected schema."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download "
            "Smartphone_Usage_And_Addiction_Analysis_7500_Rows.csv from the Kaggle "
            "dataset page and place it in the data/ folder."
        )

    df = pd.read_csv(path)
    validate_schema(df)
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Raise a clear error when required columns are missing."""
    required = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    invalid_target = sorted(set(df[TARGET_COLUMN].dropna().unique()) - {0, 1})
    if invalid_target:
        raise ValueError(f"Target column must contain 0/1 values, found: {invalid_target}")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply conservative cleaning and return a modelling-ready frame.

    The Kaggle file has no duplicate rows and no missing values in the predictor
    columns. We still drop duplicates and rows without a target so the training
    script is robust to a re-downloaded or slightly modified file.
    """
    cleaned = df.drop_duplicates().copy()
    cleaned = cleaned.dropna(subset=[TARGET_COLUMN])
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)
    return cleaned.reset_index(drop=True)


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate predictors from the binary addiction target.

    Identifier columns and ``addiction_level`` are excluded. ``addiction_level``
    is a direct ordinal encoding of the target (Mild/None -> 0,
    Moderate/Severe -> 1), so keeping it would leak the answer into the model.
    """
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def make_train_test_split(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a reproducible, stratified 80/20 train-test split."""
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def build_preprocessor() -> ColumnTransformer:
    """Build the preprocessing transformer used inside every model pipeline.

    Imputers and scalers are fitted only on the training fold because the whole
    ColumnTransformer lives inside each scikit-learn Pipeline.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return clean names for the encoded feature matrix."""
    return [str(name) for name in preprocessor.get_feature_names_out()]


def original_feature_from_encoded(encoded_name: str) -> str:
    """Map an encoded column name back to its source dataset column."""
    name = encoded_name.split("__", 1)[-1]
    if name in FEATURE_COLUMNS:
        return name
    for feature in CATEGORICAL_FEATURES:
        if name.startswith(f"{feature}_"):
            return feature
    return name


def dataset_overview(df: pd.DataFrame) -> dict:
    """Small dictionary used by the dashboard and report."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "feature_count": len(FEATURE_COLUMNS),
        "numeric_count": len(NUMERIC_FEATURES),
        "categorical_count": len(CATEGORICAL_FEATURES),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_counts": {int(k): int(v) for k, v in df[TARGET_COLUMN].value_counts().sort_index().items()},
        "id_columns": ID_COLUMNS,
        "excluded_columns": LEAKAGE_COLUMNS,
    }
