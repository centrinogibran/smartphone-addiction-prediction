"""Cached readers for the artifacts produced by ``train.py``."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from utils.config import (
    BEST_MODEL_PATH,
    CLASSIFICATION_REPORT_PATH,
    COMPARISON_PATH,
    CONFUSION_MATRICES_PATH,
    FEATURE_IMPORTANCE_PATH,
    METADATA_PATH,
    ROC_CURVES_PATH,
)
from utils.preprocessing import load_data


def _read_json(path: Path, default):
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_resource(show_spinner=False)
def load_model(path: str = str(BEST_MODEL_PATH)):
    """Load the saved preprocessing + model pipeline once per session."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Saved model not found at {path}. Run `python train.py` first."
        )
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_metadata() -> dict:
    return _read_json(METADATA_PATH, {})


@st.cache_data(show_spinner=False)
def load_comparison() -> pd.DataFrame:
    if not COMPARISON_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(COMPARISON_PATH)


@st.cache_data(show_spinner=False)
def load_roc_curves() -> dict:
    return _read_json(ROC_CURVES_PATH, {})


@st.cache_data(show_spinner=False)
def load_confusion_matrices() -> dict:
    return _read_json(CONFUSION_MATRICES_PATH, {})


@st.cache_data(show_spinner=False)
def load_classification_report() -> dict:
    return _read_json(CLASSIFICATION_REPORT_PATH, {})


@st.cache_data(show_spinner=False)
def load_feature_importance() -> pd.DataFrame:
    if not FEATURE_IMPORTANCE_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(FEATURE_IMPORTANCE_PATH)


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    """Load the raw Kaggle data once for dashboard and EDA pages."""
    return load_data()


def artifacts_available() -> bool:
    """Check that the app has everything it needs before rendering."""
    required = [
        BEST_MODEL_PATH,
        METADATA_PATH,
        COMPARISON_PATH,
        ROC_CURVES_PATH,
        CONFUSION_MATRICES_PATH,
        CLASSIFICATION_REPORT_PATH,
        FEATURE_IMPORTANCE_PATH,
    ]
    return all(path.exists() for path in required)
