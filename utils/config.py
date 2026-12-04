"""Project-wide configuration for the Smartphone Usage & Addiction Prediction project."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT_DIR / "data" / "smartphone_addiction.csv"
MODELS_DIR = ROOT_DIR / "models"
FIGURES_DIR = ROOT_DIR / "assets" / "figures"
SCREENSHOTS_DIR = ROOT_DIR / "assets" / "screenshots"

BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
COMPARISON_PATH = MODELS_DIR / "model_comparison.csv"
ROC_CURVES_PATH = MODELS_DIR / "roc_curves.json"
CONFUSION_MATRICES_PATH = MODELS_DIR / "confusion_matrices.json"
CLASSIFICATION_REPORT_PATH = MODELS_DIR / "classification_report_best.json"
FEATURE_IMPORTANCE_PATH = MODELS_DIR / "feature_importance.csv"
ENCODED_IMPORTANCE_PATH = MODELS_DIR / "encoded_feature_importance.csv"
TEST_PREDICTIONS_PATH = MODELS_DIR / "test_predictions.csv"
TRAINING_LOG_PATH = MODELS_DIR / "training_log.txt"

TARGET_COLUMN = "addicted_label"
POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0
LABEL_NAMES = {0: "Not addicted", 1: "Addicted"}
LABEL_SHORT = {0: "Low risk", 1: "Addicted"}

ID_COLUMNS = ["transaction_id", "user_id"]
LEAKAGE_COLUMNS = ["addiction_level"]

NUMERIC_FEATURES = [
    "age",
    "daily_screen_time_hours",
    "social_media_hours",
    "gaming_hours",
    "work_study_hours",
    "sleep_hours",
    "notifications_per_day",
    "app_opens_per_day",
    "weekend_screen_time",
]

CATEGORICAL_FEATURES = [
    "gender",
    "stress_level",
    "academic_work_impact",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_LABELS = {
    "age": "Age",
    "gender": "Gender",
    "daily_screen_time_hours": "Daily screen time",
    "social_media_hours": "Social media use",
    "gaming_hours": "Gaming",
    "work_study_hours": "Work / study",
    "sleep_hours": "Sleep",
    "notifications_per_day": "Notifications per day",
    "app_opens_per_day": "App opens per day",
    "weekend_screen_time": "Weekend screen time",
    "stress_level": "Stress level",
    "academic_work_impact": "Academic / work impact",
}

FEATURE_UNITS = {
    "age": "years",
    "daily_screen_time_hours": "hours / day",
    "social_media_hours": "hours / day",
    "gaming_hours": "hours / day",
    "work_study_hours": "hours / day",
    "sleep_hours": "hours / day",
    "notifications_per_day": "notifications / day",
    "app_opens_per_day": "opens / day",
    "weekend_screen_time": "hours / day",
}

FEATURE_DESCRIPTIONS = {
    "age": "Participant age in years (18-35).",
    "gender": "Self-reported gender category.",
    "daily_screen_time_hours": "Average smartphone screen time on a weekday.",
    "social_media_hours": "Average daily time spent on social media.",
    "gaming_hours": "Average daily time spent gaming on the phone.",
    "work_study_hours": "Average daily time spent working or studying.",
    "sleep_hours": "Average nightly sleep duration.",
    "notifications_per_day": "Number of push notifications received per day.",
    "app_opens_per_day": "Number of times the phone is unlocked or an app is opened per day.",
    "weekend_screen_time": "Average smartphone screen time on a weekend day.",
    "stress_level": "Self-reported stress level (Low, Medium, High).",
    "academic_work_impact": "Whether phone use is reported to affect academic or work performance.",
}

INPUT_RANGES = {
    "age": {"min": 18, "max": 35, "step": 1, "default": 27},
    "daily_screen_time_hours": {"min": 3.0, "max": 12.0, "step": 0.1, "default": 7.5},
    "social_media_hours": {"min": 0.5, "max": 6.0, "step": 0.1, "default": 3.3},
    "gaming_hours": {"min": 0.0, "max": 4.0, "step": 0.1, "default": 2.0},
    "work_study_hours": {"min": 0.5, "max": 6.0, "step": 0.1, "default": 3.2},
    "sleep_hours": {"min": 4.5, "max": 9.0, "step": 0.1, "default": 6.7},
    "notifications_per_day": {"min": 20, "max": 250, "step": 1, "default": 134},
    "app_opens_per_day": {"min": 15, "max": 180, "step": 1, "default": 98},
    "weekend_screen_time": {"min": 3.58, "max": 14.88, "step": 0.1, "default": 9.2},
}

CATEGORICAL_OPTIONS = {
    "gender": ["Female", "Male", "Other"],
    "stress_level": ["Low", "Medium", "High"],
    "academic_work_impact": ["No", "Yes"],
}

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TUNING_FOLDS = 3

PROJECT_TITLE = "Smartphone Usage & Addiction Prediction"
PROJECT_SHORT = "Smartphone Addiction Predictor"
PROJECT_SUBTITLE = (
    "A machine learning decision-support application that estimates smartphone "
    "addiction risk from usage patterns, lifestyle habits, and self-reported impact."
)
COURSE_NAME = "Data Analysis Practicum (IS388)"
TEAM_MEMBERS: list[dict] = []
DATASET_NAME = "Smartphone Usage and Addiction Prediction"
DATASET_SOURCE = "https://www.kaggle.com/datasets/jayjoshi37/smartphone-usage-and-addiction-prediction"
DATASET_FILE = "Smartphone_Usage_And_Addiction_Analysis_7500_Rows.csv"

COLORS = {
    "navy": "#0B1F3A",
    "navy_soft": "#132A4A",
    "blue": "#2563EB",
    "blue_dark": "#1D4ED8",
    "blue_light": "#EAF1FF",
    "sky": "#60A5FA",
    "slate": "#64748B",
    "muted": "#94A3B8",
    "border": "#E2E8F0",
    "surface": "#F6F8FC",
    "white": "#FFFFFF",
    "success": "#0E9F6E",
    "success_light": "#E7F7F1",
    "danger": "#DC2626",
    "danger_light": "#FDECEC",
    "warning": "#B45309",
    "warning_light": "#FEF3C7",
}

RISK_BANDS = [
    (0.00, 0.35, "Low risk", "Your responses look closer to the non-addicted group in the training data."),
    (0.35, 0.55, "Moderate risk", "Your responses sit near the decision boundary. Some habits may deserve attention."),
    (0.55, 0.75, "Elevated risk", "The model sees a pattern that resembles the addicted group more than the non-addicted group."),
    (0.75, 1.01, "High risk", "The model sees a strong addiction-like pattern in the reported habits."),
]

DISCLAIMER = (
    "This application is an educational machine learning project. It is not a clinical "
    "diagnosis and must not replace professional advice."
)
