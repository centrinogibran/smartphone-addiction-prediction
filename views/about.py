"""Project background, methodology, rubric mapping, and deployment information."""

import html

import pandas as pd
import streamlit as st

from utils.artifacts import load_metadata
from utils.config import (
    COURSE_NAME,
    DATASET_FILE,
    DATASET_SOURCE,
    DISCLAIMER,
    PROJECT_TITLE,
    TEAM_MEMBERS,
)
from utils.ui import (
    card,
    html_table,
    insight_box,
    page_header,
    section_header,
    status_pill,
)

metadata = load_metadata()
best = metadata["best_model"]
test = best["test_metrics"]
train = best["train_metrics"]

page_header(
    "Project information",
    "About the project",
    "Background, objectives, dataset, methodology, evaluation design, and deployment "
    "notes for the Smartphone Usage & Addiction Prediction final project.",
)

left, right = st.columns([1.45, 1], gap="large")
with left:
    section_header(
        "Background",
        "Why smartphone addiction is a useful machine learning case study.",
        eyebrow="Context",
    )
    st.markdown(
        """
        <div class="sp-card">
            <p style="font-size:0.91rem;color:#475569;line-height:1.72;">
                Smartphones support communication, learning, and work, but excessive use can
                displace sleep, study, and face-to-face activity. A predictive model cannot
                diagnose addiction, but it can show which usage patterns are associated with
                an addiction label and provide a consistent way to explore a profile.
            </p>
            <p style="font-size:0.91rem;color:#475569;line-height:1.72;margin-top:12px;">
                This project follows the Course 13 evaluation and deployment brief: choose
                suitable models, evaluate them with appropriate metrics, explain the numeric
                results, diagnose underfitting or overfitting, and deploy the final pipeline
                as a Streamlit application.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    st.markdown(
        """
        <div class="sp-card">
            <div class="card-kicker">Objectives</div>
            <ul style="margin:8px 0 0 18px;padding:0;color:#475569;font-size:0.88rem;line-height:1.8;">
                <li>Inspect and document the real Kaggle dataset before modelling.</li>
                <li>Build a leakage-safe preprocessing pipeline with a reproducible split.</li>
                <li>Train and compare six classification algorithms fairly.</li>
                <li>Select a final model using appropriate metrics, not accuracy alone.</li>
                <li>Explain the numeric results and diagnose underfit, overfit, or good fit.</li>
                <li>Deploy the saved pipeline in a professional Streamlit application.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with right:
    section_header(
        "Dataset",
        "The only source of training data for this project.",
        eyebrow="Source",
    )
    st.markdown(
        f"""
        <div class="sp-card">
            <h3>Smartphone Usage and Addiction Prediction</h3>
            <p style="margin-bottom:12px;">Kaggle dataset by jayjoshi37.</p>
            <table class="sp-table" style="font-size:0.8rem;">
                <tbody>
                    <tr><td class="muted">File</td><td style="text-align:right;font-weight:600;">{html.escape(DATASET_FILE)}</td></tr>
                    <tr><td class="muted">Records</td><td style="text-align:right;font-weight:600;">{metadata['dataset']['rows']:,}</td></tr>
                    <tr><td class="muted">Columns</td><td style="text-align:right;font-weight:600;">{metadata['dataset']['columns']}</td></tr>
                    <tr><td class="muted">Target</td><td style="text-align:right;font-weight:600;">addicted_label</td></tr>
                    <tr><td class="muted">Positive class</td><td style="text-align:right;font-weight:600;">{metadata['dataset']['target_shares_pct']['1']:.1f}%</td></tr>
                </tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.link_button("Open the Kaggle dataset", DATASET_SOURCE, use_container_width=True)
    st.caption(
        "The local copy is stored at data/smartphone_addiction.csv. "
        "No synthetic observations were added."
    )

st.write("")
section_header(
    "Methodology",
    "A reproducible workflow from raw CSV to deployed pipeline.",
    eyebrow="How the project was built",
)
method_columns = st.columns(4, gap="large")
methods = [
    (
        "01 · Understand",
        "Inspect and clean",
        "Checked 7,500 records and 16 columns, target balance, missing values, duplicates, outliers, correlations, and target leakage.",
    ),
    (
        "02 · Prepare",
        "Leakage-safe pipeline",
        "Dropped IDs and addiction_level, used a stratified 80/20 split, median/mode imputers, standard scaling, and one-hot encoding inside each pipeline.",
    ),
    (
        "03 · Model",
        "Compare six algorithms",
        "Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors, Support Vector Machine, and Gradient Boosting, with 5-fold cross-validation.",
    ),
    (
        "04 · Deploy",
        "Serve the saved pipeline",
        "Selected the final model by CV F1 and ROC-AUC, saved the complete pipeline with Joblib, and served it in this Streamlit application.",
    ),
]
for column, (kicker, title, body) in zip(method_columns, methods):
    with column:
        st.markdown(card(kicker, title, body), unsafe_allow_html=True)

st.write("")
left, right = st.columns([1.3, 1], gap="large")
with left:
    section_header(
        "Final model",
        "Random Forest (Tuned) with a complete preprocessing pipeline.",
        eyebrow="Model explanation",
    )
    st.markdown(
        f"""
        <div class="sp-card">
            <p style="font-size:0.9rem;color:#475569;line-height:1.7;">
                A Random Forest is an ensemble of decision trees. Each tree is trained on a
                bootstrap sample of the training data and considers a random subset of
                features at every split. The forest averages the trees' predicted
                probabilities, which reduces the variance of a single tree and captures
                non-linear relationships between usage habits and the target.
            </p>
            <p style="font-size:0.9rem;color:#475569;line-height:1.7;margin-top:12px;">
                The grid search selected <strong>300 trees</strong>, unlimited depth,
                a minimum leaf size of one, and <strong>sqrt(features)</strong> at each split.
                The model was selected because it has the best composite 5-fold CV score
                (0.5 × F1 + 0.5 × ROC-AUC) and stable probability estimates. The unpruned
                Decision Tree had a similar CV F1 but a much weaker ROC-AUC and was flagged
                as overfitting.
            </p>
            <p style="font-size:0.9rem;color:#475569;line-height:1.7;margin-top:12px;">
                The decision threshold is <strong>0.50</strong>. The app reports the
                probability as well as the label because a 0.52 estimate is much less
                decisive than a 0.95 estimate.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with right:
    section_header(
        "At a glance",
        "Held-out test set and cross-validation results.",
        eyebrow="Results",
    )
    st.markdown(
        f"""
        <div class="sp-card">
            <table class="sp-table" style="font-size:0.82rem;">
                <tbody>
                    <tr><td class="muted">Test accuracy</td><td style="text-align:right;font-weight:600;">{test['accuracy']:.3f}</td></tr>
                    <tr><td class="muted">Test precision</td><td style="text-align:right;font-weight:600;">{test['precision']:.3f}</td></tr>
                    <tr><td class="muted">Test recall</td><td style="text-align:right;font-weight:600;">{test['recall']:.3f}</td></tr>
                    <tr><td class="muted">Test F1</td><td style="text-align:right;font-weight:600;">{test['f1']:.3f}</td></tr>
                    <tr><td class="muted">Test ROC-AUC</td><td style="text-align:right;font-weight:600;">{test['roc_auc']:.3f}</td></tr>
                    <tr><td class="muted">CV F1</td><td style="text-align:right;font-weight:600;">{best['cv_f1_mean']:.3f} ± {best['cv_f1_std']:.3f}</td></tr>
                    <tr><td class="muted">Train-test F1 gap</td><td style="text-align:right;font-weight:600;">{best['train_test_f1_gap']:.3f}</td></tr>
                    <tr><td class="muted">Train-test AUC gap</td><td style="text-align:right;font-weight:600;">{best['train_test_auc_gap']:.3f}</td></tr>
                </tbody>
            </table>
            <div style="margin-top:12px;">{status_pill(best['fit_status'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")
section_header(
    "Course 13 rubric mapping",
    "How each 25-point assessment criterion is addressed.",
    eyebrow="Assessment",
)
rubric = pd.DataFrame(
    [
        {
            "Criterion": "Correct evaluation method (25 points)",
            "How it is addressed": (
                "Stratified 80/20 train-test split, 5-fold stratified cross-validation on the "
                "training data, accuracy, precision, recall, F1, ROC-AUC, confusion matrix, "
                "and per-class classification report. The test set is not used for model selection."
            ),
            "Where to find it": "Model Performance → Model comparison, ROC curves, Confusion matrix, Classification report.",
        },
        {
            "Criterion": "Explain the numeric results (25 points)",
            "How it is addressed": (
                "Every metric is shown with its meaning: precision for addicted predictions, "
                "recall for addicted cases found, F1 as the balance, and ROC-AUC as the "
                "probability-ranking quality. The confusion matrix counts are translated into "
                "true positives, false positives, and false negatives."
            ),
            "Where to find it": "Model Performance KPI cards and interpretation boxes; FINAL_PROJECT_DOCUMENTATION.md.",
        },
        {
            "Criterion": "Explain underfit, overfit, or good fit (25 points)",
            "How it is addressed": (
                "Training and test F1 and ROC-AUC are compared for every model. A model is "
                "flagged as overfitting when the F1 or ROC-AUC gap exceeds 0.05, underfitting "
                "when both train and test F1 are below 0.80, and good fit otherwise. Five-fold "
                "CV stability is also reported."
            ),
            "Where to find it": "Model Performance → Fit analysis; FINAL_PROJECT_DOCUMENTATION.md.",
        },
        {
            "Criterion": "Deploy with Streamlit or Flask (25 points)",
            "How it is addressed": (
                "The complete preprocessing + Random Forest pipeline is saved with Joblib and "
                "loaded by a multipage Streamlit application. The app includes a dashboard, "
                "single prediction, model performance, data analysis, and about pages. "
                "Requirements and deployment steps are included in README.md."
            ),
            "Where to find it": "app.py, views/, models/best_model.pkl, requirements.txt, README.md.",
        },
    ]
)
st.markdown(
    html_table(
        rubric,
        columns=["Criterion", "How it is addressed", "Where to find it"],
        headers=["Rubric criterion", "How the project meets it", "Evidence"],
        table_class="sp-table wrap",
    ),
    unsafe_allow_html=True,
)

st.write("")
section_header(
    "Deployment",
    "The application is deployment-ready for Streamlit Community Cloud.",
    eyebrow="Streamlit",
)
deploy_left, deploy_right = st.columns(2, gap="large")
with deploy_left:
    st.markdown(
        """
        <div class="sp-card">
            <h3>Run locally</h3>
            <p style="margin-bottom:10px;">From the project root:</p>
            <pre style="background:#0B1F3A;color:#E2E8F0;border-radius:10px;padding:12px 14px;font-size:0.78rem;overflow-x:auto;">pip install -r requirements.txt
python train.py
streamlit run app.py</pre>
            <p style="font-size:0.78rem;color:#94A3B8;margin-top:10px;">
                train.py is only needed once. The app loads models/best_model.pkl and does not
                retrain when a user opens a page.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with deploy_right:
    st.markdown(
        """
        <div class="sp-card">
            <h3>Deploy to Streamlit Community Cloud</h3>
            <ol style="margin:8px 0 0 18px;padding:0;color:#475569;font-size:0.84rem;line-height:1.75;">
                <li>Push this folder to a public GitHub repository.</li>
                <li>Sign in at share.streamlit.io with GitHub.</li>
                <li>Create a new app, select the repository and branch.</li>
                <li>Set the main file to <code>app.py</code> and deploy.</li>
                <li>Add the generated public URL to README.md and the final report.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")
section_header(
    "Limitations and responsible use",
    "What the model can and cannot tell you.",
    eyebrow="Responsible use",
)
limitations = [
    (
        "Observational data",
        "The dataset is a fixed snapshot. The model learns associations, not causes. Changing a habit will not necessarily change addiction in the way the sensitivity chart suggests.",
    ),
    (
        "No clinical validation",
        "The label comes from the dataset, not a clinical interview. The app is an educational screening estimate and must not replace professional advice.",
    ),
    (
        "Class imbalance",
        "About 70.8% of records are labelled addicted. Accuracy can look high even when one class is harder to detect, so precision, recall, and F1 are reported alongside it.",
    ),
    (
        "No external validation",
        "The model has only been tested on a held-out split of the same dataset. Performance may change on a different population or data collection process.",
    ),
]
limit_columns = st.columns(2, gap="large")
for index, (title, body) in enumerate(limitations):
    with limit_columns[index % 2]:
        st.markdown(
            f'<div class="sp-card" style="margin-bottom:12px;"><h3>{html.escape(title)}</h3><p>{html.escape(body)}</p></div>',
            unsafe_allow_html=True,
        )

st.write("")
section_header(
    "Project context",
    "Course and team information.",
    eyebrow="Credits",
)
context_left, context_right = st.columns(2, gap="large")
with context_left:
    st.markdown(
        f"""
        <div class="sp-card">
            <h3>{html.escape(COURSE_NAME)}</h3>
            <p>Final project: {html.escape(PROJECT_TITLE)}.</p>
            <p style="margin-top:8px;">The project follows the Course 13 evaluation and deployment rubric: correct evaluation methods, numeric interpretation, fit diagnosis, and Streamlit deployment.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with context_right:
    if TEAM_MEMBERS:
        names = "<br>".join(
            f"{html.escape(str(member.get('name', '')))} — {html.escape(str(member.get('role', '')))}"
            for member in TEAM_MEMBERS
        )
        st.markdown(
            f'<div class="sp-card"><h3>Project team</h3><p>{names}</p></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="sp-card">
                <h3>Project team</h3>
                <p>Individual final project prepared for the Data Analysis Practicum.
                If the submission is a group project, add member names and roles to
                <code>TEAM_MEMBERS</code> in <code>utils/config.py</code>; this card will
                render them automatically.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

insight_box(
    "The strongest and most stable signals are daily screen time and social media use. "
    "Weekend screen time is also used by the forest but is highly correlated with daily "
    "screen time. Gender, stress, and academic impact contribute little once usage volume "
    "is known. These are associations in this dataset, not causal claims.",
    title="Main finding",
)

st.markdown(
    f'<p class="small-muted" style="margin-top:12px;">{html.escape(DISCLAIMER)}</p>',
    unsafe_allow_html=True,
)
