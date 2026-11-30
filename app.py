from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.neural_network import MLPClassifier


class TrackedMLPClassifier(MLPClassifier):
    pass


st.set_page_config(
    page_title="Amazon Review Sentiment",
    page_icon="🥫",
    layout="wide",
)

MODELS = [
    {
        "label": "Naive Bayes (BoW)",
        "key": "nb_bow",
        "family": "Naive Bayes",
        "representation": "Bag of Words",
        "summary_repeats": 2,
    },
    {
        "label": "Naive Bayes (TF-IDF)",
        "key": "nb_tfidf",
        "family": "Naive Bayes",
        "representation": "TF-IDF",
        "summary_repeats": 2,
    },
    {
        "label": "Logistic Regression (BoW)",
        "key": "lr_bow",
        "family": "Logistic Regression",
        "representation": "Bag of Words",
        "summary_repeats": 1,
    },
    {
        "label": "Logistic Regression (TF-IDF)",
        "key": "lr_tfidf",
        "family": "Logistic Regression",
        "representation": "TF-IDF",
        "summary_repeats": 1,
    },
    {
        "label": "Feedforward NN (TF-IDF)",
        "key": "fnn_tfidf",
        "family": "Neural Network",
        "representation": "TF-IDF",
        "summary_repeats": 2,
    },
]
PREDICTION_MODEL_KEYS = (
    "nb_bow",
    "nb_tfidf",
    "lr_bow",
    "lr_tfidf",
    "fnn_tfidf",
)
SAMPLE_REVIEWS = [
    {
        "button": "Delicious cookies",
        "summary": "Delicious.",
        "text": "These cookies are delicious and soft, my whole family loves them. "
        "Will buy again!",
    },
    {
        "button": "Moldy product",
        "summary": "Awful.",
        "text": "Terrible product. The package arrived moldy and tasted rancid. "
        "I want a refund.",
    },
    {
        "button": "Crushed delivery",
        "summary": "",
        "text": "Tastes good but the box arrived crushed and the shipping took forever.",
    },
    {
        "button": "Bitter coffee",
        "summary": "Not good.",
        "text": "I wanted to like this coffee but it was not good at all, very bitter.",
    },
]
PROJECT_ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_prediction_models():
    return {
        model_key: (
            joblib.load(PROJECT_ROOT / "models" / f"{model_key}_model.joblib"),
            joblib.load(PROJECT_ROOT / "models" / f"{model_key}_vectorizer.joblib"),
        )
        for model_key in PREDICTION_MODEL_KEYS
    }


def clear_review():
    st.session_state["review_text"] = ""
    st.session_state["review_summary"] = ""


st.markdown(
    """
    <style>
    .stApp {
        background-color: transparent;
        background-image: radial-gradient(
            ellipse at 12% 0%,
            color-mix(in srgb, currentColor 5%, transparent),
            transparent 34%
        );
        color: inherit;
    }
    [data-testid="stHeader"] { background: transparent; }
    .block-container {
        max-width: 1120px;
        padding: 2.4rem 2rem 3rem;
    }
    h1 { letter-spacing: -0.035em; }
    div[data-testid="stMetric"] {
        background: color-mix(in srgb, currentColor 3%, transparent);
        border: 1px solid color-mix(in srgb, currentColor 14%, transparent);
        border-radius: 12px;
        padding: 12px 14px;
        color: inherit;
    }
    div.stButton > button {
        border-radius: 10px;
        font-weight: 600;
        transition: transform 120ms ease, border-color 120ms ease;
    }
    div.stButton > button:hover {
        transform: translateY(-1px);
    }
    div.stButton > button[kind="secondary"] {
        border-color: color-mix(in srgb, currentColor 20%, transparent);
    }
    @media (max-width: 720px) {
        .block-container { padding: 1.5rem 1rem 2rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.caption("GROUP LAMBDA  ·  CSE 3521")
st.title("Amazon food review sentiment")
st.write(
    "Enter a review to compare five trained models. Add a review summary if you "
    "have one, or try a sample to see how each model responds."
)

st.markdown("#### Try a sample review")
sample_columns = st.columns(4)
for column, sample in zip(sample_columns, SAMPLE_REVIEWS):
    with column:
        if st.button(
            sample["button"],
            key=f"sample_{sample['button']}",
            type="secondary",
            width="stretch",
        ):
            st.session_state["review_text"] = sample["text"]
            st.session_state["review_summary"] = sample["summary"]

review_header_columns = st.columns(4)
with review_header_columns[0]:
    review_label_column, clear_column = st.columns(
        [1.2, 1], vertical_alignment="center"
    )
    with review_label_column:
        st.markdown("**Review text**")
    with clear_column:
        st.button(
            "Clear",
            key="clear_review",
            help="Clear the review and its summary",
            on_click=clear_review,
            type="secondary",
            width="stretch",
        )
review_text = st.text_area(
    "Review text",
    height=135,
    key="review_text",
    placeholder="What did the customer think about the product?",
    label_visibility="collapsed",
)

with st.form("review_form"):
    summary_column, analyze_column = st.columns(
        [0.78, 0.22], vertical_alignment="bottom"
    )
    with summary_column:
        review_summary = st.text_input(
            "Review summary (optional)",
            key="review_summary",
            placeholder="A short headline, if available",
        )
    with analyze_column:
        analyze = st.form_submit_button(
            "Analyze sentiment",
            type="primary",
            width="stretch",
        )

predict_tab, comparison_tab, about_tab = st.tabs(
    ["Predictions", "Model comparison", "About"]
)

with predict_tab:
    if analyze:
        if not review_text.strip():
            st.warning("Please enter review text before analyzing.")
        else:
            with st.spinner("Loading models and analyzing the review..."):
                loaded_models = load_prediction_models()
                predictions = {}
                model_by_key = {model["key"]: model for model in MODELS}
                for model_key in PREDICTION_MODEL_KEYS:
                    model, vectorizer = loaded_models[model_key]
                    config = model_by_key[model_key]
                    combined_text = (
                        f"{(review_summary or '').strip()} "
                        * config["summary_repeats"]
                        + review_text.strip()
                    ).strip()
                    features = vectorizer.transform([combined_text])
                    predicted_label = int(model.predict(features)[0])
                    positive_class_index = list(model.classes_).index(1)
                    positive_probability = float(
                        model.predict_proba(features)[0][positive_class_index]
                    )
                    predictions[model_key] = (
                        predicted_label,
                        positive_probability,
                    )

            positive_votes = sum(
                label == 1 for label, _ in predictions.values()
            )
            negative_votes = len(predictions) - positive_votes
            st.info(
                f"**Model agreement:** {positive_votes} of {len(predictions)} "
                f"predict positive; {negative_votes} predict negative."
            )

            for family in dict.fromkeys(model["family"] for model in MODELS):
                family_models = [
                    model for model in MODELS if model["family"] == family
                ]
                st.subheader(family)
                columns = st.columns(len(family_models))
                for column, config in zip(columns, family_models):
                    predicted_label, positive_probability = predictions[
                        config["key"]
                    ]
                    with column:
                        with st.container(border=True):
                            st.markdown(f"**{config['representation']}**")
                            st.metric(
                                "Positive probability",
                                f"{positive_probability:.1%}",
                            )
                            if predicted_label == 1:
                                st.success("Positive sentiment")
                                confidence = positive_probability
                            else:
                                st.error("Negative sentiment")
                                confidence = 1 - positive_probability
                            st.caption(f"Prediction confidence: {confidence:.1%}")
    else:
        st.info("Enter a review or choose a sample, then analyze its sentiment.")

with comparison_tab:
    st.subheader("Held-out test metrics")
    metrics_data = pd.read_csv(PROJECT_ROOT / "data" / "model_metrics.csv")
    labels_by_key = {model["key"]: model["label"] for model in MODELS}
    metrics_data["Model"] = metrics_data["model_key"].map(labels_by_key)
    metrics_data["Training time"] = metrics_data["training_time_s"].map(
        lambda value: f"{value:.3f} s" if pd.notna(value) else "Not recorded"
    )
    metrics_display = metrics_data[
        [
            "Model",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "Training time",
        ]
    ].copy()
    for metric in ("accuracy", "precision", "recall", "f1"):
        metrics_display[metric] = metrics_display[metric].map(
            lambda value: f"{value:.4f}"
        )
    st.dataframe(
        metrics_display.rename(
            columns={
                "accuracy": "Accuracy",
                "precision": "Precision",
                "recall": "Recall",
                "f1": "F1",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Training times are four-run averages of model fitting only, measured on one machine. They vary with background load and thermal throttling."
    )

    st.subheader("Metric comparison")
    chart_data = metrics_data.set_index("Model")[
        ["accuracy", "precision", "recall", "f1"]
    ].rename(
        columns={
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
        }
    )
    st.bar_chart(
        chart_data,
        y_label="Score",
        height=360,
        width="stretch",
        sort=False,
        stack=False,
    )

    st.subheader("Confusion matrices")
    for model in MODELS:
        row = metrics_data.loc[metrics_data["model_key"] == model["key"]].iloc[0]
        with st.expander(model["label"]):
            st.dataframe(
                pd.DataFrame(
                    [
                        [int(row["tn"]), int(row["fp"])],
                        [int(row["fn"]), int(row["tp"])],
                    ],
                    index=["Actual negative", "Actual positive"],
                    columns=["Predicted negative", "Predicted positive"],
                ),
                width="stretch",
            )

    st.subheader("FNN training and validation loss")
    st.image(
        PROJECT_ROOT / "fnn_loss_experiment.png",
        caption="Finalized FNN loss curve across training epochs.",
        width="stretch",
    )

with about_tab:
    st.subheader("How it works")
    st.write(
        "Each saved model transforms the review with its paired vectorizer, then "
        "estimates positive or negative sentiment. When supplied, the review "
        "summary is repeated using the same format as that model's training data."
    )
    st.caption(
        "These are model predictions, not a substitute for reading customer feedback."
    )
