"""
Streamlit dashboard — live bearing-fault prediction.

Loads the four saved models from the pipeline (LSTM, CNN, FFT+RandomForest,
FFT+XGBoost) and runs a chosen vibration window through all of them side by
side. Input can be a real test-set sample or an uploaded raw window.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from src.features import WINDOW, extract_features

st.set_page_config(page_title="Bearing Fault Predictor", layout="wide")

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RAW_DATA = ROOT / "data" / "raw" / "CWRU_48k_load_1_CNN_data.npz"


# ---------------------------------------------------------------------------
# Cached loaders — models, scalers, and reference data only load once
# ---------------------------------------------------------------------------

@st.cache_resource
def load_models():
    lstm = tf.keras.models.load_model(MODELS / "lstm.keras")
    cnn = tf.keras.models.load_model(MODELS / "cnn.keras")
    rf_fft = joblib.load(MODELS / "fft_random_forest.joblib")
    xgb_fft = XGBClassifier()
    xgb_fft.load_model(MODELS / "fft_xgboost.json")
    return lstm, cnn, rf_fft, xgb_fft


@st.cache_resource
def load_scalers():
    flat_scaler = joblib.load(MODELS / "flat_feature_scaler.joblib")
    fft_scaler = joblib.load(MODELS / "fft_feature_scaler.joblib")
    fft_feature_names = joblib.load(MODELS / "fft_feature_names.joblib")
    return flat_scaler, fft_scaler, fft_feature_names


@st.cache_data
def load_reference_data():
    class_names = list(np.load(MODELS / "label_classes.npy", allow_pickle=True))
    raw = np.load(RAW_DATA)
    X_raw = raw["data"].reshape(-1, WINDOW)
    y_raw = raw["labels"]

    le = LabelEncoder()
    y_encoded = le.fit_transform(y_raw)

    X_temp, X_test_raw, y_temp, y_test = train_test_split(
        X_raw, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    return class_names, X_test_raw, y_test


def predict_all(window_raw, models, scalers):
    lstm, cnn, rf_fft, xgb_fft = models
    flat_scaler, fft_scaler, _ = scalers

    flat_scaled = flat_scaler.transform(window_raw.reshape(1, -1))
    grid = flat_scaled.reshape(1, 32, 32)

    lstm_proba = lstm.predict(grid, verbose=0)[0]
    cnn_proba = cnn.predict(grid.reshape(1, 32, 32, 1), verbose=0)[0]

    fft_feats = extract_features(window_raw.reshape(1, -1))
    fft_scaled = fft_scaler.transform(fft_feats)
    rf_proba = rf_fft.predict_proba(fft_scaled)[0]
    xgb_proba = xgb_fft.predict_proba(fft_scaled)[0]

    return {
        "LSTM": lstm_proba,
        "CNN": cnn_proba,
        "Random Forest (FFT)": rf_proba,
        "XGBoost (FFT)": xgb_proba,
    }


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

st.title("Bearing Fault Predictor")
st.caption(
    "Runs a vibration window through all four models trained in this project's pipeline "
    "(LSTM, CNN, and two FFT-feature classical models) and compares their predictions."
)

with st.spinner("Loading models..."):
    models = load_models()
    scalers = load_scalers()
    class_names, X_test_raw, y_test = load_reference_data()

st.sidebar.header("Input")
input_mode = st.sidebar.radio("Choose input source", ["Sample from test set", "Upload raw window (.npy)"])

window_raw = None
true_label = None

if input_mode == "Sample from test set":
    chosen_class = st.sidebar.selectbox("Filter by true class (optional)", ["Any"] + class_names)
    if chosen_class == "Any":
        candidate_indices = np.arange(len(y_test))
    else:
        candidate_indices = np.where(y_test == class_names.index(chosen_class))[0]

    sample_pos = st.sidebar.slider("Sample index", 0, len(candidate_indices) - 1, 0)
    sample_idx = candidate_indices[sample_pos]

    window_raw = X_test_raw[sample_idx]
    true_label = class_names[y_test[sample_idx]]
    st.sidebar.write(f"True label: **{true_label}**")

else:
    uploaded = st.sidebar.file_uploader(
        "Upload a .npy file containing a raw vibration window (1024 values, or 32x32)", type=["npy"]
    )
    if uploaded is not None:
        arr = np.load(uploaded)
        if arr.size != WINDOW:
            st.sidebar.error(f"Expected {WINDOW} values, got {arr.size}.")
        else:
            window_raw = arr.reshape(-1).astype(np.float64)

run = st.sidebar.button("Run prediction", type="primary", disabled=window_raw is None)

if window_raw is not None:
    col_input, col_results = st.columns([1, 2])

    with col_input:
        st.subheader("Input window")
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(window_raw.reshape(32, 32), cmap="viridis", aspect="auto")
        ax.axis("off")
        st.pyplot(fig)
        if true_label is not None:
            st.write(f"True label: **{true_label}**")

    if run:
        with col_results:
            st.subheader("Predictions")
            with st.spinner("Running all four models..."):
                proba_by_model = predict_all(window_raw, models, scalers)

            pred_rows = []
            for model_name, proba in proba_by_model.items():
                pred_idx = int(np.argmax(proba))
                pred_rows.append(
                    {
                        "Model": model_name,
                        "Predicted class": class_names[pred_idx],
                        "Confidence": f"{proba[pred_idx]:.1%}",
                        "Correct": (true_label is None or class_names[pred_idx] == true_label),
                    }
                )
            pred_df = pd.DataFrame(pred_rows)

            def highlight_correct(display_row):
                if true_label is None:
                    return [""] * len(display_row)
                is_correct = pred_df.loc[display_row.name, "Correct"]
                color = "background-color: #d4f7d4" if is_correct else "background-color: #f7d4d4"
                return [color] * len(display_row)

            st.dataframe(
                pred_df.drop(columns=["Correct"]).style.apply(highlight_correct, axis=1),
                width="stretch",
                hide_index=True,
            )

            all_agree = len({r["Predicted class"] for r in pred_rows}) == 1
            st.write("**All models agree**" if all_agree else "**Models disagree**")

            st.subheader("Class probabilities per model")
            proba_df = pd.DataFrame(proba_by_model, index=class_names)
            st.bar_chart(proba_df, stack=False)
else:
    st.info("Pick a test-set sample or upload a raw window from the sidebar, then click **Run prediction**.")
