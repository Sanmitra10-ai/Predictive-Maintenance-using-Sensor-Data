"""
Streamlit dashboard — live bearing-fault prediction.

Loads the four saved models from the pipeline (LSTM, CNN, FFT+RandomForest,
FFT+XGBoost) and runs a chosen vibration window through all of them side by
side. Input can be a real test-set sample or an uploaded raw window.
"""

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import joblib
import tensorflow as tf
from scipy.stats import skew, kurtosis
from xgboost import XGBClassifier

st.set_page_config(page_title="Bearing Fault Predictor", layout="wide")

FS = 48000
WINDOW = 1024
BAND_EDGES = np.linspace(0, FS / 2, 9)
FREQS = np.fft.rfftfreq(WINDOW, d=1 / FS)


# ---------------------------------------------------------------------------
# Cached loaders — models, scalers, and reference data only load once
# ---------------------------------------------------------------------------

@st.cache_resource
def load_models():
    lstm = tf.keras.models.load_model("best_model_lstm.keras")
    cnn = tf.keras.models.load_model("best_model_cnn.keras")
    rf_fft = joblib.load("best_model_fft_random_forest.joblib")
    xgb_fft = XGBClassifier()
    xgb_fft.load_model("best_model_fft_xgboost.json")
    return lstm, cnn, rf_fft, xgb_fft


@st.cache_resource
def load_scalers():
    flat_scaler = joblib.load("flat_feature_scaler.joblib")
    fft_scaler = joblib.load("fft_feature_scaler.joblib")
    fft_feature_names = joblib.load("fft_feature_names.joblib")
    return flat_scaler, fft_scaler, fft_feature_names


@st.cache_data
def load_reference_data():
    class_names = list(np.load("label_classes.npy", allow_pickle=True))
    raw = np.load("CWRU_48k_load_1_CNN_data.npz")
    X_raw = raw["data"].reshape(4600, -1)
    y_raw = raw["labels"]

    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split

    le = LabelEncoder()
    y_encoded = le.fit_transform(y_raw)

    X_temp, X_test_raw, y_temp, y_test = train_test_split(
        X_raw, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    return class_names, X_test_raw, y_test


def extract_fft_features(window_raw):
    """window_raw: (1024,) unscaled time-domain window -> (28,) feature vector."""
    x = window_raw.reshape(1, -1)
    feats = np.zeros((1, 28), dtype=np.float64)

    rms = np.sqrt(np.mean(x ** 2, axis=1))
    std = x.std(axis=1)
    mean_abs = np.mean(np.abs(x), axis=1)
    peak = np.max(np.abs(x), axis=1)
    p2p = x.max(axis=1) - x.min(axis=1)
    sk = skew(x, axis=1)
    ku = kurtosis(x, axis=1)
    crest = peak / (rms + 1e-12)
    shape_factor = rms / (mean_abs + 1e-12)
    impulse_factor = peak / (mean_abs + 1e-12)

    feats[:, 0:10] = np.column_stack(
        [rms, std, mean_abs, peak, p2p, sk, ku, crest, shape_factor, impulse_factor]
    )

    mag = np.abs(np.fft.rfft(x, axis=1))[:, 1:]
    f = FREQS[1:]
    total_energy = np.sum(mag ** 2, axis=1) + 1e-12

    centroid = np.sum(mag * f, axis=1) / (np.sum(mag, axis=1) + 1e-12)
    spread = np.sqrt(np.sum(mag * (f - centroid[:, None]) ** 2, axis=1) / (np.sum(mag, axis=1) + 1e-12))
    p = mag / (np.sum(mag, axis=1, keepdims=True) + 1e-12)
    spec_entropy = -np.sum(p * np.log(p + 1e-12), axis=1)
    spec_skew = skew(mag, axis=1)
    spec_kurt = kurtosis(mag, axis=1)

    dom_idx = np.argmax(mag, axis=1)
    dom_freq = f[dom_idx]
    dom_mag = mag[np.arange(1), dom_idx]

    mag_masked = mag.copy()
    mag_masked[np.arange(1), dom_idx] = -1
    dom2_idx = np.argmax(mag_masked, axis=1)
    dom2_freq = f[dom2_idx]
    dom2_mag = mag[np.arange(1), dom2_idx]

    feats[:, 10:20] = np.column_stack(
        [centroid, spread, spec_skew, spec_kurt, spec_entropy, total_energy, dom_freq, dom_mag, dom2_freq, dom2_mag]
    )

    for b in range(8):
        lo, hi = BAND_EDGES[b], BAND_EDGES[b + 1]
        band_mask = (f >= lo) & (f < hi)
        band_energy = np.sum(mag[:, band_mask] ** 2, axis=1)
        feats[:, 20 + b] = band_energy / total_energy

    return feats


def predict_all(window_raw, models, scalers):
    lstm, cnn, rf_fft, xgb_fft = models
    flat_scaler, fft_scaler, _ = scalers

    flat_scaled = flat_scaler.transform(window_raw.reshape(1, -1))
    grid = flat_scaled.reshape(1, 32, 32)

    lstm_proba = lstm.predict(grid, verbose=0)[0]
    cnn_proba = cnn.predict(grid.reshape(1, 32, 32, 1), verbose=0)[0]

    fft_feats = extract_fft_features(window_raw)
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
                use_container_width=True,
                hide_index=True,
            )

            all_agree = len({r["Predicted class"] for r in pred_rows}) == 1
            st.write("**All models agree**" if all_agree else "**Models disagree**")

            st.subheader("Class probabilities per model")
            proba_df = pd.DataFrame(proba_by_model, index=class_names)
            st.bar_chart(proba_df)
else:
    st.info("Pick a test-set sample or upload a raw window from the sidebar, then click **Run prediction**.")
