# Predictive Maintenance of Sensors — Bearing Fault Classification

## What this is

A predictive-maintenance pipeline that classifies rolling-element bearing faults from raw vibration sensor data. Given a short window of accelerometer readings, the models predict which of 10 states the bearing is in — healthy, or one of 9 fault types (fault location × fault severity). This is the classic use case for predictive maintenance: catching a specific, sized fault from vibration alone, before it causes a breakdown.

## The data

Source: **CWRU (Case Western Reserve University) Bearing Data Center** dataset, drive-end accelerometer, 48 kHz sampling rate, motor load 1 (`CWRU_48k_load_1_CNN_data.npz`).

- **4,600 samples**, perfectly balanced — 460 per class
- Each sample is a **1024-value vibration window**, pre-reshaped into a **32×32 float64 grid** (`data`: shape `(4600, 32, 32)`)
- **10 classes** (`labels`): `Normal`, `Ball_007`, `Ball_014`, `Ball_021`, `IR_007`, `IR_014`, `IR_021`, `OR_007`, `OR_014`, `OR_021` — ball / inner-race (IR) / outer-race (OR) faults at 3 severities (0.007", 0.014", 0.021" fault diameter)
- Raw signal amplitude range: roughly -6.3 to 6.8, mean ≈ 0

## The pipeline

Notebooks run in order — each one reads the previous stage's saved output. `01_Preprocessing.ipynb` is the only stage that writes the canonical train/val/test split to disk; every later notebook either loads those files directly or (in `03_FFT_Features.ipynb`) recreates the exact same split from the raw `.npz` with an assertion to prove it matches.

```
CWRU_48k_load_1_CNN_data.npz  (raw 32x32 windows + string labels)
        │
        ▼
01_EDA.ipynb                   Visual exploration only — class balance, per-class
                                sample images, normal-vs-fault comparison.
                                → class_distribution.png, sample_per_class.png,
                                  normal_vs_faults.png
        │
        ▼
01_Preprocessing.ipynb         Label-encode → flatten (4600,1024) → stratified
                                80/20 split, then 80/20 of the remainder
                                (train 2944 / val 736 / test 920) → StandardScaler
                                fit on train only.
                                → X_flat_{train,val,test}.npy
                                → y_{train,val,test}.npy
                                → label_classes.npy
        │
        ▼
02_Modeling.ipynb              Baseline models on the preprocessed split:
                                  • Random Forest & XGBoost on flattened+scaled features
                                  • CNN on the same data reshaped to (32,32,1)
                                Evaluates all three (accuracy, macro F1, per-class
                                report, confusion matrix), saves whichever of the
                                three wins as the notebook's "best model", and adds
                                an error-analysis section once OR_014/Ball_007 turns
                                out to be the dominant confusion pair.
                                → best_model_cnn.keras, error_analysis_*.png
        │
        ▼
03_FFT_Features.ipynb          Reconstructs the identical split from the raw .npz
                                (asserted against the saved y_*.npy), then engineers
                                28 time-domain + frequency-domain (FFT) descriptors
                                per window — RMS/kurtosis/crest factor, spectral
                                centroid/entropy/spread, dominant frequencies, and
                                8-band energy fractions. Retrains RF & XGBoost on
                                these engineered features instead of raw values, and
                                ranks which spectral features actually separate
                                OR_014 from Ball_007.
                                → best_model_fft_random_forest.joblib
                                → best_model_fft_xgboost.json
                                → fft_feature_scaler.joblib, fft_feature_names.joblib
                                → fft_analysis_*.png
        │
        ▼
04_LSTM.ipynb                  Loads the same preprocessed split, reshapes each
                                window to a (32, 32) sequence (32 timesteps of a
                                32-dim vector, read row-by-row), and trains a
                                bidirectional 2-layer LSTM. This became the overall
                                best-performing model.
                                → best_model_lstm.keras
        │
        ▼
05_SHAP_Analysis.ipynb         Explainability pass on the best model (the LSTM).
                                shap.DeepExplainer fails outright on this
                                TensorFlow 2.21 / Keras 3 model (gradient-registry
                                lookup error), so this uses shap.GradientExplainer
                                instead — per-pixel, per-class attribution over the
                                32x32 window, plus a per-timestep and OR_014/
                                Ball_007-focused deep dive.
                                → shap_analysis_*.png
```

### Why the pipeline branches the way it does

Every later stage exists because of something the previous stage found:

1. `02_Modeling.ipynb` showed the CNN comfortably beats raw-feature RF/XGBoost (96% vs ~80% test accuracy), but **all three raw-feature models concentrate their errors almost entirely on one pair of classes: OR_014 ↔ Ball_007** — visually near-duplicate in the raw 32×32 time-domain window.
2. `03_FFT_Features.ipynb` tested whether frequency-domain features separate that pair better than raw amplitude values. They do — XGBoost on 28 engineered FFT features jumped from 77% to 96% test accuracy, and OR_014→Ball_007 errors dropped from up to 25% to under 9%. Feature importance pointed at specific energy bands (notably a high-frequency band and the spectral centroid) as the actual signal.
3. `04_LSTM.ipynb` tested a sequence model as a third angle. It won outright — 97.5% test accuracy, and the lowest OR_014/Ball_007 confusion of any approach (~4-7%).
4. `05_SHAP_Analysis.ipynb` explains *why* the winning LSTM works: it isn't relying on one specific timestep to tell OR_014 and Ball_007 apart — SHAP shows a distributed pattern spread across most of the window for both classes, which is consistent with why a purely spatial method (CNN) struggled more than a sequential one.

## Results

| Model | Feature representation | Val Accuracy | Val Macro F1 | Test Accuracy | Test Macro F1 |
|---|---|---|---|---|---|
| **LSTM (bidirectional)** | raw window as (32,32) sequence | **98.51%** | **98.50%** | **97.50%** | **97.52%** |
| XGBoost | 28 engineered FFT features | 97.15% | 97.13% | 96.09% | 96.07% |
| CNN | raw window as (32,32,1) image | 96.60% | 96.52% | 95.43% | 95.38% |
| Random Forest | 28 engineered FFT features | 94.97% | 94.96% | 94.24% | 94.24% |
| Random Forest | raw flattened (1024,) | 81.25% | 80.96% | 80.76% | 80.70% |
| XGBoost | raw flattened (1024,) | 77.72% | 77.77% | 77.07% | 77.41% |

OR_014 / Ball_007 confusion specifically (test set, OR_014 → Ball_007 error rate): CNN up to 25% → FFT+RF 13.0% → FFT+XGBoost 8.7% → **LSTM 4.3%**.

## Dashboard

`app.py` is a Streamlit app for live prediction — pick a sample from the test set (optionally filtered by true class) or upload a raw 1024-value/32×32 vibration window (`.npy`), and it runs the window through **all four saved models** (LSTM, CNN, Random Forest on FFT features, XGBoost on FFT features) side by side: predicted class + confidence per model, whether they agree, and a full per-class probability chart.

It depends on every artifact stage 2-4 produce (`flat_feature_scaler.joblib`, `fft_feature_scaler.joblib`, `fft_feature_names.joblib`, and all four `best_model_*` files), so run the notebooks at least once before launching it:

```bash
streamlit run app.py
```

## Repository layout

```
CWRU_48k_load_1_CNN_data.npz    Raw dataset (input to 01_EDA and 03_FFT_Features)

01_EDA.ipynb                    Stage 1: exploration
01_Preprocessing.ipynb          Stage 2: encode/split/scale, writes the .npy split below
02_Modeling.ipynb               Stage 3: RF / XGBoost / CNN baselines + error analysis
03_FFT_Features.ipynb           Stage 4: FFT feature engineering + RF / XGBoost
04_LSTM.ipynb                   Stage 5: LSTM (best model)
05_SHAP_Analysis.ipynb          Stage 6: SHAP explainability on the LSTM

X_flat_{train,val,test}.npy     Scaled, flattened (1024,) features — split saved by 01_Preprocessing
y_{train,val,test}.npy          Integer-encoded labels for the same split
label_classes.npy               LabelEncoder class order (index -> class name)
flat_feature_scaler.joblib      StandardScaler fit on flattened raw windows (needed for CNN/LSTM inference)

app.py                          Streamlit live-prediction dashboard (all 4 models)

best_model_cnn.keras            Best of {RF, XGBoost, CNN} from 02_Modeling.ipynb
best_model_lstm.keras           LSTM from 04_LSTM.ipynb — the overall best model
best_model_fft_random_forest.joblib   RF trained on FFT features (03_FFT_Features.ipynb)
best_model_fft_xgboost.json           XGBoost trained on FFT features (03_FFT_Features.ipynb)
fft_feature_scaler.joblib             StandardScaler fit on the 28 FFT features (needed at inference time)
fft_feature_names.joblib              Ordered list of the 28 FFT feature names

*.png                           Figures generated by each notebook (EDA plots,
                                 error-analysis grids, FFT spectra, SHAP heatmaps)

requirements.txt                Pinned package versions used to run this pipeline
```

To run inference with either FFT model on a new raw window: extract the same 28 features (the `extract_features` function in `03_FFT_Features.ipynb`), transform with `fft_feature_scaler.joblib`, then `joblib.load('best_model_fft_random_forest.joblib').predict(...)` or load `best_model_fft_xgboost.json` into an `XGBClassifier`.

## Running it

```bash
pip install -r requirements.txt
```

Then run the notebooks **in numeric order** (01 → 05) — each depends on files written by the ones before it. Either open them in Jupyter and run all cells, or execute headlessly, e.g.:

```bash
jupyter nbconvert --to notebook --execute --inplace 01_Preprocessing.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_Modeling.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_FFT_Features.ipynb
jupyter nbconvert --to notebook --execute --inplace 04_LSTM.ipynb
jupyter nbconvert --to notebook --execute --inplace 05_SHAP_Analysis.ipynb
```

`01_EDA.ipynb` can be run any time — it only reads the raw `.npz` and doesn't feed the rest of the pipeline.
