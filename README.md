# Predictive Maintenance: Bearing Fault Classification

![Python](https://img.shields.io/badge/Python-3.12-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red)
![Dataset](https://img.shields.io/badge/Dataset-CWRU-lightgrey)

Classifies the condition of a rolling-element bearing from a short vibration signal: healthy, or one of nine faults (three locations × three sizes). The best model, a bidirectional LSTM, reaches **97.5% test accuracy** across the 10 classes.

The project compares Random Forest, XGBoost, CNN and LSTM models, tests whether frequency-domain features help, explains the best model with SHAP, and includes a Streamlit dashboard that runs four trained models side by side.

![Dashboard showing one vibration window classified by all four models](figures/dashboard.png)

## Results

Scores on the held-out test set (920 windows):

| Model | Input | Accuracy | Macro F1 |
|---|---|---|---|
| **Bidirectional LSTM** | Raw window as a 32-step sequence | **97.50%** | **97.52%** |
| XGBoost | 28 engineered features | 96.09% | 96.07% |
| CNN | Raw window as a 32×32 grid | 95.43% | 95.38% |
| Random Forest | 28 engineered features | 94.24% | 94.24% |
| Random Forest | Raw window, flattened | 80.76% | 80.70% |
| XGBoost | Raw window, flattened | 77.07% | 77.41% |

### What I found

- **Feature engineering mattered more than the choice of classical model.** Replacing 1,024 raw values with 28 time- and frequency-domain features raised XGBoost from 77% to 96%.
- **One pair of faults is hard to separate.** The CNN labelled 25% of `OR_014` windows as `Ball_007`. The same error fell to 13.0% with Random Forest on engineered features, 8.7% with XGBoost, and 4.3% with the LSTM.
- **High-frequency energy helps separate that pair.** The energy share in the 18–21 kHz band was the most important feature for telling them apart.
- **The LSTM uses the whole window.** SHAP attributions are spread over many timesteps, not concentrated at one point.

<p align="center">
  <img src="figures/lstm_confusion_matrix.png" width="48%" alt="LSTM confusion matrix on the test set">
  <img src="figures/fft_feature_importance.png" width="48%" alt="Most important features for separating OR_014 from Ball_007">
</p>

## Dataset

[CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter) vibration data, sampled at 48 kHz under motor load 1.

- 4,600 windows of 1,024 samples each (about 21 ms), stored as 32×32 grids
- 10 balanced classes, 460 windows each
- Split: 2,944 train / 736 validation / 920 test, stratified by class

| Class | Meaning |
|---|---|
| `Normal` | Healthy bearing |
| `Ball_007`, `Ball_014`, `Ball_021` | Fault on a rolling ball |
| `IR_007`, `IR_014`, `IR_021` | Fault on the inner race |
| `OR_007`, `OR_014`, `OR_021` | Fault on the outer race |

The number is the fault diameter in thousandths of an inch, so `007` means 0.007".

## Quick start

```bash
git clone https://github.com/Sanmitra10-ai/Predictive-Maintenance-using-Sensor-Data.git
cd Predictive-Maintenance-using-Sensor-Data
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The trained models and raw data are included, so the dashboard works without retraining. Pick a test sample, or upload your own `.npy` file with 1,024 raw values sampled at 48 kHz.

## Reproduce the pipeline

Run the notebooks in order. Notebooks 03–06 need the files that `02_preprocessing` writes to `data/processed/`.

| Notebook | What it does |
|---|---|
| `01_eda` | Class balance, sample windows, signal intensity per class |
| `02_preprocessing` | Label encoding, stratified split, scaling fitted on training data only |
| `03_baseline_models` | Random Forest, XGBoost and CNN on raw windows, with error analysis |
| `04_fft_features` | 28 engineered features, then Random Forest and XGBoost on them |
| `05_lstm` | Bidirectional LSTM |
| `06_shap_analysis` | SHAP explanations for the LSTM |

To run them all from the command line:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

This overwrites the saved models and figures. CNN and LSTM scores can shift by about a percentage point between runs and machines.

## Project structure

```
├── app.py               Streamlit dashboard
├── src/features.py      Feature extraction shared by notebook 04 and the dashboard
├── notebooks/           Pipeline, numbered in run order
├── models/              Trained models, scalers and class names
├── data/raw/            CWRU windows (.npz)
├── data/processed/      Train/val/test arrays, created by notebook 02
├── figures/             Plots saved by the notebooks
└── requirements.txt     Pinned dependencies
```

## Limitations

- The windows in each class are consecutive slices of one continuous recording, and the split is random. Training and test windows therefore come from the same recordings, so these scores do not show how well the models handle a different bearing or machine.
- Only one motor load is covered. Other loads and speeds are untested.
- The faults were made artificially in a lab. The models identify an existing fault; they do not predict remaining useful life.

**Next steps:** test on the other CWRU motor loads, then on a separate bearing dataset.

## Author

**Sanmitra Dhamane** · [GitHub](https://github.com/Sanmitra10-ai)
