# Predictive-Maintenance-using-Sensor-Data
## STEP 1 — EDA Findings
- Dataset: CWRU Bearing Dataset, 48k sampling rate, load condition 1
- 4600 samples across 10 balanced classes (460 each)
- Each sample is a 32×32 spectrogram (time-frequency representation)
- Key finding: Normal bearings show significantly lower signal energy (0.053)
  vs faulty bearings (0.10–0.67)
- Outer race faults showed non-monotonic energy behavior across severity levels
## STEP 2 — Data preprocessing

![status](https://img.shields.io/badge/status-complete-brightgreen) ![dataset](https://img.shields.io/badge/dataset-CWRU-blue)

Prepares the raw CWRU bearing dataset for both classical ML and deep learning pipelines — label encoding, train/val/test splitting, and normalization.

---

### Overview

| Item | Detail |
|---|---|
| Notebook | 01_Preprocessing.ipynb |
| Input | CWRU_48k_load_1_CNN_data.npz |
| Output | 7 .npy files (splits + label classes) |
| Library | scikit-learn, numpy |

---

### Steps performed

#### 1. Label encoding
String class names converted to integers using `LabelEncoder`.

```
0 → Ball_007    3 → IR_007    6 → Normal
1 → Ball_014    4 → IR_014    7 → OR_007
2 → Ball_021    5 → IR_021    8 → OR_014
                              9 → OR_021
```

#### 2. Two data formats prepared

| Format | Shape | Used for |
|---|---|---|
| X_flat | (4600, 1024) | Random Forest, XGBoost |
| X_cnn | (4600, 32, 32, 1) | CNN / deep learning |

#### 3. Stratified train / val / test split

```
Total  : 4600 samples
Train  : 2944  (64%)
Val    :  736  (16%)
Test   :  920  (20%)
```

> Stratified split used — each subset preserves the 10-class distribution exactly.

#### 4. Normalization (StandardScaler)

```
Train mean : 0.0000   Train std : 1.0000
Test mean  : 0.0001   Test std  : 1.0193
```

> Scaler fitted on training data only. Applied to val and test using training statistics to prevent data leakage.

---

### Outputs saved

```
X_flat_train.npy   X_flat_val.npy   X_flat_test.npy
y_train.npy        y_val.npy        y_test.npy
label_classes.npy
```

---

### Key concept — data leakage

Fitting the scaler on the full dataset before splitting would expose test-set statistics to the model during training — a form of data leakage. By fitting only on training data, the test set remains a true held-out evaluation.

---

