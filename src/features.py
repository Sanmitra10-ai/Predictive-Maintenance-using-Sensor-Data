"""Time- and frequency-domain features for a vibration window.

Used by notebooks/04_fft_features.ipynb (training) and app.py (inference),
so both always compute the features the same way.
"""

import numpy as np
from scipy.stats import kurtosis, skew

FS = 48000  # sampling rate, Hz
WINDOW = 1024  # samples per window
BAND_EDGES = np.linspace(0, FS / 2, 9)  # 8 equal bands across 0-24 kHz
FREQS = np.fft.rfftfreq(WINDOW, d=1 / FS)


def extract_features(X_rows):
    """Turn raw vibration windows of shape (n, 1024) into (n, 28) features."""
    n = X_rows.shape[0]
    feats = np.zeros((n, 28), dtype=np.float64)

    # ---- time domain ----
    rms = np.sqrt(np.mean(X_rows ** 2, axis=1))
    std = X_rows.std(axis=1)
    mean_abs = np.mean(np.abs(X_rows), axis=1)
    peak = np.max(np.abs(X_rows), axis=1)
    p2p = X_rows.max(axis=1) - X_rows.min(axis=1)
    sk = skew(X_rows, axis=1)
    ku = kurtosis(X_rows, axis=1)
    crest = peak / (rms + 1e-12)
    shape_factor = rms / (mean_abs + 1e-12)
    impulse_factor = peak / (mean_abs + 1e-12)

    feats[:, 0] = rms
    feats[:, 1] = std
    feats[:, 2] = mean_abs
    feats[:, 3] = peak
    feats[:, 4] = p2p
    feats[:, 5] = sk
    feats[:, 6] = ku
    feats[:, 7] = crest
    feats[:, 8] = shape_factor
    feats[:, 9] = impulse_factor

    # ---- frequency domain ----
    mag = np.abs(np.fft.rfft(X_rows, axis=1))[:, 1:]  # drop DC bin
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
    dom_mag = mag[np.arange(n), dom_idx]

    mag_masked = mag.copy()
    mag_masked[np.arange(n), dom_idx] = -1
    dom2_idx = np.argmax(mag_masked, axis=1)
    dom2_freq = f[dom2_idx]
    dom2_mag = mag[np.arange(n), dom2_idx]

    feats[:, 10] = centroid
    feats[:, 11] = spread
    feats[:, 12] = spec_skew
    feats[:, 13] = spec_kurt
    feats[:, 14] = spec_entropy
    feats[:, 15] = total_energy
    feats[:, 16] = dom_freq
    feats[:, 17] = dom_mag
    feats[:, 18] = dom2_freq
    feats[:, 19] = dom2_mag

    for b in range(8):
        lo, hi = BAND_EDGES[b], BAND_EDGES[b + 1]
        band_mask = (f >= lo) & (f < hi)
        band_energy = np.sum(mag[:, band_mask] ** 2, axis=1)
        feats[:, 20 + b] = band_energy / total_energy

    return feats


FEATURE_NAMES = [
    'rms', 'std', 'mean_abs', 'peak', 'peak2peak', 'skewness', 'kurtosis',
    'crest_factor', 'shape_factor', 'impulse_factor',
    'spectral_centroid', 'spectral_spread', 'spectral_skewness', 'spectral_kurtosis',
    'spectral_entropy', 'spectral_energy', 'dominant_freq', 'dominant_mag',
    'dominant_freq_2', 'dominant_mag_2',
] + [f'band_energy_frac_{b}' for b in range(8)]
