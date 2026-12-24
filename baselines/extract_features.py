import numpy as np
import pandas as pd
from scipy import signal as scipy_signal
from scipy.stats import entropy as scipy_entropy

# supports trapz and trapezoid
_trapz = getattr(np, "trapezoid", None) or np.trapz

BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45),
}

def _band_powers(sig_1d: np.ndarray, sfreq: float) -> dict:
    # Wlech PSD band powers (absolute + relative) for one channel
    nperseg = min(len(sig_1d), int(sfreq * 4))
    if nperseg < 8:
        return {f"{b}_abs": np.nan for b in BANDS} | {f"{b}_rel": np.nan for b in BANDS}

    # Welch's method: estimates the power spectral density (how much signal power exists at each frequency)
    freqs, psd = scipy_signal.welch(sig_1d, fs=sfreq, nperseg=nperseg)
    total_power = _trapz(psd, freqs) + 1e-12    # to prevent division by zero

    out = {}
    for band, (lo, hi) in BANDS.items():
        mask = (freqs >= lo) & (freqs < hi)
        if mask.any():
            band_power = _trapz(psd[mask], freqs[mask])
        else:
            band_power = 0.0
        out[f"{band}_abs"] = band_power
        out[f"{band}_rel"] = band_power / total_power
    return out

# Hjorth parameters are time-domain EEG descriptors
def _hjorth_params(sig_1d: np.ndarray) -> dict:
    # Activity, mobility, complexity
    first_deriv = np.diff(sig_1d)
    second_deriv = np.diff(first_deriv)

    activity = np.var(sig_1d)               # signal's variance
    var_d1 = np.var(first_deriv) + 1e-12    # variances of the first derivative
    var_d2 = np.var(second_deriv) + 1e-12   # variances of the second derivative

    mobility = np.sqrt(var_d1 / (activity + 1e-12))             # Represents the mean frequency
    complexity = np.sqrt(var_d2 / var_d1) / (mobility + 1e-12)  # Represents the change in frequency

    return {"hjorth_activity": activity, "hjorth_mobility": mobility, "hjorth_complexity": complexity}

def _spectral_entropy(sig_1d: np.ndarray, sfreq: float) -> float:
    nperseg = min(len(sig_1d), int(sfreq * 4))
    if nperseg < 8:
        return np.nan
    freqs, psd = scipy_signal.welch(sig_1d, fs=sfreq, nperseg=nperseg)
    psd_norm = psd / (psd.sum() + 1e-12)
    return float(scipy_entropy(psd_norm + 1e-12))

def extract_epoch_features(sample) -> dict:
    signal = sample.signal  # (n_channels, n_timepoints)
    sfreq = sample.sfreq

    per_channel_rows = []
    for ch in range(signal.shape[0]):
        row = {}
        row.update(_band_powers(signal[ch], sfreq))
        row.update(_hjorth_params(signal[ch]))
        row["spectral_entropy"] = _spectral_entropy(signal[ch], sfreq)
        per_channel_rows.append(row)

    df_ch = pd.DataFrame(per_channel_rows)
    avg_features = df_ch.mean(numeric_only=True).to_dict()

    avg_features["subject_id"] = sample.subject_id
    avg_features["target"] = sample.target
    return avg_features

def extract_features(samples) -> pd.DataFrame:
    rows = [extract_epoch_features(s) for s in samples]
    return pd.DataFrame(rows)    

