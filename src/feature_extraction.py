import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from scipy.fft import rfft, rfftfreq
from data_loader import load_de_signal
import os

def extract_features(signal, fs=12000):
    """
    Converts a raw vibration signal into a feature vector.
    fs = sampling frequency in Hz (CWRU drive-end = 12000 Hz)
    """
    rms = np.sqrt(np.mean(signal**2))
    kurt = kurtosis(signal)
    sk = skew(signal)
    peak = np.max(np.abs(signal))
    crest_factor = peak / rms

    fft_vals = np.abs(rfft(signal))
    spectral_energy = np.sum(fft_vals**2)

    return {
        "rms": rms,
        "kurtosis": kurt,
        "skewness": sk,
        "crest_factor": crest_factor,
        "spectral_energy": spectral_energy
    }


if __name__ == "__main__":
    file_map = {
        "Normal": ["Normal_0.mat", "Normal_1.mat", "Normal_2.mat", "Normal_3.mat"],
        "Inner Race Fault": ["IR007_0.mat", "IR007_1.mat", "IR007_2.mat", "IR007_3.mat"],
        "Ball Fault": ["B007_0.mat", "B007_1.mat", "B007_2.mat", "B007_3.mat"],
        "Outer Race Fault": ["OR007_6_0.mat", "OR007_6_1.mat", "OR007_6_2.mat", "OR007_6_3.mat"]
    }

    rows = []
    for label, filenames in file_map.items():
        for filename in filenames:
            path = os.path.join("data", filename)
            signal, rpm = load_de_signal(path)
            feats = extract_features(signal)
            feats["label"] = label
            feats["filename"] = filename
            feats["rpm"] = rpm
            rows.append(feats)

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    df.to_csv("data/features.csv", index=False)
    print("\nSaved feature table to data/features.csv")