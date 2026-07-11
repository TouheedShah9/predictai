import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from data_loader import load_de_signal
from feature_extraction import extract_features
import os

SEGMENT_LENGTH = 2000
feature_cols = ["rms", "kurtosis", "skewness", "crest_factor", "spectral_energy"]

file_map = {
    "Normal": {0: "Normal_0.mat", 1: "Normal_1.mat", 2: "Normal_2.mat", 3: "Normal_3.mat"},
    "Inner Race Fault": {0: "IR007_0.mat", 1: "IR007_1.mat", 2: "IR007_2.mat", 3: "IR007_3.mat"},
    "Ball Fault": {0: "B007_0.mat", 1: "B007_1.mat", 2: "B007_2.mat", 3: "B007_3.mat"},
    "Outer Race Fault": {0: "OR007_6_0.mat", 1: "OR007_6_1.mat", 2: "OR007_6_2.mat", 3: "OR007_6_3.mat"}
}

def segment_signal(signal, segment_length):
    n_segments = len(signal) // segment_length
    return [signal[i*segment_length:(i+1)*segment_length] for i in range(n_segments)]

def add_noise(signal, snr_db):
    signal_power = np.mean(signal ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = np.random.normal(0, np.sqrt(noise_power), len(signal))
    return signal + noise

# Train clean classifier on loads 0,1,2 (same as before)
df = pd.read_csv("data/segmented_features.csv")
train_df = df[df["load"].isin([0, 1, 2])]
X_train, y_train = train_df[feature_cols], train_df["label"]
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)

# Build test set (load 3) at clean vs SNR=-5dB, compare feature values AND predictions
rows_clean, rows_noisy = [], []
for label, loads in file_map.items():
    filename = loads[3]
    path = os.path.join("data", filename)
    signal, rpm = load_de_signal(path)
    segments = segment_signal(signal, SEGMENT_LENGTH)

    for seg in segments:
        clean_feats = extract_features(seg)
        clean_feats["label"] = label
        rows_clean.append(clean_feats)

        noisy_seg = add_noise(seg, -5)
        noisy_feats = extract_features(noisy_seg)
        noisy_feats["label"] = label
        rows_noisy.append(noisy_feats)

clean_df = pd.DataFrame(rows_clean)
noisy_df = pd.DataFrame(rows_noisy)

print("=== Feature averages: CLEAN vs SNR=-5dB, by true class ===\n")
for label in file_map.keys():
    print(f"--- {label} ---")
    clean_avg = clean_df[clean_df["label"] == label][feature_cols].mean()
    noisy_avg = noisy_df[noisy_df["label"] == label][feature_cols].mean()
    comparison = pd.DataFrame({"clean": clean_avg, "noisy(-5dB)": noisy_avg})
    comparison["pct_change"] = ((comparison["noisy(-5dB)"] - comparison["clean"]) / comparison["clean"].abs()) * 100
    print(comparison.to_string())
    print()

# What does the model actually predict at -5dB?
X_noisy = noisy_df[feature_cols]
y_noisy_true = noisy_df["label"]
y_noisy_pred = clf.predict(X_noisy)

print("=== What the model predicts at SNR=-5dB (regardless of true class) ===")
print(pd.Series(y_noisy_pred).value_counts())