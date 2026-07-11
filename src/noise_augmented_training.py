import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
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

# Build TRAINING set (load 0,1,2) with a MIX of clean + noisy versions of each segment
# This teaches the model what faults look like even when degraded
train_snrs = [None, 20, 10, 5, 0, -5]  # clean + range of noise levels

train_rows = []
for label, loads in file_map.items():
    for load in [0, 1, 2]:
        filename = loads[load]
        path = os.path.join("data", filename)
        signal, rpm = load_de_signal(path)
        segments = segment_signal(signal, SEGMENT_LENGTH)

        for seg in segments:
            for snr in train_snrs:
                aug_seg = add_noise(seg, snr) if snr is not None else seg
                feats = extract_features(aug_seg)
                feats["label"] = label
                train_rows.append(feats)

train_df = pd.DataFrame(train_rows)
print(f"Noise-augmented training set: {len(train_df)} segments (6x original, via 6 noise conditions)")

# balance
min_count = train_df["label"].value_counts().min()
balanced_parts = [train_df[train_df["label"] == l].sample(n=min_count, random_state=42) for l in train_df["label"].unique()]
train_balanced = pd.concat(balanced_parts, ignore_index=True)

X_train, y_train = train_balanced[feature_cols], train_balanced["label"]

clf_augmented = RandomForestClassifier(n_estimators=200, random_state=42)
clf_augmented.fit(X_train, y_train)

# Test on held-out load 3, at increasing noise levels (same test as original noise_robustness_test.py)
test_snrs = [None, 20, 10, 5, 0, -5, -10, -15]
print(f"\n{'SNR':<20} {'Original Model':>16} {'Noise-Augmented Model':>22}")

# Rebuild original (clean-only trained) model for fair comparison
orig_train_rows = []
for label, loads in file_map.items():
    for load in [0, 1, 2]:
        filename = loads[load]
        path = os.path.join("data", filename)
        signal, rpm = load_de_signal(path)
        segments = segment_signal(signal, SEGMENT_LENGTH)
        for seg in segments:
            feats = extract_features(seg)
            feats["label"] = label
            orig_train_rows.append(feats)
orig_train_df = pd.DataFrame(orig_train_rows)
min_count_orig = orig_train_df["label"].value_counts().min()
orig_balanced = pd.concat([orig_train_df[orig_train_df["label"] == l].sample(n=min_count_orig, random_state=42) for l in orig_train_df["label"].unique()], ignore_index=True)
clf_original = RandomForestClassifier(n_estimators=200, random_state=42)
clf_original.fit(orig_balanced[feature_cols], orig_balanced["label"])

for snr in test_snrs:
    test_rows = []
    for label, loads in file_map.items():
        filename = loads[3]
        path = os.path.join("data", filename)
        signal, rpm = load_de_signal(path)
        segments = segment_signal(signal, SEGMENT_LENGTH)
        for seg in segments:
            noisy_seg = add_noise(seg, snr) if snr is not None else seg
            feats = extract_features(noisy_seg)
            feats["label"] = label
            test_rows.append(feats)

    test_df = pd.DataFrame(test_rows)
    X_test, y_test = test_df[feature_cols], test_df["label"]

    acc_orig = accuracy_score(y_test, clf_original.predict(X_test))
    acc_aug = accuracy_score(y_test, clf_augmented.predict(X_test))

    label_str = "Clean" if snr is None else f"SNR={snr}dB"
    print(f"{label_str:<20} {acc_orig:>16.4f} {acc_aug:>22.4f}")