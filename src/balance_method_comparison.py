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

# Build FULL (unbalanced) dataset -- keep all segments, no downsampling
rows = []
for label, loads in file_map.items():
    for load, filename in loads.items():
        path = os.path.join("data", filename)
        signal, rpm = load_de_signal(path)
        segments = segment_signal(signal, SEGMENT_LENGTH)
        for seg in segments:
            feats = extract_features(seg)
            feats["label"] = label
            feats["load"] = load
            rows.append(feats)

df = pd.DataFrame(rows)
train_df = df[df["load"].isin([0, 1, 2])]
test_df = df[df["load"] == 3]  # natural, unbalanced test set too -- realistic scenario

print("Training set class distribution (BEFORE any balancing):")
print(train_df["label"].value_counts())

X_train_full, y_train_full = train_df[feature_cols], train_df["label"]
X_test, y_test = test_df[feature_cols], test_df["label"]

# Method 1: Downsampling (what we did originally)
min_count = train_df["label"].value_counts().min()
downsampled_parts = [train_df[train_df["label"] == l].sample(n=min_count, random_state=42) for l in train_df["label"].unique()]
train_downsampled = pd.concat(downsampled_parts, ignore_index=True)
X_train_down, y_train_down = train_downsampled[feature_cols], train_downsampled["label"]

clf_downsample = RandomForestClassifier(n_estimators=200, random_state=42)
clf_downsample.fit(X_train_down, y_train_down)
y_pred_down = clf_downsample.predict(X_test)
acc_down = accuracy_score(y_test, y_pred_down)

# Method 2: Class-weighting (keep ALL data, penalize majority class in the loss)
clf_weighted = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
clf_weighted.fit(X_train_full, y_train_full)
y_pred_weighted = clf_weighted.predict(X_test)
acc_weighted = accuracy_score(y_test, y_pred_weighted)

print(f"\n{'Method':<30} {'Train size':>12} {'Accuracy':>10}")
print(f"{'Downsampling':<30} {len(X_train_down):>12} {acc_down:>10.4f}")
print(f"{'Class-weighting (all data)':<30} {len(X_train_full):>12} {acc_weighted:>10.4f}")

print("\n--- Downsampling classification report ---")
print(classification_report(y_test, y_pred_down, zero_division=0))
print("\n--- Class-weighting classification report ---")
print(classification_report(y_test, y_pred_weighted, zero_division=0))