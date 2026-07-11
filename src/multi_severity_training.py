import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from data_loader import load_de_signal
from feature_extraction import extract_features
import os

SEGMENT_LENGTH = 2000
feature_cols = ["rms", "kurtosis", "skewness", "crest_factor", "spectral_energy"]

# Train on 0.007" (loads 0,1,2) COMBINED WITH 0.014" (load 0 only, all we have)
train_007 = {
    "Normal": ["Normal_0.mat", "Normal_1.mat", "Normal_2.mat"],
    "Inner Race Fault": ["IR007_0.mat", "IR007_1.mat", "IR007_2.mat"],
    "Ball Fault": ["B007_0.mat", "B007_1.mat", "B007_2.mat"],
    "Outer Race Fault": ["OR007_6_0.mat", "OR007_6_1.mat", "OR007_6_2.mat"]
}
train_014 = {
    "Inner Race Fault": ["IR014_0.mat"],
    "Ball Fault": ["B014_0.mat"],
    "Outer Race Fault": ["OR014_6_0.mat"]
}

# Test on 0.021" -- COMPLETELY UNSEEN severity, never in training
test_021 = {
    "Inner Race Fault": "IR021_0.mat",
    "Ball Fault": "B021_0.mat",
    "Outer Race Fault": "OR021_6_0.mat"
}

def segment_signal(signal, segment_length):
    n_segments = len(signal) // segment_length
    return [signal[i*segment_length:(i+1)*segment_length] for i in range(n_segments)]

def build_rows(file_map):
    rows = []
    for label, filenames in file_map.items():
        if isinstance(filenames, str):
            filenames = [filenames]
        for filename in filenames:
            path = os.path.join("data", filename)
            signal, rpm = load_de_signal(path)
            segments = segment_signal(signal, SEGMENT_LENGTH)
            for seg in segments:
                feats = extract_features(seg)
                feats["label"] = label
                rows.append(feats)
    return pd.DataFrame(rows)

# Build combined multi-severity training set
df_007 = build_rows(train_007)
df_014 = build_rows(train_014)
train_df = pd.concat([df_007, df_014], ignore_index=True)

print("Multi-severity training set (0.007\" + 0.014\" combined):")
print(train_df["label"].value_counts())

min_count = train_df["label"].value_counts().min()
balanced_parts = [train_df[train_df["label"] == l].sample(n=min_count, random_state=42) for l in train_df["label"].unique()]
train_balanced = pd.concat(balanced_parts, ignore_index=True)

X_train, y_train = train_balanced[feature_cols], train_balanced["label"]
clf_multi = RandomForestClassifier(n_estimators=200, random_state=42)
clf_multi.fit(X_train, y_train)

# Test on unseen 0.021"
test_df = build_rows(test_021)
X_test, y_test = test_df[feature_cols], test_df["label"]
y_pred = clf_multi.predict(X_test)
acc_multi = accuracy_score(y_test, y_pred)

print(f"\n=== Multi-severity model tested on UNSEEN 0.021\" ===")
print(f"Accuracy: {acc_multi:.4f}  (single-severity baseline was 0.6484)")
print(classification_report(y_test, y_pred, zero_division=0))