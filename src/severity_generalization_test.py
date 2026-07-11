import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from data_loader import load_de_signal
from feature_extraction import extract_features
import os
import matplotlib.pyplot as plt

SEGMENT_LENGTH = 2000
feature_cols = ["rms", "kurtosis", "skewness", "crest_factor", "spectral_energy"]

# Train ONLY on 0.007" defect files (loads 0,1,2 -- same as our original classifier)
train_file_map = {
    "Normal": ["Normal_0.mat", "Normal_1.mat", "Normal_2.mat"],
    "Inner Race Fault": ["IR007_0.mat", "IR007_1.mat", "IR007_2.mat"],
    "Ball Fault": ["B007_0.mat", "B007_1.mat", "B007_2.mat"],
    "Outer Race Fault": ["OR007_6_0.mat", "OR007_6_1.mat", "OR007_6_2.mat"]
}

# Test on NEVER-SEEN severities: 0.014" and 0.021", all at 0 HP
test_014_map = {
    "Inner Race Fault": "IR014_0.mat",
    "Ball Fault": "B014_0.mat",
    "Outer Race Fault": "OR014_6_0.mat"
}
test_021_map = {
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

# Train
train_df = build_rows(train_file_map)
min_count = train_df["label"].value_counts().min()
balanced_parts = [train_df[train_df["label"] == l].sample(n=min_count, random_state=42) for l in train_df["label"].unique()]
train_balanced = pd.concat(balanced_parts, ignore_index=True)

X_train, y_train = train_balanced[feature_cols], train_balanced["label"]
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)
print(f"Trained on 0.007\" defects only: {len(X_train)} segments\n")

# Test on each unseen severity
for severity_name, test_map in [("0.014\" (never seen)", test_014_map), ("0.021\" (never seen)", test_021_map)]:
    test_df = build_rows(test_map)
    X_test, y_test = test_df[feature_cols], test_df["label"]
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"=== Testing on {severity_name} defect severity ===")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, zero_division=0))
    print()