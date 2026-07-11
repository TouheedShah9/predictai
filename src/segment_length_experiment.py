import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from data_loader import load_de_signal
from feature_extraction import extract_features
import os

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

def build_and_evaluate(segment_length):
    rows = []
    for label, loads in file_map.items():
        for load, filename in loads.items():
            path = os.path.join("data", filename)
            signal, rpm = load_de_signal(path)
            segments = segment_signal(signal, segment_length)
            for seg in segments:
                feats = extract_features(seg)
                feats["label"] = label
                feats["load"] = load
                rows.append(feats)

    df = pd.DataFrame(rows)
    min_count = df["label"].value_counts().min()
    if min_count < 5:
        return None, min_count

    balanced_parts = [df[df["label"] == l].sample(n=min_count, random_state=42) for l in df["label"].unique()]
    df_balanced = pd.concat(balanced_parts, ignore_index=True)

    train_df = df_balanced[df_balanced["load"].isin([0, 1, 2])]
    test_df = df_balanced[df_balanced["load"] == 3]

    X_train, y_train = train_df[feature_cols], train_df["label"]
    X_test, y_test = test_df[feature_cols], test_df["label"]

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    return accuracy_score(y_test, y_pred), min_count


segment_lengths = [500, 1000, 2000, 4000, 8000]

print(f"{'Segment Length':>16} {'Time(ms)':>10} {'Segments/class':>16} {'Accuracy':>10}")
for seg_len in segment_lengths:
    acc, count = build_and_evaluate(seg_len)
    time_ms = (seg_len / 12000) * 1000
    if acc is None:
        print(f"{seg_len:>16} {time_ms:>10.1f} {count:>16} {'SKIPPED (too few)':>10}")
    else:
        print(f"{seg_len:>16} {time_ms:>10.1f} {count:>16} {acc:>10.4f}")