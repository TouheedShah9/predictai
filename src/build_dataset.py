import numpy as np
import pandas as pd
from data_loader import load_de_signal
from feature_extraction import extract_features
import os

SEGMENT_LENGTH = 2000  # samples per segment (~0.17 sec at 12kHz)

file_map = {
    "Normal": {
        0: "Normal_0.mat", 1: "Normal_1.mat", 2: "Normal_2.mat", 3: "Normal_3.mat"
    },
    "Inner Race Fault": {
        0: "IR007_0.mat", 1: "IR007_1.mat", 2: "IR007_2.mat", 3: "IR007_3.mat"
    },
    "Ball Fault": {
        0: "B007_0.mat", 1: "B007_1.mat", 2: "B007_2.mat", 3: "B007_3.mat"
    },
    "Outer Race Fault": {
        0: "OR007_6_0.mat", 1: "OR007_6_1.mat", 2: "OR007_6_2.mat", 3: "OR007_6_3.mat"
    }
}

def segment_signal(signal, segment_length):
    """Splits a signal into non-overlapping segments, discarding any leftover tail."""
    n_segments = len(signal) // segment_length
    return [signal[i*segment_length : (i+1)*segment_length] for i in range(n_segments)]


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
            feats["filename"] = filename
            rows.append(feats)

df = pd.DataFrame(rows)
print("Before balancing:")
print(df["label"].value_counts())

# Balance classes: cap every class at the size of the smallest class
min_count = df["label"].value_counts().min()

balanced_parts = []
for label in df["label"].unique():
    class_df = df[df["label"] == label]
    sampled = class_df.sample(n=min_count, random_state=42)
    balanced_parts.append(sampled)

df_balanced = pd.concat(balanced_parts, ignore_index=True)

print(f"\nAfter balancing (capped to {min_count} per class):")
print(df_balanced["label"].value_counts())
print("\nSegments per load (balanced):")
print(df_balanced.groupby(["label", "load"]).size())

df_balanced.to_csv("data/segmented_features.csv", index=False)
print(f"\nTotal segments after balancing: {len(df_balanced)}")
print("Saved to data/segmented_features.csv")