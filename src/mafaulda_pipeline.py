import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from feature_extraction import extract_features
import os
import matplotlib.pyplot as plt

SEGMENT_LENGTH = 8333  # matches CWRU's ~167ms window, scaled for 50kHz sampling rate
RADIAL_COL = 2  # underhang radial accelerometer (0-indexed)

file_map = {
    "Normal": ["normal/12.288.csv", "normal/16.1792.csv", "normal/20.2752.csv", "normal/24.576.csv"],
    "Ball Fault": ["ball_fault/13.1072.csv", "ball_fault/18.6368.csv", "ball_fault/22.7328.csv", "ball_fault/26.624.csv"],
    "Cage Fault": ["cage_fault/13.312.csv", "cage_fault/17.408.csv", "cage_fault/21.2992.csv", "cage_fault/25.6.csv"],
    "Outer Race Fault": ["outer_race/15.5648.csv", "outer_race/20.6848.csv", "outer_race/26.624.csv", "outer_race/32.768.csv"]
}

def segment_signal(signal, segment_length):
    n_segments = len(signal) // segment_length
    return [signal[i*segment_length:(i+1)*segment_length] for i in range(n_segments)]

rows = []
for label, files in file_map.items():
    for rel_path in files:
        path = os.path.join("data", "mafaulda", rel_path)
        df = pd.read_csv(path, header=None)
        signal = df[RADIAL_COL].values

        segments = segment_signal(signal, SEGMENT_LENGTH)
        for i, seg in enumerate(segments):
            feats = extract_features(seg, fs=50000)  # MaFaulDa sampling rate
            feats["label"] = label
            feats["file"] = rel_path
            rows.append(feats)

df_all = pd.DataFrame(rows)
print("Segments per class:")
print(df_all["label"].value_counts())

# balance classes
min_count = df_all["label"].value_counts().min()
balanced_parts = [df_all[df_all["label"] == l].sample(n=min_count, random_state=42) for l in df_all["label"].unique()]
df_balanced = pd.concat(balanced_parts, ignore_index=True)

print(f"\nBalanced to {min_count} per class, total: {len(df_balanced)}")

# Leakage-aware split: split by SOURCE FILE, not randomly by segment
# Hold out a MIDDLE-frequency file (index 2) instead of the highest extreme,
# to test whether failure is specifically an extrapolation problem
feature_cols = ["rms", "kurtosis", "skewness", "crest_factor", "spectral_energy"]

train_rows, test_rows = [], []
for label, files in file_map.items():
    train_files = [files[0], files[1], files[3]]  # skip index 2, use it as held-out
    test_file = files[2]
    class_df = df_balanced[df_balanced["label"] == label]
    train_rows.append(class_df[class_df["file"].isin(train_files)])
    test_rows.append(class_df[class_df["file"] == test_file])

train_df = pd.concat(train_rows, ignore_index=True)
test_df = pd.concat(test_rows, ignore_index=True)

X_train, y_train = train_df[feature_cols], train_df["label"]
X_test, y_test = test_df[feature_cols], test_df["label"]

print(f"\nMaFaulDa Train: {len(X_train)} segments (3 files/class)")
print(f"MaFaulDa Test:  {len(X_test)} segments (1 held-out MIDDLE-range file/class)")

clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"\nMaFaulDa leakage-aware accuracy (middle-file held out): {acc:.4f}")
print("\nClassification report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Confusion matrix
labels = sorted(y_test.unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)

fig, ax = plt.subplots(figsize=(7, 6))
ax.imshow(cm, cmap="Greens")
ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=45, ha="right"); ax.set_yticklabels(labels)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title(f"MaFaulDa Confusion Matrix (Middle-file held out)\nAccuracy: {acc:.2%}")
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max()/2 else "black")
plt.tight_layout()
plt.savefig("mafaulda_confusion_matrix_middle.png", dpi=150)
print("\nSaved mafaulda_confusion_matrix_middle.png")
plt.show()