import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from data_loader import load_de_signal
from feature_extraction import extract_features
import os
import matplotlib.pyplot as plt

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
    """Adds Gaussian noise at a target signal-to-noise ratio (in dB)."""
    signal_power = np.mean(signal ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = np.random.normal(0, np.sqrt(noise_power), len(signal))
    return signal + noise

# Train on clean loads 0,1,2 (same as before)
df = pd.read_csv("data/segmented_features.csv")
train_df = df[df["load"].isin([0, 1, 2])]
X_train, y_train = train_df[feature_cols], train_df["label"]

clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)

# Test on load 3, at increasing noise levels
snr_levels = [None, 20, 10, 5, 0, -5, -10, -15]  # extend further to find true breaking point
results = []

for snr in snr_levels:
    rows = []
    for label, loads in file_map.items():
        filename = loads[3]
        path = os.path.join("data", filename)
        signal, rpm = load_de_signal(path)
        segments = segment_signal(signal, SEGMENT_LENGTH)

        for seg in segments:
            noisy_seg = add_noise(seg, snr) if snr is not None else seg
            feats = extract_features(noisy_seg)
            feats["label"] = label
            rows.append(feats)

    test_df = pd.DataFrame(rows)
    X_test, y_test = test_df[feature_cols], test_df["label"]
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    label_str = "Clean (no noise)" if snr is None else f"SNR={snr}dB"
    results.append((label_str, acc))
    print(f"{label_str:<20} Accuracy: {acc:.4f}")

# Plot degradation curve
labels_x = [r[0] for r in results]
accs = [r[1] for r in results]

plt.figure(figsize=(8, 5))
plt.plot(labels_x, accs, marker='o', linewidth=2)
plt.ylabel("Accuracy")
plt.title("Model Accuracy vs. Injected Sensor Noise (Held-out Load 3)")
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("noise_robustness.png", dpi=150)
print("\nSaved noise_robustness.png")
plt.show()