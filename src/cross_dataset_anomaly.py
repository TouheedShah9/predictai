import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from feature_extraction import extract_features
from data_loader import load_de_signal
import os

feature_cols = ["rms", "kurtosis", "skewness", "crest_factor", "spectral_energy"]
SEGMENT_LENGTH = 2000

# --- Train autoencoder on CWRU healthy data only (same as before) ---
df = pd.read_csv("data/segmented_features.csv")
df["spectral_energy"] = np.log1p(df["spectral_energy"])
train_healthy = df[(df["label"] == "Normal") & (df["load"].isin([0, 1, 2]))]

scaler = StandardScaler()
X_train = scaler.fit_transform(train_healthy[feature_cols])
X_train_t = torch.tensor(X_train, dtype=torch.float32)

class Autoencoder(nn.Module):
    def __init__(self, input_dim=5, bottleneck_dim=2):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, 4), nn.ReLU(), nn.Linear(4, bottleneck_dim))
        self.decoder = nn.Sequential(nn.Linear(bottleneck_dim, 4), nn.ReLU(), nn.Linear(4, input_dim))
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z

model = Autoencoder()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()
for epoch in range(200):
    optimizer.zero_grad()
    reconstructed, _ = model(X_train_t)
    loss = loss_fn(reconstructed, X_train_t)
    loss.backward()
    optimizer.step()

def reconstruction_errors(X):
    with torch.no_grad():
        reconstructed, _ = model(X)
        return torch.mean((reconstructed - X) ** 2, dim=1).numpy()

train_errors = reconstruction_errors(X_train_t)
threshold = np.percentile(train_errors, 95)
print(f"Anomaly threshold (from CWRU healthy training): {threshold:.4f}\n")

# --- Now build MaFaulDa faulty features (genuinely unseen machine, sensors, faults) ---
mafaulda_files = {
    "MaFaulDa Ball Fault": ["ball_fault/13.1072.csv", "ball_fault/18.6368.csv", "ball_fault/22.7328.csv", "ball_fault/26.624.csv"],
    "MaFaulDa Cage Fault": ["cage_fault/13.312.csv", "cage_fault/17.408.csv", "cage_fault/21.2992.csv", "cage_fault/25.6.csv"],
    "MaFaulDa Outer Race Fault": ["outer_race/15.5648.csv", "outer_race/20.6848.csv", "outer_race/26.624.csv", "outer_race/32.768.csv"]
}

def segment_signal(signal, segment_length):
    n_segments = len(signal) // segment_length
    return [signal[i*segment_length:(i+1)*segment_length] for i in range(n_segments)]

rows = []
for label, files in mafaulda_files.items():
    for rel_path in files:
        path = os.path.join("data", "mafaulda", rel_path)
        raw_df = pd.read_csv(path, header=None)
        signal = raw_df[2].values  # underhang radial column
        segments = segment_signal(signal, 8333)  # matched time-duration, per Phase 4 fix
        for seg in segments:
            feats = extract_features(seg, fs=50000)
            feats["label"] = label
            rows.append(feats)

mafaulda_df = pd.DataFrame(rows)
mafaulda_df["spectral_energy"] = np.log1p(mafaulda_df["spectral_energy"])

# IMPORTANT: use the SAME scaler fitted on CWRU healthy data -- this is the honest test:
# does MaFaulDa data, scaled by CWRU's own healthy statistics, look anomalous?
X_mafaulda = scaler.transform(mafaulda_df[feature_cols])
X_mafaulda_t = torch.tensor(X_mafaulda, dtype=torch.float32)
mafaulda_errors = reconstruction_errors(X_mafaulda_t)

mafaulda_df["reconstruction_error"] = mafaulda_errors
mafaulda_df["flagged_anomaly"] = mafaulda_errors > threshold

print("=== Cross-dataset anomaly detection: MaFaulDa faults through CWRU-trained autoencoder ===\n")
summary = mafaulda_df.groupby("label")["flagged_anomaly"].agg(["mean", "count"])
summary.columns = ["detection_rate", "n_segments"]
print(summary.to_string())

overall_rate = mafaulda_df["flagged_anomaly"].mean()
print(f"\nOverall MaFaulDa fault detection rate (never conceptually seen): {overall_rate:.4f}")