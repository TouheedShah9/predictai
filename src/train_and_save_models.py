import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os

feature_cols = ["rms", "kurtosis", "skewness", "crest_factor", "spectral_energy"]
os.makedirs("models", exist_ok=True)

df = pd.read_csv("data/segmented_features.csv")

# --- Train classifier (same as Phase 3) ---
train_df = df[df["load"].isin([0, 1, 2])]
X_train, y_train = train_df[feature_cols], train_df["label"]

clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)
joblib.dump(clf, "models/classifier.joblib")
print("Saved models/classifier.joblib")

# --- Train autoencoder (same as Phase 5) ---
df_ae = df.copy()
df_ae["spectral_energy"] = np.log1p(df_ae["spectral_energy"])
train_healthy = df_ae[(df_ae["label"] == "Normal") & (df_ae["load"].isin([0, 1, 2]))]

scaler = StandardScaler()
X_train_ae = scaler.fit_transform(train_healthy[feature_cols])
joblib.dump(scaler, "models/ae_scaler.joblib")
print("Saved models/ae_scaler.joblib")

X_train_ae_t = torch.tensor(X_train_ae, dtype=torch.float32)

class Autoencoder(nn.Module):
    def __init__(self, input_dim=5, bottleneck_dim=2):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, 4), nn.ReLU(), nn.Linear(4, bottleneck_dim))
        self.decoder = nn.Sequential(nn.Linear(bottleneck_dim, 4), nn.ReLU(), nn.Linear(4, input_dim))
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z

ae_model = Autoencoder()
optimizer = torch.optim.Adam(ae_model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()
for epoch in range(200):
    optimizer.zero_grad()
    reconstructed, _ = ae_model(X_train_ae_t)
    loss = loss_fn(reconstructed, X_train_ae_t)
    loss.backward()
    optimizer.step()

torch.save(ae_model.state_dict(), "models/autoencoder.pt")
print("Saved models/autoencoder.pt")

with torch.no_grad():
    reconstructed, _ = ae_model(X_train_ae_t)
    train_errors = torch.mean((reconstructed - X_train_ae_t) ** 2, dim=1).numpy()
threshold = float(np.percentile(train_errors, 95))
joblib.dump(threshold, "models/ae_threshold.joblib")
print(f"Saved models/ae_threshold.joblib (threshold={threshold:.4f})")

print("\nAll models trained and saved successfully.")