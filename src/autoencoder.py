import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

feature_cols = ["rms", "kurtosis", "skewness", "crest_factor", "spectral_energy"]

df = pd.read_csv("data/segmented_features.csv")

# Log-transform spectral_energy: it spans orders of magnitude (millions to
# billions), which would otherwise dominate the autoencoder's loss and
# distort reconstruction-error comparisons across features.
df["spectral_energy"] = np.log1p(df["spectral_energy"])

# Leakage-aware split: train ONLY on Normal, loads 0/1/2 -- autoencoder never sees ANY fault
train_healthy = df[(df["label"] == "Normal") & (df["load"].isin([0, 1, 2]))]
test_healthy = df[(df["label"] == "Normal") & (df["load"] == 3)]
test_faulty = df[df["label"] != "Normal"]

print(f"Train (healthy only, loads 0-2): {len(train_healthy)}")
print(f"Test healthy (held-out load 3):  {len(test_healthy)}")
print(f"Test faulty (all fault classes, never seen): {len(test_faulty)}")

scaler = StandardScaler()
X_train = scaler.fit_transform(train_healthy[feature_cols])
X_test_healthy = scaler.transform(test_healthy[feature_cols])
X_test_faulty = scaler.transform(test_faulty[feature_cols])

X_train_t = torch.tensor(X_train, dtype=torch.float32)
X_test_healthy_t = torch.tensor(X_test_healthy, dtype=torch.float32)
X_test_faulty_t = torch.tensor(X_test_faulty, dtype=torch.float32)

class Autoencoder(nn.Module):
    def __init__(self, input_dim=5, bottleneck_dim=2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 4),
            nn.ReLU(),
            nn.Linear(4, bottleneck_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, 4),
            nn.ReLU(),
            nn.Linear(4, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out, z

model = Autoencoder()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

epochs = 200
for epoch in range(epochs):
    optimizer.zero_grad()
    reconstructed, _ = model(X_train_t)
    loss = loss_fn(reconstructed, X_train_t)
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 50 == 0:
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.6f}")

def reconstruction_errors(model, X):
    with torch.no_grad():
        reconstructed, _ = model(X)
        errors = torch.mean((reconstructed - X) ** 2, dim=1)
    return errors.numpy()

train_errors = reconstruction_errors(model, X_train_t)
healthy_errors = reconstruction_errors(model, X_test_healthy_t)
faulty_errors = reconstruction_errors(model, X_test_faulty_t)

threshold = np.percentile(train_errors, 95)
print(f"\nAnomaly threshold (95th percentile of training reconstruction error): {threshold:.4f}")

false_positive_rate = np.mean(healthy_errors > threshold)
true_positive_rate = np.mean(faulty_errors > threshold)

print(f"\nFalse positive rate (held-out HEALTHY flagged as anomaly): {false_positive_rate:.4f}")
print(f"True positive rate (FAULTY correctly flagged as anomaly):   {true_positive_rate:.4f}")

plt.figure(figsize=(10, 6))
plt.hist(train_errors, bins=30, alpha=0.5, label="Train (healthy)", density=True)
plt.hist(healthy_errors, bins=30, alpha=0.5, label="Test healthy (held-out)", density=True)
plt.hist(faulty_errors, bins=30, alpha=0.5, label="Faulty (all classes, unseen)", density=True)
plt.axvline(threshold, color='red', linestyle='--', label=f"Threshold ({threshold:.3f})")
plt.xlabel("Reconstruction Error (log scale)")
plt.ylabel("Density")
plt.title("Autoencoder Reconstruction Error: Healthy vs Faulty")
plt.legend()
plt.xscale("log")
plt.tight_layout()
plt.savefig("autoencoder_reconstruction_error.png", dpi=150)
print("\nSaved autoencoder_reconstruction_error.png")
plt.show()