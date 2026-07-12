import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

feature_cols = ["rms", "kurtosis", "skewness", "crest_factor", "spectral_energy"]

df = pd.read_csv("data/segmented_features.csv")
df["spectral_energy"] = np.log1p(df["spectral_energy"])

train_healthy = df[(df["label"] == "Normal") & (df["load"].isin([0, 1, 2]))]
test_healthy = df[(df["label"] == "Normal") & (df["load"] == 3)]
test_faulty = df[df["label"] != "Normal"]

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

def get_errors_and_latents(X):
    with torch.no_grad():
        reconstructed, z = model(X)
        errors = torch.mean((reconstructed - X) ** 2, dim=1).numpy()
    return errors, z.numpy()

healthy_errors, healthy_z = get_errors_and_latents(X_test_healthy_t)
faulty_errors, faulty_z = get_errors_and_latents(X_test_faulty_t)

# --- ROC / AUC ---
y_true = np.concatenate([np.zeros(len(healthy_errors)), np.ones(len(faulty_errors))])  # 0=healthy, 1=faulty
y_scores = np.concatenate([healthy_errors, faulty_errors])

fpr, tpr, thresholds = roc_curve(y_true, y_scores)
roc_auc = auc(fpr, tpr)
print(f"AUC: {roc_auc:.4f}")

plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Autoencoder Anomaly Detection: ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig("autoencoder_roc_curve.png", dpi=150)
print("Saved autoencoder_roc_curve.png")

# --- Latent space visualization (bottleneck is already 2D, no PCA needed) ---
plt.figure(figsize=(8, 7))
plt.scatter(healthy_z[:, 0], healthy_z[:, 1], alpha=0.6, label="Healthy (held-out)", s=20)

test_faulty_labels = test_faulty["label"].values
for label in np.unique(test_faulty_labels):
    mask = test_faulty_labels == label
    plt.scatter(faulty_z[mask, 0], faulty_z[mask, 1], alpha=0.6, label=label, s=20)

plt.xlabel("Latent Dimension 1")
plt.ylabel("Latent Dimension 2")
plt.title("Autoencoder Latent Space: Healthy vs Fault Types")
plt.legend()
plt.tight_layout()
plt.savefig("autoencoder_latent_space.png", dpi=150)
print("Saved autoencoder_latent_space.png")
plt.show()