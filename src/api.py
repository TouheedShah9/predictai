import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import joblib
import shap
from fastapi import FastAPI
from pydantic import BaseModel, Field
from llm_copilot import generate_maintenance_report

app = FastAPI(title="PredictAI API", description="Bearing fault prediction, explanation, confidence, and anomaly detection")

feature_cols = ["rms", "kurtosis", "skewness", "crest_factor", "spectral_energy"]

# --- Load trained models ---
clf = joblib.load("models/classifier.joblib")
ae_scaler = joblib.load("models/ae_scaler.joblib")
ae_threshold = joblib.load("models/ae_threshold.joblib")

class Autoencoder(nn.Module):
    def __init__(self, input_dim=5, bottleneck_dim=2):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, 4), nn.ReLU(), nn.Linear(4, bottleneck_dim))
        self.decoder = nn.Sequential(nn.Linear(bottleneck_dim, 4), nn.ReLU(), nn.Linear(4, input_dim))
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z

ae_model = Autoencoder()
ae_model.load_state_dict(torch.load("models/autoencoder.pt"))
ae_model.eval()

explainer = shap.TreeExplainer(clf)


class FeatureInput(BaseModel):
    rms: float = Field(..., description="Root mean square of the vibration segment")
    kurtosis: float = Field(..., description="Kurtosis of the vibration segment")
    skewness: float = Field(..., description="Skewness of the vibration segment")
    crest_factor: float = Field(..., description="Crest factor (peak/RMS)")
    spectral_energy: float = Field(..., description="Total spectral energy (raw, not log-transformed)")


@app.get("/")
def root():
    return {"message": "PredictAI API is running. POST to /predict with feature values."}


@app.post("/predict")
def predict(input: FeatureInput):
    X = np.array([[input.rms, input.kurtosis, input.skewness, input.crest_factor, input.spectral_energy]])

    # --- Classification ---
    predicted_class = clf.predict(X)[0]

    # --- Confidence via tree agreement ---
    tree_preds_encoded = np.array([tree.predict(X)[0] for tree in clf.estimators_])
    tree_preds_decoded = clf.classes_[tree_preds_encoded.astype(int)]
    confidence = float(np.mean(tree_preds_decoded == predicted_class))
    low_confidence_flag = confidence < 0.8

    # --- SHAP explanation ---
    shap_values = explainer.shap_values(X)
    pred_class_idx = list(clf.classes_).index(predicted_class)
    if isinstance(shap_values, list):
        sample_shap = shap_values[pred_class_idx][0]
    else:
        sample_shap = shap_values[0, :, pred_class_idx]

    explanation = [
        {"feature": fname, "shap_value": float(sval), "direction": "toward" if sval > 0 else "away_from"}
        for fname, sval in zip(feature_cols, sample_shap)
    ]
    explanation.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

    # --- Anomaly detection via autoencoder ---
    X_ae_input = X.copy()
    X_ae_input[0, 4] = np.log1p(X_ae_input[0, 4])  # log-transform spectral_energy, matches training
    X_ae_scaled = ae_scaler.transform(X_ae_input)
    X_ae_t = torch.tensor(X_ae_scaled, dtype=torch.float32)

    with torch.no_grad():
        reconstructed, _ = ae_model(X_ae_t)
        reconstruction_error = float(torch.mean((reconstructed - X_ae_t) ** 2).item())
    is_anomaly = reconstruction_error > ae_threshold

    return {
        "prediction": predicted_class,
        "confidence": round(confidence, 4),
        "low_confidence_flag": low_confidence_flag,
        "explanation": explanation,
        "anomaly_detection": {
            "reconstruction_error": round(reconstruction_error, 4),
            "threshold": round(ae_threshold, 4),
            "is_anomaly": is_anomaly
        }
    }


@app.post("/predict_with_report")
def predict_with_report(input: FeatureInput):
    result = predict(input)
    report = generate_maintenance_report(result)
    result["maintenance_report"] = report
    return result