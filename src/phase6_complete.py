import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score
import shap
import matplotlib.pyplot as plt

feature_cols = ["rms", "kurtosis", "skewness", "crest_factor", "spectral_energy"]

df = pd.read_csv("data/segmented_features.csv")
train_df = df[df["load"].isin([0, 1, 2])]
test_df = df[df["load"] == 3]

X_train, y_train = train_df[feature_cols], train_df["label"]
X_test, y_test = test_df[feature_cols], test_df["label"]

clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)

# =========================================================
# PART 1: Per-prediction SHAP explanation (master plan requirement)
# =========================================================
print("=" * 60)
print("PART 1: Per-Prediction SHAP Explanation")
print("=" * 60)

explainer = shap.TreeExplainer(clf)
shap_values = explainer.shap_values(X_test)

sample_idx = 0
sample_row = X_test.iloc[sample_idx]
true_label = y_test.iloc[sample_idx]
pred_label = clf.predict(X_test.iloc[[sample_idx]])[0]
pred_class_idx = list(clf.classes_).index(pred_label)

print(f"\nExplaining prediction for test sample #{sample_idx}")
print(f"True label: {true_label} | Predicted: {pred_label}")
print(f"\nFeature values: {sample_row.to_dict()}")
print(f"\nSHAP contribution of each feature toward predicted class '{pred_label}':")

if isinstance(shap_values, list):
    sample_shap = shap_values[pred_class_idx][sample_idx]
else:
    sample_shap = shap_values[sample_idx, :, pred_class_idx]

for fname, sval in zip(feature_cols, sample_shap):
    direction = "pushed TOWARD" if sval > 0 else "pushed AWAY FROM"
    print(f"  {fname:<18}: SHAP={sval:+.4f}  ({direction} '{pred_label}')")

# =========================================================
# PART 2: Feature-importance audit -- permutation importance
# as an INDEPENDENT cross-check against SHAP's ranking
# =========================================================
print("\n" + "=" * 60)
print("PART 2: Feature-Importance Physics Audit")
print("=" * 60)

perm_result = permutation_importance(clf, X_test, y_test, n_repeats=30, random_state=42)
perm_importance = pd.Series(perm_result.importances_mean, index=feature_cols).sort_values(ascending=False)

print("\nPermutation importance (independent method, cross-checking SHAP):")
print(perm_importance.to_string())

print("\nRecall Phase 2 physics validation: kurtosis was the feature we")
print("independently proved matches real BPFO/BPFI/BSF fault frequencies")
print("via envelope analysis (error 0.31-1.32 Hz). Checking if the model")
print("actually leans on physically-validated features...")

top_feature = perm_importance.index[0]
print(f"\nTop feature by permutation importance: {top_feature}")
if top_feature == "kurtosis":
    print("-> CONFIRMED: model relies most on our physics-validated feature.")
else:
    print(f"-> NOTE: model relies most on '{top_feature}', not kurtosis specifically.")
    print("   RMS/spectral_energy are still physically meaningful (more damage")
    print("   = more vibration energy), but were not individually validated")
    print("   against fault-frequency physics the way kurtosis was in Phase 2.")

# =========================================================
# PART 3: Legacy rule-based baseline comparison
# =========================================================
print("\n" + "=" * 60)
print("PART 3: Legacy Rule-Based Baseline Comparison")
print("=" * 60)

def simple_kurtosis_rule(kurtosis_val):
    """A simple rule a real plant might already use, no ML at all."""
    if kurtosis_val < 0.5:
        return "Normal"
    elif kurtosis_val < 2.0:
        return "Ball Fault"
    elif kurtosis_val < 3.5:
        return "Inner Race Fault"
    else:
        return "Outer Race Fault"

y_pred_rule = test_df["kurtosis"].apply(simple_kurtosis_rule)
acc_rule = accuracy_score(y_test, y_pred_rule)

y_pred_ml = clf.predict(X_test)
acc_ml = accuracy_score(y_test, y_pred_ml)

print(f"\nSimple kurtosis-threshold rule accuracy: {acc_rule:.4f}")
print(f"Full ML pipeline (Random Forest) accuracy:  {acc_ml:.4f}")
print(f"\nDoes the ML pipeline add real value over a simple rule? "
      f"{'YES' if acc_ml > acc_rule else 'NO -- rule performs comparably or better'}")