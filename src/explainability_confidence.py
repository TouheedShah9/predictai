import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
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

def get_prediction_with_confidence(clf, X_row_array):
    # Individual trees return numeric class-index encodings, not string labels --
    # decode each one back through clf.classes_ before comparing
    tree_predictions_encoded = np.array([tree.predict(X_row_array)[0] for tree in clf.estimators_])
    tree_predictions_decoded = clf.classes_[tree_predictions_encoded.astype(int)]

    final_pred = clf.predict(X_row_array)[0]
    agreement = np.mean(tree_predictions_decoded == final_pred)
    return final_pred, agreement

print("=== Sample predictions with confidence scores ===\n")
sample_indices = np.random.RandomState(42).choice(len(X_test), size=10, replace=False)
X_test_arr = X_test.values

for idx in sample_indices:
    row = X_test_arr[[idx]]
    true_label = y_test.iloc[idx]
    pred, confidence = get_prediction_with_confidence(clf, row)
    flag = "LOW CONFIDENCE - FLAGGED" if confidence < 0.8 else "OK"
    print(f"True: {true_label:<20} Predicted: {pred:<20} Confidence: {confidence:.2%}  [{flag}]")

all_confidences = []
for i in range(len(X_test_arr)):
    row = X_test_arr[[i]]
    _, conf = get_prediction_with_confidence(clf, row)
    all_confidences.append(conf)
all_confidences = np.array(all_confidences)

print(f"\n=== Confidence distribution across full test set ===")
print(f"Mean confidence: {all_confidences.mean():.2%}")
print(f"Segments flagged as low-confidence (<80%): {np.sum(all_confidences < 0.8)} / {len(all_confidences)}")

plt.figure(figsize=(8, 5))
plt.hist(all_confidences, bins=20, edgecolor='black')
plt.axvline(0.8, color='red', linestyle='--', label='Low-confidence threshold (80%)')
plt.xlabel("Prediction Confidence (tree agreement)")
plt.ylabel("Count")
plt.title("Classifier Confidence Distribution (Held-out Test Set)")
plt.legend()
plt.tight_layout()
plt.savefig("confidence_distribution.png", dpi=150)
print("Saved confidence_distribution.png")

print("\n=== Computing SHAP values ===")
explainer = shap.TreeExplainer(clf)
shap_values = explainer.shap_values(X_test)

shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig("shap_feature_importance.png", dpi=150)
print("Saved shap_feature_importance.png")