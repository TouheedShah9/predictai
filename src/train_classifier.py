import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt

df = pd.read_csv("data/segmented_features.csv")

feature_cols = ["rms", "kurtosis", "skewness", "crest_factor", "spectral_energy"]

# Leakage-aware split: train on loads 0-2, test ONLY on load 3 (never seen in training)
train_df = df[df["load"].isin([0, 1, 2])]
test_df = df[df["load"] == 3]

X_train, y_train = train_df[feature_cols], train_df["label"]
X_test, y_test = test_df[feature_cols], test_df["label"]

print(f"Train set: {len(X_train)} segments (loads 0,1,2)")
print(f"Test set:  {len(X_test)} segments (load 3, held out entirely)")

clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"\nLeakage-aware accuracy on held-out load (3 HP): {acc:.4f}")

print("\nClassification report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
labels = sorted(y_test.unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(labels)))
ax.set_yticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=45, ha="right")
ax.set_yticklabels(labels)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title(f"Confusion Matrix (Held-out Load 3 HP)\nAccuracy: {acc:.2%}")

for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max()/2 else "black")

plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("\nSaved confusion_matrix.png")
plt.show()