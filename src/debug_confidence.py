import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

feature_cols = ["rms", "kurtosis", "skewness", "crest_factor", "spectral_energy"]
df = pd.read_csv("data/segmented_features.csv")
train_df = df[df["load"].isin([0, 1, 2])]
test_df = df[df["load"] == 3]

X_train, y_train = train_df[feature_cols], train_df["label"]
X_test, y_test = test_df[feature_cols], test_df["label"]

clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)

X_test_arr = X_test.values
row = X_test_arr[[0]]

final_pred = clf.predict(row)[0]
print("Forest final prediction:", repr(final_pred), type(final_pred))

tree0_pred = clf.estimators_[0].predict(row)
print("Tree 0 prediction:", repr(tree0_pred[0]), type(tree0_pred[0]))

print("Are they equal?", final_pred == tree0_pred[0])

# Check a few more trees
for i in range(5):
    tp = clf.estimators_[i].predict(row)[0]
    print(f"Tree {i}: {repr(tp)}  equal to final? {tp == final_pred}")