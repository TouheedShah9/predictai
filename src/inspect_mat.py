from scipy.io import loadmat
import os

files = ["Normal_0.mat", "IR007_0.mat", "B007_0.mat", "OR007_6_0.mat"]

for f in files:
    path = os.path.join("data", f)
    data = loadmat(path)
    keys = [k for k in data.keys() if not k.startswith("__")]
    print(f"{f}: {keys}")