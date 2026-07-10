import matplotlib.pyplot as plt
from data_loader import load_de_signal
import os

file_map = {
    "Normal": ["Normal_0.mat", "Normal_1.mat", "Normal_3.mat"],
    "Inner Race Fault": ["IR007_0.mat", "IR007_1.mat", "IR007_2.mat"],
    "Ball Fault": ["B007_0.mat", "B007_1.mat", "B007_2.mat"],
    "Outer Race Fault": ["OR007_6_0.mat", "OR007_6_1.mat", "OR007_6_2.mat"]
}

n_samples = 2000
fig, axes = plt.subplots(4, 3, figsize=(15, 10), sharex=True)

for row, (label, filenames) in enumerate(file_map.items()):
    for col, filename in enumerate(filenames):
        path = os.path.join("data", filename)
        signal, rpm = load_de_signal(path)
        axes[row][col].plot(signal[:n_samples])
        axes[row][col].set_title(f"{label}\n{filename} (RPM={rpm})", fontsize=9)
        if col == 0:
            axes[row][col].set_ylabel("Accel (g)")

plt.tight_layout()
plt.savefig("multi_file_comparison.png", dpi=150)
print("Saved multi_file_comparison.png")
plt.show()