import matplotlib.pyplot as plt
from data_loader import load_de_signal
import os

files = {
    "Normal": "Normal_0.mat",
    "Inner Race Fault": "IR007_0.mat",
    "Ball Fault": "B007_0.mat",
    "Outer Race Fault": "OR007_6_0.mat"
}

n_samples = 2000

fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)

for ax, (label, filename) in zip(axes, files.items()):
    path = os.path.join("data", filename)
    signal, rpm = load_de_signal(path)
    ax.plot(signal[:n_samples])
    ax.set_title(f"{label} (RPM={rpm})")
    ax.set_ylabel("Acceleration (g)")

axes[-1].set_xlabel("Sample index")
plt.tight_layout()
plt.savefig("healthy_vs_faulty.png", dpi=150)
print("Plot saved as healthy_vs_faulty.png")
plt.show()