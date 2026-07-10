import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import rfft, rfftfreq
from data_loader import load_de_signal
from fault_frequencies import fault_frequencies
import os

fs = 12000  # sampling rate, Hz

files_to_check = {
    "Inner Race Fault": ("IR007_0.mat", "BPFI"),
    "Outer Race Fault": ("OR007_6_0.mat", "BPFO"),
    "Ball Fault": ("B007_0.mat", "BSF")
}

fig, axes = plt.subplots(len(files_to_check), 1, figsize=(10, 8))

for ax, (label, (filename, freq_name)) in zip(axes, files_to_check.items()):
    path = os.path.join("data", filename)
    signal, rpm = load_de_signal(path)

    fft_vals = np.abs(rfft(signal))
    freqs = rfftfreq(len(signal), d=1/fs)

    expected = fault_frequencies(rpm)[freq_name]

    # only plot up to 300Hz for clarity
    mask = freqs <= 300
    ax.plot(freqs[mask], fft_vals[mask])
    ax.axvline(expected, color='red', linestyle='--', label=f"Predicted {freq_name}={expected:.1f}Hz")
    ax.set_title(f"{label}: {filename} (RPM={rpm})")
    ax.set_xlabel("Frequency (Hz)")
    ax.legend()

plt.tight_layout()
plt.savefig("fault_frequency_validation.png", dpi=150)
print("Saved fault_frequency_validation.png")
plt.show()