import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import hilbert, butter, filtfilt, find_peaks
from scipy.fft import rfft, rfftfreq
from data_loader import load_de_signal
from fault_frequencies import fault_frequencies
import os

fs = 12000  # sampling rate, Hz


def envelope_spectrum(signal, fs, low_cutoff=1000):
    """
    Computes the envelope spectrum of a signal:
    1. High-pass filter to isolate resonance-band impacts
    2. Hilbert transform to extract envelope (amplitude modulation)
    3. FFT of the envelope to reveal the impact repetition rate
    """
    b, a = butter(4, low_cutoff / (fs / 2), btype='high')
    filtered = filtfilt(b, a, signal)

    envelope = np.abs(hilbert(filtered))
    envelope = envelope - np.mean(envelope)

    fft_vals = np.abs(rfft(envelope))
    freqs = rfftfreq(len(envelope), d=1/fs)

    return freqs, fft_vals


def closest_peak(freqs, fft_vals, target_freq, search_window=15):
    """Finds the tallest real peak within +/- search_window Hz of target_freq."""
    mask = (freqs >= target_freq - search_window) & (freqs <= target_freq + search_window)
    sub_freqs = freqs[mask]
    sub_vals = fft_vals[mask]

    peaks, _ = find_peaks(sub_vals)
    if len(peaks) == 0:
        return None, None

    tallest = peaks[np.argmax(sub_vals[peaks])]
    return sub_freqs[tallest], sub_vals[tallest]


files_to_check = {
    "Inner Race Fault": ("IR007_0.mat", "BPFI"),
    "Outer Race Fault": ("OR007_6_0.mat", "BPFO"),
    "Ball Fault": ("B007_0.mat", "BSF")
}

# --- Numeric validation table ---
print(f"{'Class':<20} {'Predicted(Hz)':>14} {'Closest Peak(Hz)':>18} {'Error(Hz)':>10} {'Peak Height':>12}")
for label, (filename, freq_name) in files_to_check.items():
    path = os.path.join("data", filename)
    signal, rpm = load_de_signal(path)
    freqs, fft_vals = envelope_spectrum(signal, fs)
    expected = fault_frequencies(rpm)[freq_name]

    peak_freq, peak_height = closest_peak(freqs, fft_vals, expected)
    if peak_freq is None:
        print(f"{label:<20} {expected:>14.2f} {'NO PEAK FOUND':>18}")
    else:
        error = abs(peak_freq - expected)
        print(f"{label:<20} {expected:>14.2f} {peak_freq:>18.2f} {error:>10.2f} {peak_height:>12.1f}")

# --- Plot for visual reference ---
fig, axes = plt.subplots(len(files_to_check), 1, figsize=(10, 8))

for ax, (label, (filename, freq_name)) in zip(axes, files_to_check.items()):
    path = os.path.join("data", filename)
    signal, rpm = load_de_signal(path)
    freqs, fft_vals = envelope_spectrum(signal, fs)
    expected = fault_frequencies(rpm)[freq_name]

    mask = freqs <= 300
    ax.plot(freqs[mask], fft_vals[mask])
    ax.axvline(expected, color='red', linestyle='--', label=f"Predicted {freq_name}={expected:.1f}Hz")
    ax.set_title(f"{label} — Envelope Spectrum: {filename} (RPM={rpm})")
    ax.set_xlabel("Frequency (Hz)")
    ax.legend()

plt.tight_layout()
plt.savefig("envelope_validation.png", dpi=150)
print("\nSaved envelope_validation.png")
plt.show()