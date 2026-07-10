from scipy.io import loadmat
import os

def load_de_signal(filepath):
    """
    Loads the Drive End (DE) vibration signal from a CWRU .mat file,
    regardless of the file's internal ID number prefix.
    Returns a 1D numpy array and the RPM value.
    """
    data = loadmat(filepath)
    
    de_key = None
    rpm_key = None
    for key in data.keys():
        if key.endswith("_DE_time"):
            de_key = key
        if key.endswith("RPM"):
            rpm_key = key
    
    if de_key is None:
        raise ValueError(f"No DE_time signal found in {filepath}")
    
    signal = data[de_key].flatten()
    rpm = data[rpm_key].flatten()[0] if rpm_key else None
    
    return signal, rpm


if __name__ == "__main__":
    files = ["Normal_0.mat", "IR007_0.mat", "B007_0.mat", "OR007_6_0.mat"]
    for f in files:
        path = os.path.join("data", f)
        signal, rpm = load_de_signal(path)
        print(f"{f}: {len(signal)} samples, RPM={rpm}")