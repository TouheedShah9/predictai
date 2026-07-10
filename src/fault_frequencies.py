import numpy as np

# Bearing geometry for CWRU dataset drive-end bearing: SKF 6205-2RS JEM
n = 9           # number of rolling elements
d = 0.3126      # ball diameter (inches)
D = 1.537       # pitch diameter (inches)
theta = 0       # contact angle (radians), 0 for deep groove ball bearing

def fault_frequencies(rpm):
    """
    Given shaft RPM, returns BPFO, BPFI, BSF, FTF in Hz
    for the CWRU SKF 6205 drive-end bearing geometry.
    """
    fr = rpm / 60  # shaft rotation frequency in Hz

    bpfo = (n / 2) * fr * (1 - (d / D) * np.cos(theta))
    bpfi = (n / 2) * fr * (1 + (d / D) * np.cos(theta))
    bsf  = (D / (2 * d)) * fr * (1 - (d / D) ** 2 * np.cos(theta) ** 2)
    ftf  = (fr / 2) * (1 - (d / D) * np.cos(theta))

    return {"BPFO": bpfo, "BPFI": bpfi, "BSF": bsf, "FTF": ftf}


if __name__ == "__main__":
    # Actual RPMs observed across our 16 downloaded files (0-3 HP loads)
    rpms = [1796, 1797, 1772, 1750, 1748, 1730, 1725, 1721, 1722]
    rpms = sorted(set(rpms))

    print(f"{'RPM':>6} {'BPFO':>8} {'BPFI':>8} {'BSF':>8} {'FTF':>8}")
    for rpm in rpms:
        freqs = fault_frequencies(rpm)
        print(f"{rpm:>6} {freqs['BPFO']:>8.2f} {freqs['BPFI']:>8.2f} "
              f"{freqs['BSF']:>8.2f} {freqs['FTF']:>8.2f}")