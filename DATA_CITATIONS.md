# Dataset Citations

## CWRU Bearing Dataset
Source: Case Western Reserve University Bearing Data Center
URL: https://engineering.case.edu/bearingdatacenter
Access: Free, direct download, no registration required.
Used for: MVP fault classification (Phase 1-3).

## MaFaulDa (Machinery Fault Database)
Source: Signals, Multimedia, and Telecommunications Lab, UFRJ
Access: Free, direct download, no registration required.
Used for: Second-dataset generalization check (Phase 4).

## IMS Bearing Dataset
Source: NASA Prognostics Data Repository / Center for Intelligent Maintenance Systems
Access: Free, but large multi-file format requiring preprocessing.
Used for: Advanced tier - Remaining Useful Life prediction (Phase A1).
## Known Data Quirks (documented honestly, not hidden)
- Normal_1.mat contains no RPM variable (only DE/FE time signals). This does
  not affect feature extraction, which does not depend on RPM.
- Normal_2.mat contains variables from two file IDs (X098 and X099) plus a
  stray 'ans' variable, likely an artifact of how CWRU originally saved this
  file. Our loader correctly extracts the intended DE signal regardless.
- RPM is treated as supplementary metadata only; all reported features (RMS,
  kurtosis, skewness, crest factor, spectral energy) are computed directly
  from the signal and are unaffected by missing RPM values.
  ## Fault Frequency Validation Findings
- Raw FFT directly validated BPFI (inner race) but did not clearly reveal
  BPFO (outer race) or BSF (ball) — all three fault types showed dominant
  shared peaks in the ~150-220Hz range, consistent with structural/housing
  resonance excited by any impact, masking the fault-specific frequency.
- Applying envelope analysis (high-pass filter + Hilbert transform envelope +
  FFT of the envelope) successfully revealed all three fault frequencies:
    - BPFI: predicted 162.19 Hz, measured 161.70 Hz (error 0.49 Hz)
    - BPFO: predicted 107.30 Hz, measured 107.61 Hz (error 0.31 Hz)
    - BSF:  predicted 70.54 Hz, measured 71.86 Hz (error 1.32 Hz)
- Small residual errors are consistent with known real-world bearing slip
  (the theoretical formulas assume pure rolling with no slip).
- This confirms the physics-based fault-frequency formulas correctly predict
  real sensor behavior once the appropriate signal-processing technique
  (envelope analysis) is applied.