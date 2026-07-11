# Documented Limitations

## Classifier Performance (Phase 3)
- Leakage-aware accuracy (train on 0/1/2 HP, test on entirely held-out 3 HP
  load): 100%. This reflects genuine class separability at this fault
  severity (0.007"), not a leaked or inflated result - confirmed by an
  independent noise-robustness test (below) showing consistent behavior.
- Note: 100% accuracy at a single fault severity is a known characteristic
  of the CWRU dataset at 0.007" defect size, widely reported in published
  literature, and considered by some researchers a limitation of the
  dataset's difficulty rather than a sign of an unusually strong model.

## Noise Robustness (Phase 3, real stress test, not assumed)
- Model holds 100% accuracy from clean signal down to SNR=5dB.
- Graceful degradation begins at SNR=0dB (91% accuracy).
- CATASTROPHIC, non-gradual failure occurs at SNR=-5dB and beyond, where
  accuracy drops to 14.4% -- below the 25% random-guess baseline for 4
  balanced classes. This indicates the model becomes confidently WRONG
  under extreme noise, not just uncertain.
- Practical implication: this system requires a minimum sensor signal
  quality (~SNR > 0dB) to be trusted. Below that, predictions should not
  be relied upon without a confidence/uncertainty safeguard (see Phase 6).
- This finding is the direct motivation for why uncertainty estimation
  (Phase 6) is treated as core, not optional, in this project.

## Generalization Scope (Phase 3)
- Held-out load (3 HP) differs from training loads by only ~4% RPM change
  (1721-1797 RPM range). This is a legitimate leakage-aware test, but not
  a dramatic domain shift. Cross-dataset generalization (Phase 4, MaFaulDa)
  is a stronger test of true generalization.

## Phase 4 - Cross-Dataset Generalization (MaFaulDa)
- CWRU held-out accuracy: 100% (interpolation test, ~4% RPM range variation)
- MaFaulDa held-out accuracy (highest-RPM file, extrapolation): 49.2%
- MaFaulDa held-out accuracy (middle-RPM file, interpolation): 93.3%

Root cause identified through controlled experiment: the large accuracy drop
was NOT due to sampling-rate differences (confirmed by testing segment length
scaled to match time-duration -- no meaningful change), NOR fundamentally
different fault physics between datasets. It was specifically an
EXTRAPOLATION problem: Random Forest classifiers predict poorly outside the
range of values they were trained on. Testing on a held-out file within the
training RPM range (interpolation) recovered strong performance (93.3%),
nearly matching CWRU's result on a completely different physical rig.

Practical implication: this system is reliable for interpolation (predicting
within a previously-observed operating range) but should not be trusted to
extrapolate confidently to operating speeds outside its training data without
retraining or explicit uncertainty flagging (see Phase 6).
## Mechanism Behind Catastrophic Noise Failure (Phase 3, investigated)
Root cause identified via feature-level comparison (clean vs SNR=-5dB):
- Kurtosis (our primary fault-discriminating feature) collapses toward zero
  for all classes under heavy noise: Inner Race 2.27->0.15 (-93.5%), Outer
  Race 4.96->0.29 (-94.1%). This occurs because Gaussian noise itself has
  kurtosis ~0; once noise power dominates signal power, measured kurtosis
  is pulled toward the noise's own statistical signature, erasing the fault
  fingerprint regardless of true condition.
- RMS and spectral energy inflate ~104%/~317% UNIFORMLY across all classes
  (same injected noise power), so they stop being discriminative even
  though they still appear "informative" in isolation.
- The classifier's decision boundaries, learned on clean well-separated
  data, get applied to noise-collapsed features that no longer resemble
  their training distribution -- producing confident misclassification
  rather than uncertainty. The model never once predicts "Normal" under
  -5dB noise, and 50% of predictions collapse to "Ball Fault" alone.

MITIGATION TESTED: noise-augmented training (training on a mix of clean +
noisy examples at SNR levels 20/10/5/0/-5dB) substantially improved
robustness:
  SNR=0dB:  88.4% -> 100%
  SNR=-5dB: 14.4% -> 70.5%
  SNR=-10dB and below: no improvement (14.4% for both) -- a genuine physical
  floor where the fault signature is destroyed beyond recovery, not a
  training limitation.

## Segment Length Sensitivity (Phase 3, tested)
Tested segment lengths from 500 to 8000 samples (42ms to 667ms). Result:
100% accuracy at every length tested. Conclusion: our original choice of
2000 samples was not arbitrary luck -- this task is simply not sensitive to
segment length within this range, because class separability is large.

## Class Balancing Method (Phase 3, tested)
Compared downsampling (discarding majority-class data) vs class-weighting
(keeping all data, penalizing majority class in the loss). Result: both
methods achieved identical 100% accuracy and identical per-class metrics.
Conclusion: for this dataset, the balancing method was never a consequential
choice -- confirmed empirically rather than assumed.

## Fault Severity Generalization (Phase 3/4, tested -- SERIOUS UNRESOLVED LIMITATION)
Model trained exclusively on 0.007" defect severity was tested on
completely unseen 0.014" and 0.021" defect severities:
  - 0.014" (unseen): 21.1% accuracy. CRITICALLY, the model predicted
    "Normal" for real faulty segments it had never seen at this severity --
    the most dangerous possible failure mode for a maintenance system
    (a missed fault, not a false alarm).
  - 0.021" (unseen): 64.8% accuracy. Inner Race Fault got 0% recall,
    completely absorbed into Outer Race predictions.
  - Notably, the LARGER defect (0.021") was classified better than the
    MEDIUM defect (0.014") -- counter to naive intuition that bigger
    damage should be easier to detect. This may reflect non-monotonic
    structural resonance behavior as damage grows, but we do not have
    enough evidence to confirm this explanation with confidence.

MITIGATION ATTEMPTED: combined 0.007" + 0.014" data in training, tested on
still-unseen 0.021". Result: 65.4% (vs 64.8% baseline) -- NO MEANINGFUL
IMPROVEMENT. Inner Race Fault still failed at 0% recall.

HONEST CONCLUSION: This model does NOT reliably generalize across fault
severities. It effectively learned the specific 0.007" damage signature
rather than a severity-invariant fault signature. This is a genuine,
unresolved limitation of the current MVP. A production system would need
either (a) training data spanning many severities per fault type (we only
had 1 file per class at 0.014" and 0.021", vs 4 files/class at 0.007", which
may be insufficient for the model to learn severity-invariant patterns), or
(b) a fundamentally different feature set / model architecture designed for
severity invariance. This is flagged as a priority item for anyone
extending this project, not a solved problem.