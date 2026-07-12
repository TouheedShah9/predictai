# Enhancement Plan - "International-Level" Additions

This file tracks agreed-upon enhancements beyond the base master plan, each
tied to a specific phase, added at zero cost. Claude must check this file
against current phase before marking any phase "done," and proactively
flag when we reach the phase where an item below should be implemented.

## Original commitments:

### At Phase 3 (Classification) - DONE
- [x] Failure-mode analysis: which specific samples get misclassified and
      why, tied back to physics (kurtosis/envelope findings from Phase 2)
- [x] Noise-robustness stress test: synthetic Gaussian noise injected into
      real signals, measured accuracy degradation honestly (found cliff-
      edge failure at SNR=-5dB, mitigated via noise-augmented training)
- [x] Feature-importance audit (permutation importance): DONE (Phase 6).
      Honest finding: model relies on RMS/spectral_energy (0.059, 0.020),
      NOT kurtosis (0.000) -- despite kurtosis being our most physics-
      validated feature. Documented in LIMITATIONS.md.
- [x] Legacy rule-based baseline comparison: DONE (Phase 6). Simple
      kurtosis rule = 75.5% accuracy vs full ML pipeline = 100% -- real
      +24.5pp value-add, documented in LIMITATIONS.md.

### At Phase 5 (Anomaly Detection) - DONE
- [x] Cross-dataset anomaly detection: fed MaFaulDa fault segments through
      CWRU-trained autoencoder -- 100% detection rate
- [x] ROC/AUC curve: AUC = 1.0000
- [x] Latent-space visualization: clean, non-overlapping clusters by fault
      type, learned with zero label supervision
- [ ] Per-feature reconstruction error breakdown: deferred in favor of
      cross-dataset test (judged higher value); not completed

### At Phase 6 (Explainability + Uncertainty) - DONE
- [x] Per-prediction SHAP explanation (master plan core requirement)
- [x] Ensemble-variance confidence scoring (bug found and fixed: individual
      tree predictions needed decoding through clf.classes_ before
      comparison -- initial run incorrectly showed 0% confidence for
      every prediction due to this bug)

### At Phase 7 (Backend API) / Phase A4 (LLM Copilot, pulled forward) - DONE (template path)
- [x] Attempted local LLM (Ollama + Phi-3-mini) for maintenance report
      generation. Download failed repeatedly due to unstable connection
      (TLS handshake timeouts, stalled transfers, restarted from 0% after
      partial progress). Per master plan rule 8, fell back to the
      template-based report generator instead -- zero cost, zero download
      risk, always available. Fallback tested and confirmed working,
      producing grounded, sensible reports from structured prediction
      output. Both paths (LLM + template fallback) are coded in
      src/llm_copilot.py; the LLM path can be revisited later if a more
      stable connection becomes available.

### At Phase 8 (Frontend Dashboard)
- [ ] Simulated live-streaming feed: replay real CWRU segments as if
      arriving in real-time via WebSockets

### At Phase 9 (Documentation) - can draft earlier once results exist
- [ ] Model Card (industry-standard responsible-AI documentation): reusing
      content already in LIMITATIONS.md, reformatted to standard Model
      Card format

## Deliberately deferred (lower priority given effort/value)
- Cost-sensitive threshold selection (needs invented cost assumptions)
- Time-to-detection simulation
- Bootstrap confidence intervals on small test sets
- Inference latency benchmark
- Sensor misalignment robustness test
- Multi-sensor (DE+FE) fusion

## Explicitly rejected / deferred (and why)
- Real hardware validation (ESP32, Phase A5): requires ~$5-10 budget,
  currently unavailable. Stays in Advanced tier as originally planned.
- Novel model architectures / research claims: this project's honest value
  is rigor and completeness on a known benchmark (CWRU), not novelty.

## Rule for Claude across future sessions
When resuming this project in any chat, read this file alongside the master
prompt. When we reach a phase listed above, proactively raise the relevant
item before declaring that phase done.