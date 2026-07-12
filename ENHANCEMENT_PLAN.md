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

### At Phase 5 (Anomaly Detection) - IN PROGRESS
- [ ] Latent-space visualization: PCA or t-SNE projection of the
      autoencoder's compressed representation (deferred in favor of items
      below, which were judged higher-value)

### At Phase 7 (Backend API) / Phase A4 (LLM Copilot, pulled forward)
- [ ] Free local LLM maintenance report generator using a small open-source
      model (e.g. via Ollama, Phi-3-mini or Llama 3.2 1B) running on CPU --
      zero cost alternative to the paid Anthropic API path

### At Phase 8 (Frontend Dashboard)
- [ ] Simulated live-streaming feed: replay real CWRU segments as if
      arriving in real-time via WebSockets

## Additional "International-Level" Enhancements (added mid-Phase 5)

### At Phase 5 (Anomaly Detection) - IN PROGRESS, continue here next
- [ ] Per-feature reconstruction error breakdown (which feature drove an
      anomaly flag -- real explainability, foreshadows Phase 6)
- [ ] ROC/AUC curve (replace single arbitrary threshold with full,
      rigorous threshold-independent evaluation)
- [ ] Cross-dataset anomaly detection: feed MaFaulDa fault segments (never
      conceptually seen) through our CWRU-trained autoencoder -- true
      generalization test for unsupervised detection

### At Phase 3 (Classification) - revisit after Phase 5 items above
- [ ] Feature-importance audit (permutation importance): confirm the
      classifier actually relies on kurtosis/spectral energy, the features
      we independently physics-validated in Phase 2's envelope analysis
- [ ] Legacy rule-based baseline comparison: does our ML pipeline actually
      outperform a simple "kurtosis > threshold" rule a real plant might
      already use?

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