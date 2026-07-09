# PredictAI — Industrial Predictive Maintenance & Prognostics Platform

## Overview
PredictAI is a system that classifies rotating-machinery faults from vibration
signals, detects anomalies it has never seen labeled examples of, explains its
own predictions, states its own confidence honestly, and produces a
natural-language maintenance recommendation.

## Status
🚧 In active development — Phase 0 (Foundations) complete.

## Project Structure
- data/        : raw and processed datasets (not committed to Git, see .gitignore)
- notebooks/   : exploratory analysis and Colab training notebooks
- src/         : reusable source code (signal processing, models, API)
- tests/       : automated tests (pytest)

## Datasets
See DATA_CITATIONS.md for dataset sources, access notes, and citations.

## Tech Stack
Python, NumPy, SciPy, pandas, scikit-learn, XGBoost, PyTorch, SHAP, FastAPI,
React, SQLite. Full details to be expanded as phases progress.

## License
TBD
