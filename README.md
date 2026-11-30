# Smart Campus Energy Prediction — NTU DATATHON 2026 (Top 10 Finalist)

[![NTU DATATHON 2026](https://img.shields.io/badge/NTU_DATATHON-2026-blue)]
[![Track 1](https://img.shields.io/badge/Track_1-Sustainability-green)]
[![Team](https://img.shields.io/badge/Team-ALT--F4-red)]
[![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange)](./track1_energy_solution.ipynb)
[![MIT License](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

**Team ALT-F4 | Track 1: Sustainability (Smart Campus Analytics)**  
**Datathon organized by Deep Learning Week (MLDA@EEE, Nanyang Technological University), 3–4 October 2026**  
**Top 10 Finalist — out of 140 teams / 450+ participants**

## Team

**Team ALT-F4**  
Robert Lim Zhi Hao:  
Robin Teoh Yan Quan:  
Ian Tan:  
Liu Tian Ren:   

## Executive Summary

This project predicts continuous `energy_usage` for 12 campus buildings across 8 building types. The supervised regression task uses 8,000 training rows and 3,000 test rows, with `hour`, `weekday`, `month`, `temperature`, `humidity`, `occupancy`, and `previous_usage` as inputs.

**Core discovery — regime shift:** Exploratory analysis showed that the test set operates under a substantially noisier regime than training data:

- Missing inputs increased from **6% to 18%**.
- Missingness is clustered across multiple columns.
- Input spread is **20–30% wider** in the test set.
- Schedule-based prediction error is **1.6–1.8× higher** in the test set.

The underlying energy signal is largely additive, so a regularized linear model avoids the overfitting seen with more flexible ensembles. Pairing a pooled Ridge model with regime-aware imputation produced the strongest and most robust validation result.

## Methodology

### Five-Stage Pipeline

**Stage 1 — Data Cleaning**  
Standardized invalid or impossible entries, including negative occupancy and invalid timestamps, as missing values while retaining valid extremes.

**Stage 2 — Regime Detection**  
Built schedule-based diagnostic models to score incoming data noise as approximately **1.0 train-like** or **1.65 test-like**. Misclassification reached **0% at 1,000 rows** and was **≤1.2% at 100+ rows**. This score defines the mixing weight `f`.

**Stage 3 — Adaptive Gap Imputation**  
Blended train-only and test-adapted imputers using mixing weight `f`. Test-adapted imputers learn from test feature distributions only and never use target labels.

- 2 LightGBM imputers
- 1 small neural network

The blended imputers estimate missing inputs before the energy regression stage.

**Stage 4 — Pooled Ridge Regression**  
Replaced 43 sparse time dummy variables with 7 smooth harmonic sine/cosine features plus weekend indicators. Buildings are pooled by type and assigned building-specific intercepts.

**Stage 5 — Calibration**  
Applied a **1.15× correction scaling** to gap rows under test-like regimes to counteract imputer over-smoothing.

## Results & Evaluation

![Figure 1: Regime Shift, Model Comparison, and Missing-Value Cost](assets/Analysis%20Figure.png)

*Figure 1. Three-panel summary: (a) test-versus-train regime shift diagnostics, (b) 5-fold CV RMSE comparison on complete rows, and (c) extra squared error from missing inputs under test-like versus train-like regimes.*

### Complete-Row 5-Fold Cross-Validation

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Global Mean | 18.48 | — | — |
| Building Mean | 13.21 | — | — |
| Copy Previous Usage | 6.41 | — | — |
| Random Forest | 3.82 | — | — |
| Linear Regression | 3.64 | — | — |
| LightGBM | 3.29 | — | — |
| Ridge (Dummy Time) | 3.10 | — | — |
| **Final Pooled Ridge (Harmonic Time)** | **3.01** | **2.38** | **0.974** |

### Missing-Value Robustness

Adaptive gap handling reduced extra squared error from missing inputs:

- **Test-like data:** 4.27 → **2.00**
- **Train-like data:** 1.55 → **1.14**

### Public Leaderboard

- **Public leaderboard RMSE:** **3.21**
- Improvement from **3.39** baseline RMSE
- **100% deterministic reproduction** across all 3,000 test predictions

### Stress Tests & Limitations

- **Unseen inputs and extremes:** Ridge extrapolates better to unseen extreme inputs (**~3.4 RMSE**) than tree models (**~5.8 RMSE**). For unseen buildings, the model falls back to building-type parameters (**~4.7 RMSE**) versus **~2.9 RMSE** for seen buildings.
- **High missingness:** Stress tests at **15% and 30% missingness per column** showed error increasing gracefully as missingness rose.
- **Limitations:** Residual variance grows moderately with higher energy usage (**~2.4 to ~3.6**). Test-adapted imputation relies on availability of unlabeled test features and cannot guarantee performance under unseen extreme noise regimes.

## Repository Structure

| File | Description |
|---|---|
| `track1_energy_solution.ipynb` | End-to-end EDA, cleaning, feature engineering, imputation, validation, and prediction notebook |
| `docs/Alt F4 Technical Report (Smart Campus Energy Prediction).pdf` | Technical proposal and evaluation report |
| `docs/Alt F4 Finals Deck Smart Campus Energy Prediction.pdf` | Final-round pitch and presentation deck |
| `requirements.txt` | Python dependencies for reproducing the notebook |
| `assets/Analysis Figure.png` | 3-panel summary chart: regime shift diagnostics, 5-fold CV model comparison, and missing-value error simulation |
| `.gitignore` | Ignored build artifacts, checkpoints, and local/raw data files |
| `LICENSE` | MIT License |
| `README.md` | Project overview, methodology, results, and reproducibility guide |

## Installation

```bash
pip install -r requirements.txt
```

## Reproduction

```bash
jupyter notebook track1_energy_solution.ipynb
```

Raw competition training/test datasets are not included in this repository. Place them in the expected paths/folder referenced in `track1_energy_solution.ipynb` before running the notebook.

Run the notebook from the beginning. It loads the supplied training and test data, executes the five-stage pipeline, trains the final pooled Ridge model, and generates 3,000 deterministic test predictions. The saved artifacts are `model.pkl` (~25.8 MB) and `predictions.csv` (3,000 predictions). Reloading `model.pkl` in a fresh process reproduces all **3,000/3,000 predictions identically**.

## Real-World Campus Sustainability Impact

- **Peak-demand scheduling:** Forecasts can shift heating, cooling, and flexible operations away from expected high-demand periods.
- **Sensor-outage resilience:** Regime detection and adaptive imputation preserve useful forecasts when environmental or occupancy sensors provide incomplete readings.
- **Anomaly detection:** Persistent deviations between predicted and actual consumption can flag equipment faults, control issues, or abnormal occupancy patterns.

## License

Released under the [MIT License](./LICENSE).
