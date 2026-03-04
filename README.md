# March Machine Learning Mania 2026 — NCAA Tournament Predictor

> **An end-to-end machine learning pipeline for predicting every possible matchup
> in the 2026 NCAA Men's and Women's Basketball Tournaments.**

[![Competition](https://img.shields.io/badge/Kaggle-March%20Mania%202026-blue)](https://www.kaggle.com/competitions/march-machine-learning-mania-2026)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## Table of Contents

1. [Overview](#overview)
2. [Competition Context](#competition-context)
3. [Methodology](#methodology)
4. [Project Structure](#project-structure)
5. [Installation](#installation)
6. [Usage](#usage)
7. [Feature Engineering](#feature-engineering)
8. [Model Architecture](#model-architecture)
9. [Validation Strategy](#validation-strategy)
10. [Results](#results)
11. [License](#license)

---

## Overview

This project builds a **novel ensemble prediction engine** for Kaggle's *March
Machine Learning Mania 2026* competition ($50,000 prize pool). The pipeline
predicts the probability that the lower-seeded team wins for **every possible
matchup** in both the Men's and Women's NCAA Division I Basketball Tournaments.

**Key Differentiators:**

- **Dean Oliver's Four Factors** of basketball as core features (eFG%, Turnover%,
  Offensive Rebound%, Free-Throw Rate)
- **Temporal cross-validation** to prevent data leakage across seasons
- **Isotonic calibration** to ensure well-calibrated prediction probabilities
- **Three-model ensemble** (XGBoost + LightGBM + Logistic Regression) with
  weighted averaging
- **Separate gender-specific models** to account for data availability differences
  between men's and women's tournaments

---

## Competition Context

| Detail | Value |
|---|---|
| **Competition** | March Machine Learning Mania 2026 |
| **Sponsor** | Google LLC |
| **Metric** | Brier Score (Mean Squared Error for probabilities) |
| **Prize Pool** | $50,000 (1st: $10K … 8th: $5K) |
| **Deadline** | March 19, 2026 4:00 PM UTC |
| **Data** | 35 CSV files, 178 MB, 1985–2026 (Men) / 1998–2026 (Women) |

**Submission Format:** CSV with columns `ID` (`SSSS_XXXX_YYYY`) and `Pred`
(probability the lower-ID team wins).

---

## Methodology

```
┌─────────────┐    ┌──────────────────┐    ┌────────────────┐
│ Raw Data     │───▶│ Feature Engine    │───▶│ Model Engine   │
│ (35 CSVs)    │    │ (Four Factors,   │    │ (XGBoost,      │
│              │    │  Rankings, Seeds, │    │  LightGBM,     │
│              │    │  SOS, Momentum)  │    │  LogReg)       │
└─────────────┘    └──────────────────┘    └───────┬────────┘
                                                     │
                                            ┌────────▼────────┐
                                            │ Ensemble +       │
                                            │ Isotonic         │
                                            │ Calibration      │
                                            └────────┬────────┘
                                                     │
                    ┌──────────────────┐    ┌────────▼────────┐
                    │ Validation       │◀───│ Evaluator        │
                    │ Reports          │    │ (Brier, CV,      │
                    │                  │    │  Calibration)    │
                    └──────────────────┘    └────────┬────────┘
                                                     │
                                            ┌────────▼────────┐
                                            │ Submission CSV   │
                                            │ (Kaggle-ready)   │
                                            └─────────────────┘
```

---

## Project Structure

```
March Machine Learning Mania 2026/
│
├── config.py                   # Central configuration & hyperparameters
├── data_loader.py              # Data ingestion & validation (35 CSVs)
├── feature_engine.py           # Feature engineering pipeline
├── model_engine.py             # Model training & ensemble
├── evaluator.py                # Brier score, temporal CV, diagnostics
├── submission.py               # Kaggle submission generator
├── run_pipeline.py             # Main orchestrator (CLI entry point)
│
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── PROMPT_ENGINEERING_SEQUENCE.md  # Development methodology document
│
├── data/                       # Competition CSV files (not tracked in git)
│   ├── MRegularSeasonCompactResults.csv
│   ├── MNCAATourneyCompactResults.csv
│   ├── MNCAATourneySeeds.csv
│   ├── MasseyOrdinals.csv
│   └── ... (35 files total)
│
└── output/
    ├── models/                 # Saved ensemble models (.pkl)
    ├── submissions/            # Generated submission CSVs
    ├── pipeline.log            # Detailed execution log
    ├── feature_importance_M.csv
    ├── feature_importance_W.csv
    ├── validation_report_M.txt
    ├── validation_report_W.txt
    ├── calibration_M.csv
    └── calibration_W.csv
```

---

## Installation

### Prerequisites

- Python 3.10 or higher
- pip package manager
- Kaggle API credentials (for automatic data download)

### Setup

```bash
# 1. Clone or navigate to the project directory
cd "March Machine Learning Mania 2026"

# 2. Create a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download competition data (requires Kaggle API key)
python run_pipeline.py --mode download

# Or download manually from:
# https://www.kaggle.com/competitions/march-machine-learning-mania-2026/data
# Place all CSV files in the data/ subfolder.
```

---

## Usage

### Full Pipeline (Train → Validate → Predict)

```bash
python run_pipeline.py
```

### Individual Steps

```bash
# Download competition data
python run_pipeline.py --mode download

# Train models only
python run_pipeline.py --mode train

# Run temporal cross-validation
python run_pipeline.py --mode validate

# Generate submission from saved models
python run_pipeline.py --mode predict

# Verbose / debug output
python run_pipeline.py -v
```

### Output

After running the full pipeline:

- **Submission CSV** → `output/submissions/submission_YYYYMMDD_HHMMSS.csv`
- **Validation reports** → `output/validation_report_M.txt`, `output/validation_report_W.txt`
- **Feature importance** → `output/feature_importance_M.csv`, `output/feature_importance_W.csv`
- **Calibration tables** → `output/calibration_M.csv`, `output/calibration_W.csv`
- **Pipeline log** → `output/pipeline.log`

---

## Feature Engineering

### Per-Team Season Features

| Category | Features | Source |
|---|---|---|
| **Basic Stats** | Win%, PPG, Point Differential, Home/Away/Neutral W% | Compact Results |
| **Four Factors** | eFG%, Turnover Rate, Offensive Rebound%, FT Rate | Detailed Results |
| **Advanced** | True Shooting%, 3PT Rate, Assist Rate, Tempo, Net Efficiency | Detailed Results |
| **Momentum** | Last-10-game Win%, Point Diff trend | Compact Results |
| **Strength of Schedule** | 1st-order SOS (opponent W%), 2nd-order SOS | Compact Results |
| **Seed** | Numeric seed (1–16), Play-in indicator | Tournament Seeds |
| **Rankings** | Mean of top-15 Massey Ordinal systems (Men only) | Massey Ordinals |
| **Conference** | Conference mean Win%, Conference tournament strength | Team Conferences |

### Matchup Features

For each Team A vs. Team B matchup:
- **Raw features** for Team A and Team B separately
- **Difference features** (`A - B`) for all numeric stats

This creates a symmetric feature representation where the model learns from
relative team strength.

---

## Model Architecture

### Ensemble Components

| Model | Weight | Strengths |
|---|---|---|
| **XGBoost** | 40% | Non-linear interactions, robust to noise |
| **LightGBM** | 40% | Fast training, handles categorical features |
| **Logistic Regression** | 20% | Linear baseline, inherently well-calibrated |

### Calibration

Post-hoc **isotonic regression calibration** is applied to the ensemble output to
ensure predicted probabilities match observed frequencies. This is critical for
Brier score optimization — a well-calibrated 0.70 prediction should correspond
to a ~70% win rate in the data.

### Prediction Clipping

Predictions are clipped to `[0.025, 0.975]` to prevent catastrophic Brier score
penalties on upsets (e.g., a 16-seed beating a 1-seed).

---

## Validation Strategy

### Temporal Cross-Validation

Traditional k-fold CV would leak future data into training. Instead, we use
**expanding window temporal CV**:

| Fold | Train Seasons | Validate On |
|---|---|---|
| 1 | 2003–2018 | 2019 |
| 2 | 2003–2019 | 2020 |
| 3 | 2003–2020 | 2021 |
| … | … | … |
| 7 | 2003–2024 | 2025 |

**Note:** 2020 tournament was cancelled (COVID-19), so that fold may have minimal validation data.

### Metrics Reported

- **Brier Score** (primary — matches Kaggle evaluation)
- **Brier Decomposition:** Reliability (calibration), Resolution, Uncertainty
- **Accuracy** at 0.5 threshold
- **Log Loss** (secondary probability metric)
- **Calibration Table** (predicted vs. observed frequencies by decile)

---

## Results

Results are generated in the `output/` directory after running the pipeline.
See `validation_report_M.txt` and `validation_report_W.txt` for detailed
per-fold Brier scores and calibration analysis.

---

## License

This project is licensed under the MIT License.

---

## Acknowledgments

- [Kaggle](https://www.kaggle.com/competitions/march-machine-learning-mania-2026)
  for hosting the competition
- Dean Oliver for the *Four Factors of Basketball Success*
- Kenneth Massey for the Massey Ordinals rating system
- Google LLC for sponsoring the competition

---

*Built with precision for the 2026 NSBE AI Impact-A-Thon & Kaggle March Mania.*
