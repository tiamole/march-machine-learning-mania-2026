# PROMETHEUS Framework — March Machine Learning Mania 2026

> **A novel multi-pipeline prediction framework combining Machine Learning Ensembles,
> a Temporal Attention Network, Graph Isomorphism Networks, and Agentic AI for
> predicting every possible matchup in the 2026 NCAA Men's and Women's Basketball Tournaments.**

[![Competition](https://img.shields.io/badge/Kaggle-March%20Mania%202026-blue)](https://www.kaggle.com/competitions/march-machine-learning-mania-2026)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## Table of Contents

1. [Overview](#overview)
2. [PROMETHEUS Architecture](#prometheus-architecture)
3. [HELIX Meta-Learner](#helix-meta-learner)
4. [Competition Context](#competition-context)
5. [Project Structure](#project-structure)
6. [Quick Start](#quick-start)
7. [Installation](#installation)
8. [Usage](#usage)
9. [Pipeline 1: ML Ensemble](#pipeline-1-ml-ensemble)
10. [Pipeline 2: Temporal Attention Network (TAN)](#pipeline-2-temporal-attention-network)
11. [Pipeline 3: Graph Isomorphism Network (GINE)](#pipeline-3-graph-isomorphism-network)
12. [Pipeline 4: Adversarial Coach Observer (ACO)](#pipeline-4-adversarial-coach-observer)
13. [Synergistic Pipeline Arbitration (SPA)](#synergistic-pipeline-arbitration)
14. [Feature Engineering](#feature-engineering)
15. [Validation Strategy](#validation-strategy)
16. [Ablation Study](#ablation-study)
17. [Results](#results)
18. [Experimental Variants](#experimental-variants)
19. [Reproducibility](#reproducibility)
20. [Contributing](#contributing)
21. [License](#license)
22. [Acknowledgments](#acknowledgments)

---

## Overview

This repository implements **PROMETHEUS** (**P**redictive **R**untime for **O**rchestrated
**M**ulti-**E**ngine **T**ournament **H**euristics with **E**mergent **U**nified
**S**trategy) — a novel four-pipeline framework for Kaggle's
[March Machine Learning Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026)
competition ($50,000 prize pool).

### Four Independent Prediction Pipelines

| # | Pipeline | Model | Key Strength |
|---|---|---|---|
| 1 | **ML Ensemble** | XGBoost + LightGBM + CatBoost + Logistic Regression | Data-driven tabular patterns, 45+ engineered features |
| 2 | **Temporal Attention Network (TAN)** | PyTorch Transformer (< 2M params) | Game-by-game trajectories, momentum, streaks |
| 3 | **Graph Isomorphism Network (GINE)** | PyTorch Geometric GNN | Schedule topology, PageRank, network structure |
| 4 | **Adversarial Coach Observer (ACO)** | Algorithmic agentic AI | Bias detection, upset modeling, domain reasoning |

All four pipelines are unified by **Synergistic Pipeline Arbitration (SPA)** — a
confidence-weighted fusion mechanism that dynamically balances contributions per matchup.

Additionally, the **HELIX** (**H**ierarchical **E**nsemble **L**earning with **I**nformation
e**X**change) meta-learner performs cross-representation stacking across five orthogonal
prediction systems.

---

## PROMETHEUS Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                         SHARED DATA LAYER                                │
│  DataStore (35 CSVs) → Feature Engine → Elo/Glicko-2 → Team Features    │
└───────┬───────────────────┬───────────────────┬───────────────┬──────────┘
        │                   │                   │               │
  ┌─────▼──────┐  ┌────────▼────────┐  ┌───────▼───────┐  ┌───▼───────────┐
  │ PIPELINE 1  │  │  PIPELINE 2      │  │ PIPELINE 3    │  │ PIPELINE 4    │
  │ ML Ensemble │  │  Temporal Attn   │  │ GINE (GNN)    │  │ Adversarial   │
  │             │  │  Network (TAN)   │  │               │  │ Coach Observer│
  │ XGBoost     │  │                  │  │ Graph Iso.    │  │               │
  │ LightGBM    │  │ Game Sequences   │  │ Network with  │  │ OBSERVE:      │
  │ CatBoost    │  │ → Transformer    │  │ Edge Features │  │  Bias detect  │
  │ LogReg      │  │ → Cross-Attn     │  │               │  │ REASON:       │
  │ Isotonic    │  │ → Matchup MLP    │  │ PageRank      │  │  Upset model  │
  │ Calibration │  │ → Temp. Calib.   │  │ Topology      │  │ CORRECT:      │
  │ ATOCHI      │  │                  │  │ Margin Reg.   │  │  Adjust conf. │
  │ Oracle      │  │                  │  │               │  │               │
  └─────┬──────┘  └────────┬────────┘  └───────┬───────┘  └───┬───────────┘
        │                   │                   │              │
        └───────────┬───────┴───────────┬───────┘──────────────┘
                    │                   │
         ┌──────────▼────────────┐      │
         │  SYNERGISTIC PIPELINE │      │
         │  ARBITRATION (SPA)    │      │
         │                       │      │
         │  Confidence-weighted  │      │
         │  fusion per matchup   │      │
         │  ML: 0.45 | NN: 0.10 │      │
         │  GNN: 0.20 | ACO:0.25│      │
         └──────────┬────────────┘      │
                    │                   │
         ┌──────────▼────────────┐      │
         │  LogitMetaLearner     │◄─────┘
         │  (8-feature stacker)  │
         └──────────┬────────────┘
                    │
         ┌──────────▼────────────┐
         │  Submission CSV       │
         │  (Kaggle-ready)       │
         └───────────────────────┘
```

---

## HELIX Meta-Learner

HELIX is a **cross-representation stacker** that unifies five orthogonal prediction systems:

| System | Representation | Description |
|---|---|---|
| **R1** | PROMETHEUS ML-Only | 10-model GBDT ensemble on 55 difference features |
| **R2** | v3.0.3 Strength-First | Bradley-Terry + Margin + AdjEff → Ridge logistic (4 features) |
| **R3** | v3.1.1 Game-Level | LightGBM on 100K+ as-of regular-season games |
| **R4** | v3.5 GNN Topological | GINE margin regression + PageRank/SOS/degree |
| **R5** | Seed Baseline | Historical P(upset) by seed matchup |

**Meta-features** include logits from all five systems, pairwise disagreements,
prediction spread, entropy, seed difference, and gender indicator — fed into a
slim Ridge LogisticRegression (C=0.1) trained on expanding-window temporal OOF.

```bash
python helix.py --eval            # Evaluate HELIX across 12 folds
python helix.py --submit          # Generate Stage 1 & Stage 2 submissions
python helix.py --ablation H1     # Run specific HELIX ablation
```

---

## Competition Context

| Dimension | Detail |
|---|---|
| **Competition** | [March Machine Learning Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026) (12th annual) |
| **Sponsor** | Google LLC |
| **Prize Pool** | $50,000 (1st: $10K, 2nd: $8K, 3rd: $7K, 4th–8th: $5K each) |
| **Evaluation Metric** | Brier Score: $\frac{1}{N}\sum_{i=1}^{N}(p_i - y_i)^2$ (lower is better) |
| **Submission Format** | CSV: `ID` = `{Season}_{LowerTeamID}_{HigherTeamID}`, `Pred` = P(lower ID wins) |
| **Scope** | All possible matchups for Men's and Women's 2026 tournaments |
| **Data** | 35 CSV files (Men 1985–2026, Women 1998–2026), detailed box scores from 2003/2010 |
| **Stages** | Stage 1: 2022–2025 (known outcomes). Stage 2: 2026 tournament (live predictions) |
| **External Data** | Allowed if publicly available |

### Leakage Boundaries

- **Available at inference:** All regular-season data through 2026, all historical tournaments 1985–2025, seeds, Massey ordinals
- **Forbidden:** Tournament game outcomes for the season being predicted
- **Boundary:** `DayNum < 136` = regular season; `DayNum ≥ 136` = tournament

---

## Project Structure

```
├── config.py                         # Central configuration (17 dataclasses)
├── data_loader.py                    # Data ingestion & validation (35 CSVs)
├── feature_engine.py                 # 45+ engineered features + rolling stats
├── elo_engine.py                     # MAEK-VCA Elo + Glicko-2 rating system
├── model_engine.py                   # ML ensemble (XGB/LGBM/CB/LogReg + calibration)
├── oracle.py                         # ATOCHI Oracle (historical game lookup)
├── evaluator.py                      # Brier score, temporal CV, diagnostics
├── submission.py                     # Kaggle submission CSV generator
├── run_pipeline.py                   # Main ML pipeline orchestrator (CLI)
│
├── nn_data_engine.py                 # TAN: game sequence data preparation
├── nn_model.py                       # TAN: Temporal Attention Network (PyTorch)
├── gnn_data_engine.py                # GINE: graph data preparation
├── gnn_model.py                      # GINE: Graph Isomorphism Network (PyTorch Geometric)
├── agent_observer.py                 # ACO: Adversarial Coach Observer
│
├── prometheus_orchestrator.py        # Full 4-pipeline PROMETHEUS framework
├── prometheus_orchestrator_local.py  # CPU-optimized local variant
│
├── generate_stage1.py                # Stage 1 submission generator (2022–2025)
├── generate_stage2_hybrid.py         # Stage 2 HOE-A submission generator
├── generate_stage2_prometheus.py     # Stage 2 full PROMETHEUS submission generator
│
├── helix.py                          # HELIX meta-learner (cross-representation stacker)
├── v3_strength_first.py              # v3.0.3: BT + Margin + AdjEff → Ridge
├── v31_game_level.py                 # v3.1.1: Game-level LightGBM (100K+ samples)
├── v35_gnn_topo.py                   # v3.5: GINE topology + margin regression
├── super_ensemble.py                 # Blending: v3.0.3 + v3.1.1 stacker
│
├── cache_gnn.py                      # GNN prediction cache builder
├── validate_submission.py            # Submission CSV format validator
├── run_ablation.py                   # Ablation study runner (32+ experiments)
├── smoke_imports.py                  # Import smoke test
│
├── requirements.txt                  # Python dependencies
├── Makefile                          # Build automation (setup, train, submit)
├── LICENSE                           # MIT License
│
├── docs/                             # Design specifications & methodology
│   ├── HELIX_Design_Spec.md          # HELIX architecture & experiment plan
│   ├── PROMETHEUS_Ablation_Study_Plan.md  # 36–48 ablation experiments
│   ├── Codebase_Audit_and_Design_Spec.md  # Comprehensive codebase audit
│   ├── BRIER_TARGET_STRATEGY.md      # Brier score optimization strategy
│   ├── ABLATION_STATUS.md            # Ablation experiment status tracker
│   ├── AUDIT_REPORT.md               # Pipeline audit findings (42 items)
│   ├── PROMPT_ENGINEERING_SEQUENCE.md # ML pipeline development methodology
│   └── PROMPT_ENGINEERING_SEQUENCE_PROMETHEUS.md  # Framework design narrative
│
├── scripts/                          # Deployment & utility scripts
│   ├── submit_sapelo2.sh             # Submit to UGA Sapelo2 HPC (H100)
│   ├── submit_ablation.sh            # Submit ablation study to HPC
│   ├── retrieve_and_deploy.sh        # Retrieve models & deploy
│   └── poll_job.sh                   # Poll SLURM job status
│
├── kaggle_kernel/                    # Kaggle notebook deployment
│   ├── kernel-metadata.json
│   └── march-madness-2026-ensemble.py
│
├── variants/                         # Experimental variant scripts (v3–v40)
│   ├── v310_asymmetric.py
│   ├── v311_men_d0floor.py
│   ├── ...                           # 30+ experimental variants
│   └── v40_card_diffusion.py
│
├── data/                             # Competition CSV data (not tracked — see Setup)
│   └── ... (35 files)
│
└── output/                           # Generated artifacts (not tracked)
    ├── models/                       # Saved model weights (.pkl, .pt)
    ├── submissions/                  # Generated submission CSVs
    └── ablations/                    # Ablation study logs
```

---

## Quick Start

```bash
# Clone and set up (requires Python 3.10+)
git clone https://github.com/tiamole/march-machine-learning-mania-2026.git
cd march-machine-learning-mania-2026
make setup

# Download competition data (requires Kaggle API credentials)
make data

# Run the full PROMETHEUS pipeline
make prometheus

# Or use the Makefile help
make help
```

---

## Installation

### Prerequisites

- **Python 3.10+**
- **pip** package manager
- **Kaggle API credentials** — place `kaggle.json` in `~/.kaggle/` (see [Kaggle API docs](https://github.com/Kaggle/kaggle-api#api-credentials))
- **Make** (optional — available via `choco install make` on Windows, pre-installed on macOS/Linux)

### Manual Setup

```bash
# 1. Clone the repository
git clone https://github.com/tiamole/march-machine-learning-mania-2026.git
cd march-machine-learning-mania-2026

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows

# 3. Install core dependencies
pip install -r requirements.txt

# 4. Install PyTorch (CPU-only, for TAN pipeline)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 5. Install PyTorch Geometric (for GINE pipeline)
pip install torch-geometric

# 6. Download competition data
python run_pipeline.py --mode download
# Or download manually from:
# https://www.kaggle.com/competitions/march-machine-learning-mania-2026/data
# Place all CSV files in the data/ subfolder.
```

### Verify Installation

```bash
python smoke_imports.py          # Test all imports
python validate_submission.py    # Validate submission format
```

---

## Usage

### Full PROMETHEUS Pipeline (4 pipelines → fused predictions)

```bash
python prometheus_orchestrator.py --mode full --output submission_prometheus.csv
```

### ML Ensemble Only

```bash
python run_pipeline.py
```

### Stage Submissions

```bash
# Stage 1: Historical evaluation (2022–2025)
python generate_stage1.py

# Stage 2: Live tournament predictions
python generate_stage2_hybrid.py              # HOE-A variant (ML only)
python generate_stage2_prometheus.py           # Full PROMETHEUS (ML + NN + GNN + ACO)
```

### HELIX Meta-Learner

```bash
python helix.py --eval                        # 12-fold cross-validation
python helix.py --submit                      # Generate competition submissions
```

### Individual Pipeline Steps

```bash
python run_pipeline.py --mode download         # Download data from Kaggle
python run_pipeline.py --mode train            # Train ML ensemble only
python run_pipeline.py --mode validate         # Run temporal cross-validation
python run_pipeline.py --mode predict          # Generate predictions
python prometheus_orchestrator.py --mode validate  # PROMETHEUS validation
python cache_gnn.py                            # Pre-compute GNN predictions
python run_ablation.py --experiment A02        # Run a specific ablation
```

### Output Artifacts

| Artifact | Path | Description |
|---|---|---|
| ML Models | `output/models/ensemble_*.pkl` | Trained ML ensemble weights |
| NN Models | `output/models/tan_*.pt` | Temporal Attention Network checkpoints |
| Submissions | `output/submissions/submission_*.csv` | Kaggle-ready prediction CSVs |
| Validation | Console output | Per-fold Brier scores, calibration analysis |
| GNN Cache | `output/gnn_cache_*.npz` | Pre-computed GNN embeddings |

---

## Pipeline 1: ML Ensemble

The ML Ensemble is the battle-tested foundation of the prediction system.

| Model | Weight | Strengths |
|---|---|---|
| **XGBoost** | 35% | Non-linear interactions, robust to noise |
| **LightGBM** | 35% | Fast training, handles categorical features |
| **CatBoost** | 10% | Ordered boosting, native categorical support |
| **Logistic Regression** | 20% | Linear baseline, inherently well-calibrated |

Post-hoc **isotonic regression** and **Beta calibration** ensure well-calibrated
probabilities. The **ATOCHI Oracle** provides exact 0/1 predictions for known games.

**Configuration:** All hyperparameters in `config.py` → `ModelConfig` dataclass.

---

## Pipeline 2: Temporal Attention Network

The TAN is a lightweight PyTorch Transformer (< 2M parameters) that processes
each team's **game-by-game trajectory** as a sequence.

**Architecture:**

```
Per-Game Features (14-dim) → Input Projection (64-dim)
    → Sinusoidal Positional Encoding
    → Transformer Encoder (2 layers, 4 heads, GELU)
    → Cross-Attention Bridge (temporal ⊕ static season features)
    → Matchup MLP (element-wise diff + product)
    → Temperature-Scaled Calibration → P(win)
```

**Per-Game Features (14-dimensional):**
Score margin, own/opponent score, win indicator, home/away indicators,
eFG%, turnover rate, offensive rebound%, free throw rate, opponent eFG%,
opponent TO rate, day fraction of season, opponent strength.

**Design Constraints:** CPU-only, < 60s training, < 5MB model.

---

## Pipeline 3: Graph Isomorphism Network

The GINE (Graph Isomorphism Network with Edge Features) models the **schedule topology**
of college basketball as a directed graph where teams are nodes and game results are edges.

**Key Features:**
- **Node features:** Team season statistics, Elo ratings, seed
- **Edge features:** Game margin, location, recency
- **Topological features:** PageRank, betweenness centrality, clustering coefficient
- **Architecture:** 4-layer GINE with global mean pooling → margin regression

**Implementation:** `gnn_data_engine.py` for graph construction, `gnn_model.py` for the network.

---

## Pipeline 4: Adversarial Coach Observer

The ACO is a purely algorithmic agentic AI that operates in three phases:

### Phase 1: OBSERVE
- Classifies each matchup into archetypes: **CHALK**, **UPSET**, **BALANCED**, **ELITE**
- Measures pipeline disagreement between ML, NN, and GNN predictions
- Analyzes calibration biases in historical predictions

### Phase 2: REASON
- **Upset Detection** — adjusts overconfident predictions toward historical
  seed-matchup upset rates (e.g., 5-vs-12 is historically 36% upset rate)
- **Momentum Analysis** — boosts teams on winning streaks or improving trajectories
- **Calibration Correction** — applies bin-level corrections for systematic over/under-confidence

### Phase 3: CORRECT
- Produces adjusted predictions with domain-specific corrections
- Assigns confidence scores (higher when pipelines agree, lower for upsets)
- Computes arbitration weights for PROMETHEUS fusion

---

## Synergistic Pipeline Arbitration

SPA dynamically weights the four pipelines per matchup:

| Pipeline | Base Weight | Role |
|---|---|---|
| **ML Ensemble** | 0.45 | Data-driven statistical foundation |
| **TAN (NN)** | 0.10 | Temporal pattern capture |
| **GINE (GNN)** | 0.20 | Network topology & schedule structure |
| **ACO (Agent)** | 0.25 | Domain reasoning & bias correction |

**Dynamic adjustment:**
- **High ACO confidence** → full weight applied
- **Low ACO confidence** → weight redistributed to ML/NN
- **Pipeline unavailable** → graceful degradation (e.g., ML: 0.60, ACO: 0.40)

The fused predictions are optionally passed through a **LogitMetaLearner** (logistic
regression on 8 meta-features) for final calibration.

---

## Feature Engineering

### Per-Team Season Features (45+ dimensions)

| Category | Features | Source |
|---|---|---|
| **Basic Stats** | Win%, PPG, point differential, home/away/neutral W% | Compact Results |
| **Four Factors** | eFG%, turnover rate, offensive rebound%, FT rate | Detailed Results |
| **Advanced** | True shooting%, 3PT rate, assist rate, tempo, net efficiency | Detailed Results |
| **Momentum** | Last-10-game win%, point differential trend | Compact Results |
| **Strength of Schedule** | 1st-order SOS (opp W%), 2nd-order SOS | Compact Results |
| **Elo Ratings** | MAEK-VCA Elo, Glicko-2 rating deviation | `elo_engine.py` |
| **Seed** | Numeric seed (1–16), play-in indicator | Tournament Seeds |
| **Rankings** | Mean of top-15 Massey Ordinal systems (Men only) | Massey Ordinals |
| **Conference** | Conference mean W%, conference tournament strength | Team Conferences |

### Matchup Features

For each Team A vs. Team B:
- **Difference features** (`A - B`) for all numeric stats
- Creates a symmetric representation where the model learns from *relative* strength

---

## Validation Strategy

### Temporal Cross-Validation

To prevent future data leakage, we use **expanding window temporal CV**:

| Fold | Train Seasons | Validate On |
|---|---|---|
| 1 | 2003–2018 | 2019 |
| 2 | 2003–2019 | 2021 |
| 3 | 2003–2021 | 2022 |
| 4 | 2003–2022 | 2023 |
| 5 | 2003–2023 | 2024 |
| 6 | 2003–2024 | 2025 |

Applied for both Men's and Women's tournaments → **12 folds total** (6 seasons × 2 genders).

**Note:** 2020 tournament was cancelled (COVID-19) and is excluded.

### Metrics

| Metric | Role |
|---|---|
| **Brier Score** | Primary (matches Kaggle evaluation) |
| **Brier Decomposition** | Reliability, Resolution, Uncertainty |
| **Log Loss** | Secondary probability metric |
| **Accuracy** | At 0.5 threshold |
| **Calibration Table** | Predicted vs. observed frequencies by decile |
| **Per-Pipeline Brier** | ML, NN, GNN, ACO individual performance |

---

## Ablation Study

A comprehensive ablation study plan covers **36–48 experiments** across six tiers:

| Tier | Focus | Runs | Examples |
|---|---|---|---|
| **0** | Sanity & correctness | 3–5 | Reproducibility, leakage audit |
| **1** | Highest-ROI improvements | 8–10 | Drop NN, feature selection, regularization |
| **2** | Architecture variants | 6–8 | Layer counts, model swaps, GNN ablation |
| **3** | Training dynamics | 8–10 | LR sweeps, gradient clipping, early stopping |
| **4** | Calibration & ensemble | 5–7 | Beta vs isotonic, meta-learner variants |
| **5** | Speed/memory optimization | 3–4 | Model pruning, caching strategies |

**Pruning rule:** Ablations exceeding baseline Brier by > 0.003 after 3 folds are killed early.

See [`docs/PROMETHEUS_Ablation_Study_Plan.md`](docs/PROMETHEUS_Ablation_Study_Plan.md) for the full plan and
[`docs/ABLATION_STATUS.md`](docs/ABLATION_STATUS.md) for current progress.

---

## Results

### Cross-Validation Performance (12-fold temporal CV)

| System | Mean Brier | Notes |
|---|---|---|
| PROMETHEUS v2.28b (ML+GNN+ACO) | 0.1653 | E5 power gate |
| PROMETHEUS v2.0 (Meta-learner) | 0.1660 | LogitMetaLearner |
| v3.0.3 (Strength-First) | 0.1654 | BT + Margin + AdjEff |
| v3.18 (Conservative) | 0.1615 | Combined v2 Brier |

### Per-Fold Distribution

| Fold Profile | Brier Range | Examples |
|---|---|---|
| Easy (chalk-heavy) | 0.11–0.13 | W_2025, W_2024 |
| Medium | 0.13–0.17 | M_2025, W_2022 |
| Hard (upset-heavy) | 0.17–0.22 | M_2022, M_2023 |

### Irreducible Brier Estimates

| Tournament Profile | Estimated Irreducible |
|---|---|
| Chalk-heavy year | 0.10–0.12 |
| Average year | 0.12–0.14 |
| Upset-heavy year | 0.14–0.17 |

---

## Experimental Variants

The `variants/` directory contains 30+ experimental scripts exploring different approaches:

| Series | Description | Key Innovation |
|---|---|---|
| **v3.x** | Independent representation systems | Strength-first, game-level, GNN topology |
| **v31x** | Submission refinements | Floor/cap adjustments, gender-specific tuning |
| **v32–v38** | Blending & gating strategies | Domain blend, disagreement gate, recency weighting |
| **v39–v40** | Advanced techniques | D2 locking, cardinality-aware diffusion |

These are preserved for experimental reference and ablation reproducibility.

---

## Reproducibility

### Random Seed Control

All sources of randomness are seeded via `config.py`:

| Source | Seed | Control |
|---|---|---|
| NumPy / Python global | 42 | `PipelineConfig.__post_init__` |
| GBDT models (XGB/LGBM/CatBoost) | 42 | Per-model config |
| PyTorch (NN/GNN) | 42 | `torch.manual_seed(42)` + deterministic backends |
| Train/test splits | 42 | `random_state=split_seed` |
| Meta-learner | 42 | `random_state=42` |

### Hardware Tested

| Environment | Specs | Runtime |
|---|---|---|
| **Local** | Windows, Python 3.10, CPU-only | ~30 min (ML only) |
| **UGA Sapelo2 HPC** | NVIDIA H100 80GB, 120GB RAM, SLURM | ~82 min (full pipeline) |

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Run the smoke test: `python smoke_imports.py`
4. Validate submissions: `python validate_submission.py`
5. Submit a pull request

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## Acknowledgments

- [Kaggle](https://www.kaggle.com/competitions/march-machine-learning-mania-2026)
  for hosting the competition
- Google LLC for sponsoring the competition
- Dean Oliver for the *Four Factors of Basketball Success*
- Kenneth Massey for the Massey Ordinals rating system
- PyTorch and PyTorch Geometric teams for deep learning frameworks
- UGA Georgia Advanced Computing Resource Center (GACRC) for Sapelo2 HPC access

---

*PROMETHEUS Framework — Built by Taiwo Feyijimi for the 2026 Kaggle March Machine Learning Mania Competition.*
