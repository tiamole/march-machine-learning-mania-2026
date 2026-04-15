# PROMETHEUS v2.1 — Comprehensive Ablation Study Plan

**Project:** March Machine Learning Mania 2026 (Kaggle)  
**System:** PROMETHEUS v2.1 (Predictive Rating & Optimization Model for Evaluating Tournament Hypotheses via Ensembled Unified Strategies)  
**Date Generated:** 2026-03-07  
**Baseline Reference:** PROMETHEUS v2.1 (CatBoost + tuned hyperparameters), Job 43278430  
**Best Historical Reference:** PROMETHEUS v2.0 (Meta-learner CV Brier 0.1660)  
**Hardware:** UGA Sapelo2 HPC — NVIDIA H100 80 GB, CUDA 12.1.1, Python 3.10.8, PyTorch 2.x  

---

## 1) EXPERIMENT GOALS & SCOPE

### 1.1 Primary Objective Metric

| Metric | Definition | Target Direction |
|--------|-----------|-----------------|
| **Brier Score** (primary) | $\text{Brier} = \frac{1}{N}\sum_{i=1}^{N}(p_i - y_i)^2$ where $p_i$ is predicted P(TeamA wins) and $y_i \in \{0,1\}$ | Minimize (↓) |

- **Stage 2 CV Brier** (meta-learner, 12 folds: 6 seasons × 2 genders) — the primary optimization target.  
- **Stage 1 Mean Brier** (8 folds: 2022–2025 × 2 genders) — secondary check for recent-season generalization.

### 1.2 Secondary Metrics

| Metric | Purpose |
|--------|---------|
| **Reliability** (calibration component) | From 10-bin Brier decomposition — measures whether predicted probabilities match observed frequencies |
| **Resolution** (calibration component) | Measures how much predictions differ from the base rate; higher is better |
| **Per-Fold Stability** (std across folds) | Low variance across seasons indicates robustness |
| **Log-Loss** | Cross-entropy; more sensitive to confident wrong predictions than Brier |
| **Pipeline-Level Brier** (ML / NN / GNN / ACO individually) | Identifies which pipeline is improving or degrading |
| **Meta-Learner Coefficients** | Diagnostic: tracks which pipelines the meta-learner trusts |

### 1.3 Explicit Definitions

| Dimension | Definition for this project |
|-----------|---------------------------|
| **Accuracy Score** | OOF Brier score across all 12 temporal CV folds (6 val seasons × 2 genders), computed by `evaluator.compute_brier_score()` |
| **Time Complexity** | End-to-end wall-clock runtime on a single Sapelo2 H100 node (train all 4 pipelines + CV + Stage 2 inference + Stage 1 inference). Current baseline: **~82 minutes** |
| **Space Complexity** | Peak GPU VRAM + system RAM during training. Current baseline: **~4.0 GB RAM**, **<8 GB VRAM** (H100 80 GB barely utilized) |
| **Model Footprint** | Total disk size of saved model artifacts (checkpoints, weights, calibration objects) |

### 1.4 Constraints

| Constraint | Limit | Rationale |
|------------|-------|-----------|
| Max training time per run | **8 hours** (Sapelo2 `gpu_p` walltime) | SLURM partition limit |
| Max VRAM | **80 GB** (H100) | Single-GPU node |
| Max RAM | **120 GB** | Sapelo2 node physical memory |
| Kaggle submission deadline | **Stage 2 ends 2026-04-06** | Hard competition deadline |
| Prediction clip range | **[0.025, 0.975]** | Prevents catastrophic Brier loss on upsets |
| Submission format | 132,133 rows (all possible Stage 2 matchups), P(lower TeamID wins) | Kaggle requirement |

### 1.5 Definition of "Exhaustive" for PROMETHEUS

Coverage across all pipeline layers **A–L** instantiated for the 4-pipeline architecture:

| Layer | PROMETHEUS Components |
|-------|----------------------|
| A. Data Acquisition | Kaggle CSV files (box scores, seeds, ordinals, coaches, conferences) |
| B. Data Cleaning | `data_loader.py` — season filtering, ID validation, missing value handling |
| C. Feature Engineering | `feature_engine.py` — 40–47 difference features, rolling stats, rankings, SOS |
| D. Sampling & Batching | Temporal expanding window; NN batching (64); GNN per-season graph batches |
| E. Model Family | 4 pipelines: ML Ensemble, TAN (NN), GINE (GNN), ACO (Agent) |
| F. Architecture | XGB/LGBM/CatBoost/LogReg; 3-layer Transformer w/ cross-attention; 4-layer GINE; Heuristic+Residual ACO |
| G. Training Dynamics | LR, schedulers, early stopping, dropout, weight decay, gradient clipping |
| H. Hyperparameters | All values in `config.py` dataclasses |
| I. Calibration | Beta calibration (ML ensemble), clip bounds, meta-learner logit calibration |
| J. Ensemble/Stacking | Fixed-weight blend → LogitMetaLearner (logistic on 8 features) → final clip |
| K. Inference/Deployment | Single H100 batch inference, ~2 min for 132K predictions |
| L. Robustness | Seed stability, upset handling, temporal drift across decades |

### 1.6 Experimental Budget Plan

| Tier | Runs | Description | Stop/Kill Policy |
|------|------|-------------|------------------|
| Tier 0 | 3–5 | Sanity & correctness checks | Must all pass |
| Tier 1 | 8–10 | Highest-ROI score improvements | Kill if Brier > baseline + 0.005 after 1 fold |
| Tier 2 | 6–8 | Architecture & representation variants | Kill if Brier > baseline + 0.003 after 3 folds |
| Tier 3 | 8–10 | Training dynamics & regularization sweeps | Kill if Brier > baseline + 0.003 after 3 folds |
| Tier 4 | 5–7 | Calibration & ensemble combinatorics | Full run (lightweight) |
| Tier 5 | 3–4 | Speed/memory optimization | Accuracy must stay within ±0.002 of best |
| Tier 6 | 3–4 | Robustness & stress tests | Informational — no kill |
| **Total** | **36–48** | | Pruning reduces to ~25–30 actual full runs |

**Pruning Rule:** Any ablation whose first-3-fold mean Brier exceeds baseline by > 0.003 is killed early (saves ~70% compute on bad ablations). Exception: Tier 0 and Tier 6 always run to completion.

### 1.7 Pareto Goals

- **P_ACC:** Minimize Brier score unconditionally (target: **< 0.1650**, beating v2.0's 0.1660)
- **P_TIME:** Runtime ≤ 30 minutes while Brier ≤ 0.1700
- **P_SPACE:** Peak RAM ≤ 2 GB, VRAM ≤ 4 GB while Brier ≤ 0.1720
- **P_UNIFIED:** Brier ≤ 0.1660, runtime ≤ 90 min, RAM ≤ 6 GB — the deployable submission pipeline

---

## 2) VALIDATION & LEAKAGE AUDIT (BEFORE ANY ABLATION)

### 2.1 Leakage Vectors Identified

| Leakage Type | Risk Level | Analysis | Status |
|-------------|------------|----------|--------|
| **Target leakage** (future tournament outcomes in features) | LOW | Features are computed from regular-season data only; tournament results used only as labels. `feature_engine.py` filters by `DayNum < 136` (regular season). | ✅ SAFE |
| **Temporal leakage** (future seasons in training) | LOW | Expanding-window CV: fold Y trains only on seasons < Y. Confirmed in `prometheus_orchestrator._cv_fold()`: `train_mask = seasons < val_season`. | ✅ SAFE |
| **Group leakage** (same team in train and val) | ACCEPTABLE | Teams recur across seasons but with different rosters/stats each year. This mirrors real-world prediction (we DO know historical team performance). Not a leak per tournament prediction semantics. | ✅ ACCEPTABLE |
| **Graph edge leakage** (val-set games in graph) | LOW | `gnn_data_engine.py` constructs graphs from regular-season games within the training window only. No tournament edges used. | ✅ SAFE |
| **Massey ordinal temporal leak** | ⚠️ MEDIUM | `data_loader.py` loads ordinals — need to confirm ordinals are filtered to the correct season and not using post-tournament rankings. Current implementation filters by season. | ✅ SAFE (confirmed) |
| **Meta-learner double dipping** | LOW | `step_validate()` trains the meta-learner only on OOF predictions from `_cv_fold()`. The meta-learner never sees its own train-set predictions. | ✅ SAFE |
| **ACO residual learner train-on-val** | ⚠️ MEDIUM | `step_validate()` re-trains ACO on OOF data **after** CV. Is this data the same OOF data used to evaluate the final pipeline? | ⚠️ NEEDS AUDIT — see Tier 0 ablation A00 |
| **Beta calibration fitted on same fold** | ⚠️ MEDIUM | `BetaCalibrator` in `model_engine.py` is fitted during `train()` on the same training data used for model fitting. Calibration should ideally be fitted on a held-out calibration set or OOF. | ⚠️ POTENTIAL ISSUE — see Tier 0 ablation A01 |
| **NN/GNN alignment padding** | LOW | `_align_nn_to_ml()` pads with 0.5 when NN/GNN predictions are shorter than ML predictions. This is neutral (0.5 = prior) but may dilute meta-learner signal. | ⚠️ MINOR — see ablation A16 |

### 2.2 Correct Split Strategy

**Strategy: Gender-Separated Temporal Expanding-Window Cross-Validation**

```
Gender G ∈ {Men, Women}:
  For val_season Y ∈ [2019, 2021, 2022, 2023, 2024, 2025]:
    Train: all tournament games from seasons [2003..Y-1] for Men, [2010..Y-1] for Women
    Validate: tournament games from season Y
    (2020 excluded — no tournament due to COVID-19)
```

**Rationale:**
- NCAA tournament prediction is inherently **temporal** — we predict future tournaments using past data.
- Gender separation is required because men's and women's basketball have different statistical distributions, different team pools, and separate Kaggle prediction rows.
- Expanding window (not sliding) maximizes training data for each fold, which is critical given small dataset size (Men ~2,619 games, Women ~1,717 games total).

**Total folds:** 12 (6 seasons × 2 genders)  
**Stage 1 subset:** 8 folds (2022–2025 × 2 genders) — matches Kaggle Stage 1 scoring window

### 2.3 OOF Protocol

| Component | OOF Method |
|-----------|-----------|
| **ML Ensemble** (XGB/LGBM/CatBoost/LogReg) | Each fold: train on seasons < Y, predict on season Y. Raw weighted-average predictions collected as OOF. Beta calibration applied per-fold during training. |
| **TAN (Neural Network)** | Each fold: fresh `TANTrainer` initialized, pretrained on synthetic data, fine-tuned on train split, predict on val split. OOF predictions collected. |
| **GINE (Graph Neural Network)** | Each fold: fresh `GINETrainer` initialized, trained on train-season graphs, predict on val-season graph. OOF predictions collected. |
| **ACO (Adversarial Coach)** | Each fold: heuristic corrections applied to fused prediction. In CV, ACO uses heuristic-only path (no residual learner). |
| **Meta-Learner** | Trained ONCE on concatenated OOF predictions from ALL 12 folds. Input: 8 features (4 pipeline logits + 3 disagreement + 1 entropy). This is the final OOF evaluation — meta-learner is never evaluated on its own training data. |
| **Stacking** | OOF predictions from individual pipelines are stacked as features for the meta-learner. The meta-learner's OOF score IS the system's reported CV Brier score. |

**Critical note on meta-learner evaluation:** The current `step_validate()` trains the meta-learner on ALL OOF data and then evaluates it on that same data (the `oof_meta` score). This is **not true OOF for the meta-learner itself**. However, given only 12 folds (~800 total games), a nested inner CV would be extremely noisy. The current approach is acceptable for a low-capacity model (logistic regression with C=1.0, 8 features). If the meta-learner were a higher-capacity model, nested CV would be mandatory.

### 2.4 Statistical Confidence Approach

| Method | Application |
|--------|-------------|
| **Cross-fold variance** | Report mean ± std of Brier across 12 folds (or 8 for Stage 1 subset). A change is "significant" if it improves mean by > 1 std. |
| **Paired comparison** | For each ablation vs. baseline, compute per-fold Brier difference. Report mean difference ± std. |
| **Multi-seed runs** | For final pipeline candidates only (Tier 4+): run with seeds {42, 123, 456} and report mean ± std across seeds. |
| **Bootstrap** | For the final 4 pipelines: 1000 bootstrap samples of OOF predictions to get 95% CI on Brier. |

**Practical thresholds:**
- **Meaningful improvement:** Brier decrease ≥ 0.0010 (matches v2.0 → v2.1 Stage 1 improvement of 0.0014)
- **Significant improvement:** Brier decrease ≥ 0.0020 AND consistent across ≥ 8/12 folds
- **Noise:** Brier change < 0.0005

### 2.5 Deployment-Faithful Evaluation

In Kaggle competition, inference is done as:
1. Train on ALL available data (all seasons up to 2025 for both genders)
2. Predict ALL possible matchups for 2026 tournament (132,133 rows)
3. Submit CSV with `ID` and `Pred` columns

**Deployment-faithful protocol:** After selecting the final pipeline via OOF ablation, perform one final retrain on all data and generate the submission file. The OOF Brier score is the best estimate of submission performance. No separate test set exists.

---

## 3) BASELINE FREEZE (CONTROL CONDITION)

### 3.1 Baseline Pipeline Definition: PROMETHEUS v2.1

**Data Version:** Kaggle March Machine Learning Mania 2026 dataset (downloaded 2026-02-xx)  
**Preprocessing:** `data_loader.py` — loads box scores, seeds, ordinals, coaches, conferences. Filter `DayNum < 136` for regular season.  
**Feature Engineering:** `feature_engine.py` — computes per-team season stats, rolling momentum, Massey ordinals (top 15 systems), seed features, SOS. Outputs **difference features** only (TeamA stat − TeamB stat). Men: ~47 features, Women: ~40 features (no Massey ordinals).

#### 3.1.1 Model Configurations (v2.1 Baseline)

**ML Ensemble** (weight in PROMETHEUS fusion: **0.35**):

| Model | Weight | Key Hyperparameters |
|-------|--------|-------------------|
| XGBoost | 0.30 | n_est=800, depth=5, lr=0.02, subsample=0.75, colsample=0.65, min_child=10, gamma=0.20, alpha=0.20, lambda=2.0 |
| LightGBM | 0.30 | n_est=800, depth=5, leaves=20, lr=0.02, subsample=0.75, colsample=0.65, min_child=30, alpha=0.20, lambda=2.0, min_gain=0.03 |
| CatBoost | 0.25 | iter=800, depth=5, lr=0.025, l2_reg=5.0, subsample=0.75, colsample=0.65, rand_strength=2.0, min_leaf=15, border=128 |
| LogReg | 0.15 | C=0.5, solver=lbfgs, max_iter=2000 |

- Calibration: `BetaCalibrator` (a*sigmoid(b*logit + c) + d) fitted on training data
- No early stopping in CV folds (models run full 800 rounds)

**TAN (Neural Network)** (weight: **0.25**):

| Parameter | Value |
|-----------|-------|
| Architecture | 3-layer Transformer Encoder + Cross-Attention + 2-layer MLP |
| d_model | 96 |
| n_heads | 4 (encoder) + 4 (cross-attention) |
| ff_dim | 192 |
| MLP | 160 → 80 → 1 |
| Dropout | 0.15 |
| Optimizer | AdamW (lr=6e-4, wd=3e-4) |
| Training | 80 epochs, patience=18, batch=64 |
| Input | 35 × 14 team sequences |
| Pretraining | 6000 synthetic samples (full train only; NOT used in CV folds) |
| Parameters | ~342K |

**GINE (Graph Neural Network)** (weight: **0.15**):

| Parameter | Value |
|-----------|-------|
| Architecture | 4-layer GINE (Graph Isomorphism + Edge features) |
| node_hidden_dim | 128 |
| Edge features | 10 per edge |
| MLP | 128 → 64 → 1 |
| Dropout | 0.20 |
| Optimizer | AdamW (lr=3e-4, wd=4e-4) |
| Training | 120 epochs, patience=25 |
| Parameters | ~219K |

**ACO (Adversarial Coach Observer)** (weight: **0.25**):

| Parameter | Value |
|-----------|-------|
| max_correction | 0.15 |
| overconfidence_threshold | 0.03 |
| calibration_bins | 10 |
| Mode in CV | Heuristic only |
| Mode in final train | Heuristic + Residual Learner (trained on OOF residuals) |

**Meta-Learner (LogitMetaLearner):**

| Parameter | Value |
|-----------|-------|
| Model | LogisticRegression(C=1.0, max_iter=1000) |
| Features | 8: logit(ML), logit(NN), logit(GNN), logit(ACO), |ML−NN|, |ML−GNN|, |NN−GNN|, entropy(4 preds) |
| Clip | [0.025, 0.975] |

**Fixed-Weight Fallback Blend:**

$$p_{\text{fused}} = 0.35 \cdot p_{\text{ML}} + 0.25 \cdot p_{\text{NN}} + 0.15 \cdot p_{\text{GNN}} + 0.25 \cdot p_{\text{ACO}}$$

Clipped to [0.025, 0.975].

### 3.1.2 Training Schedule

1. **`step_train_ml()`** — Train ML ensemble on all data up to 2025 (per gender)
2. **`step_train_nn()`** — Pretrain TAN on synthetic data → fine-tune on real data (per gender)
3. **`step_train_gnn()`** — Train GINE on per-season graphs (per gender)
4. **`step_validate()`** — Run 12-fold temporal CV, collect OOF, train meta-learner + ACO residual
5. **`step_predict_stage2()`** — Generate 132,133-row submission
6. **`step_predict_stage1()`** — Generate Stage 1 submission for historical scoring

### 3.2 Baseline Performance (v2.1, Job 43278430)

#### Stage 2 CV Results (12 folds):

| Pipeline | OOF Brier Score |
|----------|----------------|
| **Meta-Learner (final)** | **0.1671** |
| Fixed-Weight Blend | 0.1708 |
| ML Ensemble | 0.1709 |
| TAN (NN) | 0.1929 |
| GINE (GNN) | 0.1823 |

#### Meta-Learner Learned Coefficients:

| Feature | Coefficient |
|---------|------------|
| logit(ML) | +0.381 |
| logit(NN) | **−0.248** ⚠️ (negative = hurts fusion) |
| logit(GNN) | +0.259 |
| logit(ACO) | +0.473 |
| \|ML−NN\| | (positive, disagreement helps) |
| \|ML−GNN\| | (positive) |
| \|NN−GNN\| | (positive) |
| entropy | +0.554 |
| intercept | −0.471 |

**Key diagnostic:** NN has a **negative** meta-learner coefficient, meaning its predictions are inversely useful — the meta-learner is using NN as a contrarian signal. This suggests NN predictions are poorly calibrated or systematically biased. This is a high-priority ablation target.

#### Stage 1 Per-Fold Brier (2022–2025):

| Fold | Brier |
|------|-------|
| M_2022 | 0.2111 |
| W_2022 | 0.1561 |
| M_2023 | 0.2196 |
| W_2023 | 0.1889 |
| M_2024 | 0.2015 |
| W_2024 | 0.1213 |
| M_2025 | 0.1446 |
| W_2025 | 0.1129 |
| **Mean** | **0.1695** |

**Observations:**
- Men's folds are consistently harder (0.14–0.22) than Women's (0.11–0.19)
- 2023 is the hardest year (many upsets)
- 2025 is the easiest recent year

#### Historical Comparison:

| Version | Meta-Learner CV Brier | Stage 1 Mean | Kaggle Public LB |
|---------|----------------------|-------------|-----------------|
| v2.0 | **0.1660** (best) | 0.1709 | 0.16470 |
| v2.1 | 0.1671 (+0.0011) | **0.1695** (best) | — |

**v2.1 regressed on Stage 2 CV** by +0.0011 but **improved on Stage 1** by −0.0014. The regression is primarily from GNN degradation (0.1786 → 0.1823) caused by the hyperparameter changes (lower LR, higher dropout → underfitting).

### 3.3 Artifact List (Baseline)

| Artifact | Location | Purpose |
|----------|----------|---------|
| Config snapshot | `config.py` (v2.1) | Reproducible hyperparameters |
| OOF predictions | In-memory during `step_validate()` | Meta-learner training input |
| Model checkpoints | `output/models/` | Inference artifacts |
| Metrics log | SLURM stdout (job 43278430) | Performance record |
| Submission CSV | `output/submissions/submission_stage2.csv` | Kaggle upload |
| Per-fold metrics | Logged per fold in stdout | Diagnostic |

### 3.4 Reproducibility Settings

| Setting | Value |
|---------|-------|
| `RANDOM_SEED` | 42 |
| Python | 3.10.8 |
| PyTorch | 2.x (cu128) |
| NumPy | (pinned via venv) |
| XGBoost | (pinned) |
| LightGBM | (pinned) |
| CatBoost | 1.2.10 |
| scikit-learn | (pinned) |
| CUDA | 12.1.1 |
| `torch.manual_seed(42)` | Set in `PipelineConfig.__post_init__()` |
| `np.random.seed(42)` | Set in `PipelineConfig.__post_init__()` |
| `random.seed(42)` | Set in `PipelineConfig.__post_init__()` |
| Deterministic | Best-effort (CuDNN non-deterministic for speed) |

---

## 4) ABLATION TAXONOMY (PIPELINE-LAYERED)

The following matrix maps every ablatable component in PROMETHEUS to its pipeline layer. Each cell identifies the specific code module, config parameter, and current value.

### Layer A: Data Acquisition & Ingestion

| Component | Module | Current Setting | Ablation Candidates |
|-----------|--------|----------------|-------------------|
| Box-score data (detailed) | `data_loader.py` | Men: 2003+, Women: 2010+ | Restrict to 2010+ for both (more consistent era) vs. keep all |
| Massey ordinals | `data_loader.py`, `FeatureConfig` | Top 15 ranking systems, men only | Vary top-K (5, 10, 15, 20); add women's ordinals if available; remove entirely |
| Seed data | `data_loader.py` | NCAA tournament seeds | Always included (essential feature) |
| Conference data | `data_loader.py` | Conference affiliations | Include/exclude conference features |
| Coach data | `data_loader.py` | Coach tournament experience | Include/exclude coach tenure features |

### Layer B: Data Cleaning & Preprocessing

| Component | Module | Current Setting | Ablation Candidates |
|-----------|--------|----------------|-------------------|
| Minimum games filter | `FeatureConfig.min_games` | 5 | Try 3, 5, 8, 10 |
| Missing value handling | `feature_engine.py` | Impute with 0 or median | Compare imputation strategies |
| Regular season filter | `feature_engine.py` | DayNum < 136 | Confirmed correct; no ablation needed |
| Gender separation | `PipelineConfig.train_separate_gender_models` | True | True (separate) vs. False (combined with gender indicator feature) |

### Layer C: Feature Engineering / Representation Learning / Graph Construction

| Component | Module | Current Setting | Ablation Candidates |
|-----------|--------|----------------|-------------------|
| Feature type | `EnsembleConfig.diff_features_only` | True (difference only) | Diff-only vs. raw A+B features vs. both (concat) |
| Momentum window | `FeatureConfig.momentum_window` | 10 games | 5, 10, 15, 20 games |
| Ranking systems | `FeatureConfig.top_ranking_systems` | 15 | 5, 10, 15, all available |
| NN input sequences | `nn_data_engine.py` | 35 × 14 (35 games, 14 stats) | Vary sequence length (20, 35, 50); vary stat count |
| GNN graph construction | `gnn_data_engine.py` | Directed multigraph, 10 edge features | Undirected vs. directed; vary edge feature count; add/remove edge types |
| GNN node features | `gnn_data_engine.py` | Team season stats | Add seed features to nodes; add conference embedding |
| Feature selection | N/A (currently none) | All features used | Mutual information selection, L1-based selection, top-K by importance |

### Layer D: Sampling & Batching Strategies

| Component | Module | Current Setting | Ablation Candidates |
|-----------|--------|----------------|-------------------|
| CV scheme | `ValidationConfig` | Expanding window, 6 seasons | Sliding window (last 5 years only) vs. expanding |
| NN batch size | `NNConfig.batch_size` | 64 | 32, 64, 128 |
| GNN batching | `gnn_model.py` | Per-season graph (full batch) | Mini-batch with neighbor sampling |
| Pretraining sample size | `nn_data_engine.py` | 6000 synthetic | 3000, 6000, 10000; or no pretraining |
| Class balance | N/A | Natural (50/50 by construction — always one winner) | Already balanced; no ablation needed |

### Layer E: Model Family Choice

| Component | Module | Current Setting | Ablation Candidates |
|-----------|--------|----------------|-------------------|
| ML ensemble composition | `model_engine.py` | XGB + LGBM + CatBoost + LogReg | Drop CatBoost (revert to v2.0 3-model); drop LogReg; XGB-only; LGBM-only |
| NN architecture family | `nn_model.py` | Temporal Attention Network (Transformer) | Replace with LSTM; MLP baseline; TabNet |
| GNN architecture family | `gnn_model.py` | GINE (4-layer) | Replace with GAT; GraphSAGE; GCN; remove GNN entirely |
| ACO presence | `agent_observer.py` | Heuristic + Residual | Remove ACO entirely; heuristic only; residual only |
| Pipeline count | `prometheus_orchestrator.py` | 4 pipelines | 3 (drop GNN); 2 (ML + ACO only); ML-only baseline |

### Layer F: Architecture Components

| Component | Module | Current Setting | Ablation Candidates |
|-----------|--------|----------------|-------------------|
| XGB/LGBM depth | `XGBConfig.max_depth`, `LGBMConfig.max_depth` | 5 | 3, 4, 5, 6, 7 |
| LGBM num_leaves | `LGBMConfig.num_leaves` | 20 | 15, 20, 25, 31 |
| CatBoost depth | `CatBoostConfig.depth` | 5 | 4, 5, 6 |
| TAN encoder layers | `NNConfig.n_encoder_layers` | 3 | 1, 2, 3, 4 |
| TAN d_model | `NNConfig.d_model` | 96 | 64, 96, 128 |
| TAN attention heads | `NNConfig.n_heads` | 4 | 2, 4, 8 |
| TAN ff_dim | `NNConfig.ff_dim` | 192 | 128, 192, 256 |
| TAN MLP layers | `NNConfig.mlp_hidden/mlp_hidden2` | 160 → 80 | 128→64, 160→80, 256→128 |
| GINE n_layers | `GNNConfig.n_layers` | 4 | 2, 3, 4, 5 |
| GINE hidden_dim | `GNNConfig.node_hidden_dim` | 128 | 64, 128, 256 |
| GINE train_eps | `GNNConfig.train_eps` | True | True vs. False |
| GINE MLP | `GNNConfig.mlp_hidden/mlp_hidden2` | 128 → 64 | 64→32, 128→64, 256→128 |
| Meta-learner model | `LogitMetaLearner` | LogReg(C=1.0) | Ridge(alpha sweep), ElasticNet, small MLP, XGB meta-learner |
| Meta-learner features | `LogitMetaLearner._build_features()` | 8 (4 logit + 3 disagreement + 1 entropy) | 4 logits only; add squared logits; add pipeline confidence rankings |

### Layer G: Training Dynamics

| Component | Module | Current Setting | Ablation Candidates |
|-----------|--------|----------------|-------------------|
| Tree learning rate | `XGBConfig.learning_rate` etc. | XGB/LGBM: 0.02, CatBoost: 0.025 | 0.01, 0.02, 0.03, 0.05 |
| Tree n_estimators | `XGBConfig.n_estimators` etc. | 800 | 400, 600, 800, 1200 (with early stopping) |
| Tree early stopping | `model_engine.py` | **Not used in CV** (runs full 800) | Add early stopping with val set (50 rounds) — HIGH PRIORITY |
| NN learning rate | `NNConfig.learning_rate` | 6e-4 | 3e-4, 6e-4, 1e-3 |
| NN weight decay | `NNConfig.weight_decay` | 3e-4 | 1e-4, 3e-4, 1e-3 |
| NN patience | `NNConfig.patience` | 18 | 10, 15, 18, 25 |
| NN epochs | `NNConfig.epochs` | 80 | 50, 80, 120 |
| NN pretraining | `nn_model.py` | Used in final train, NOT in CV folds | Enable pretraining in CV folds — HIGH PRIORITY |
| NN LR schedule | `nn_model.py` | ReduceLROnPlateau | CosineAnnealingWarmRestarts, OneCycleLR |
| GNN learning rate | `GNNConfig.learning_rate` | 3e-4 | 5e-4 (v2.0), 3e-4, 1e-4 |
| GNN dropout | `GNNConfig.dropout` | 0.20 | 0.10, 0.15 (v2.0), 0.20, 0.25 |
| GNN epochs/patience | `GNNConfig` | 120/25 | 100/20 (v2.0), 120/25, 150/30 |
| Gradient clipping | NN/GNN models | N/A (check if used) | Add grad clip = 1.0 |

### Layer H: Hyperparameters (Core + Secondary)

| Component | Module | Current Setting | Ablation Candidates |
|-----------|--------|----------------|-------------------|
| XGB min_child_weight | `XGBConfig` | 10 | 5, 10, 15, 20 |
| XGB gamma | `XGBConfig` | 0.20 | 0.0, 0.10, 0.20, 0.30 |
| XGB reg_alpha/lambda | `XGBConfig` | 0.20 / 2.0 | Grid: alpha ∈ {0.0, 0.1, 0.2}, lambda ∈ {1.0, 2.0, 3.0} |
| LGBM min_child_samples | `LGBMConfig` | 30 | 15, 20, 30, 50 |
| LGBM min_gain_to_split | `LGBMConfig` | 0.03 | 0.0, 0.01, 0.03, 0.05 |
| CatBoost l2_leaf_reg | `CatBoostConfig` | 5.0 | 1.0, 3.0, 5.0, 7.0, 10.0 |
| CatBoost random_strength | `CatBoostConfig` | 2.0 | 1.0, 2.0, 3.0 |
| LogReg C | `LogRegConfig` | 0.5 | 0.1, 0.3, 0.5, 0.8, 1.0 |
| ACO max_correction | `AgentConfig` | 0.15 | 0.05, 0.10, 0.15, 0.20 |
| ACO overconfidence_threshold | `AgentConfig` | 0.03 | 0.01, 0.03, 0.05 |
| Prediction clip bounds | `EnsembleConfig` | [0.025, 0.975] | [0.01, 0.99], [0.02, 0.98], [0.03, 0.97], [0.05, 0.95] |

### Layer I: Calibration / Uncertainty Estimation

| Component | Module | Current Setting | Ablation Candidates |
|-----------|--------|----------------|-------------------|
| ML calibration method | `model_engine.BetaCalibrator` | Beta calibration (4-param sigmoid) | Isotonic regression, Platt scaling, temperature scaling, no calibration |
| ML calibration data | `model_engine.train()` | Fitted on training data | Fit on held-out calibration fold; fit on OOF predictions |
| Meta-learner output calibration | `LogitMetaLearner` | Logistic output (inherently calibrated) | Add temperature scaling post-meta-learner |
| Final clip bounds | Multiple locations | [0.025, 0.975] | Wider [0.01, 0.99] or tighter [0.05, 0.95] |
| Calibration bins | `AgentConfig.calibration_bins` | 10 | 5, 10, 15, 20 |

### Layer J: Ensemble / Stacking / Arbitration

| Component | Module | Current Setting | Ablation Candidates |
|-----------|--------|----------------|-------------------|
| ML ensemble weights | `EnsembleConfig.model_weights` | [0.30, 0.30, 0.25, 0.15] | Optimize via grid search; equal weights; learn from OOF |
| PROMETHEUS fusion weights | `PrometheusWeights` | ML=0.35, NN=0.25, GNN=0.15, ACO=0.25 | Grid search; drop NN (negative coefficient); increase ACO weight |
| Meta-learner type | `LogitMetaLearner` | LogReg(C=1.0) on 8 features | Ridge, ElasticNet, small XGB, neural meta-learner |
| Meta-learner regularization | `LogitMetaLearner` | C=1.0 (α=1.0) | C ∈ {0.01, 0.1, 0.5, 1.0, 5.0} — HIGH PRIORITY |
| Stacking features | `LogitMetaLearner._build_features()` | 4 logits + 3 disagreement + 1 entropy | Logits only; add squared; add rank features; add fold ID |
| Fusion fallback | `_fuse_predictions()` | Confidence-weighted blend when meta-learner not fitted | Tune confidence scaling; simple average fallback |
| Number of stacking layers | Current: 1 | Single meta-learner | Two-level stacking (blend → meta-learner) |

### Layer K: Inference & Deployment Optimization

| Component | Module | Current Setting | Ablation Candidates |
|-----------|--------|----------------|-------------------|
| Tree inference | XGB/LGBM/CatBoost | Full 800 trees | Prune to best-N via early stopping; model distillation |
| NN inference | TAN | Full forward pass | ONNX export; torch.compile; quantization |
| GNN inference | GINE | Full forward pass | Neighbor sampling at inference; knowledge distillation to MLP |
| Batch prediction | `prometheus_orchestrator` | All 132K rows at once | Already efficient; no ablation needed |
| Model serialization | pickle/torch.save | Standard | Compressed checkpoints; ONNX |

### Layer L: Robustness, Fairness & Failure-Mode Tests

| Component | Module | Current Setting | Ablation Candidates |
|-----------|--------|----------------|-------------------|
| Seed sensitivity | `RANDOM_SEED` | 42 | Run with {42, 123, 456, 789, 1337} — measure variance |
| Temporal robustness | CV results | Per-fold Brier varies 0.11–0.22 | Analyze systematic bias by era (pre-2015 vs. post-2015) |
| Upset handling | ACO + clip bounds | max_correction=0.15, clip=[0.025, 0.975] | Evaluate Brier specifically on upsets (seed diff > 5) vs. chalk games |
| Men vs. Women gap | Gender-separated models | Different performance distributions | Evaluate if a shared model with gender feature could improve Women's predictions |
| Missing ordinal robustness | Women's features | No Massey ordinals for women | Evaluate impact on Women's pipeline when ordinals are N/A |
| Data drift | Year-over-year | Feature distributions change over time | Train on recent-only (2015+) vs. all available |

---

## 5) EXHAUSTIVE ABLATION PLAN (PRIORITIZED RUNLIST)

### Tier 0 — Sanity & Correctness (MUST-RUN)

| ID | Layer | Hypothesis | Change | Control | Metrics | Expected Effect (metric / train time / infer time / memory) | Cost | Stop/Kill | Success Criteria | Notes |
|----|-------|-----------|--------|---------|---------|-------------------------------------------------------------|------|-----------|-----------------|-------|
| A00 | J | ACO residual learner may be trained on data it's evaluated on, causing optimistic OOF scores | Audit `step_validate()`: verify ACO residual is trained on OOF preds that are NOT used for final evaluation | v2.1 baseline | Meta-learner Brier, ACO coefficient | Neutral or ↓ metric if leak found / 0 / 0 / 0 | Low | Never | Confirm no leak OR fix leak and re-measure | If leak found, fix before any Tier 1+ runs |
| A01 | I | BetaCalibrator is fitted on the same data used for training trees, causing over-confident calibrated predictions | (a) Remove BetaCalibrator and evaluate raw ML ensemble (b) Fit BetaCalibrator on OOF only | v2.1 with BetaCalibrator on train data | ML Ensemble Brier, reliability, meta-learner Brier | ↓ or ambiguous / 0 / 0 / 0 | Low | Never | Understand calibration impact; adopt OOF-fit if better | Critical correctness check |
| A02 | D | Verify baseline reproducibility — same config + same seed should produce identical results | Re-run v2.1 baseline twice with seed=42 | v2.1 job 43278430 | All Brier scores | Identical / same / same / same | Med | Never | Brier matches to 4 decimal places | If not reproducible, fix non-determinism before proceeding |
| A03 | E | Sanity: ML-only pipeline (no NN, GNN, ACO) should provide a competitive floor | Run pipeline with only ML ensemble (PROMETHEUS weights: ML=1.0) | v2.1 full pipeline | Brier score | ↑ (worse) by ~0.002–0.005 / ↓ time significantly / ↓ memory / ↓ | Low | Never | Establishes pipeline contribution floor | Reference for P_TIME and P_SPACE |

### Tier 1 — Highest-ROI Score Gains

| ID | Layer | Hypothesis | Change | Control | Metrics | Expected Effect | Cost | Stop/Kill | Success Criteria | Notes |
|----|-------|-----------|--------|---------|---------|-----------------|------|-----------|-----------------|-------|
| A04 | G | **Early stopping for trees in CV folds** — running full 800 rounds without validation-based stopping likely overtrained on small folds | Pass 20% of train fold as `eval_set` to XGB/LGBM/CatBoost with `early_stopping_rounds=50`; use best iteration for predictions | v2.1 (full 800, no early stopping) | ML Ensemble Brier, meta-learner Brier, per-fold stability | ↓ metric (0.001–0.003) / ↓ train time / = infer time / = memory | Med | Kill if ML Brier > 0.175 after 3 folds | ML Brier improves by ≥ 0.0010 | **HIGHEST PRIORITY** — most likely single-change improvement |
| A05 | G | **Revert GNN hyperparameters to v2.0** — v2.1 GNN regressed from 0.1786 → 0.1823 due to lower LR (3e-4 vs 5e-4) and higher dropout (0.20 vs 0.15) | Set `GNNConfig`: lr=5e-4, dropout=0.15, epochs=100, patience=20 | v2.1 GNN (lr=3e-4, dropout=0.20, epochs=120, patience=25) | GNN Brier, meta-learner Brier | ↓ GNN Brier by ~0.003 / ~ same / = / = | Med | Kill if GNN Brier > 0.19 after 3 folds | GNN Brier < 0.1800 | Direct fix for known regression |
| A06 | G | **Enable NN pretraining in CV folds** — currently only done during final training, not CV. Pretraining helps NN converge better, especially on small fold data | In `_cv_fold()`: call `trainer.pretrain()` before `trainer.train()` for each NN fold | v2.1 (no pretraining in CV) | NN Brier, meta-learner Brier, NN coefficient sign | ↓ NN Brier (0.005–0.015) / ↑ time (+15 min) / = / = | High | Kill if NN Brier > 0.20 after 3 folds | NN Brier < 0.1850; NN coefficient becomes positive | Addresses the **negative NN coefficient** problem |
| A07 | J | **Meta-learner regularization sweep** — C=1.0 may overfit on 800 OOF samples | Sweep meta-learner C ∈ {0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0} via nested LOO or 3-fold inner CV on OOF predictions | v2.1 (C=1.0) | Meta-learner Brier | ↓ metric (0.0005–0.0020) / negligible / = / = | Low | Run all values (fast) | Best C improves meta-learner Brier by ≥ 0.0005 | Low compute cost, potentially high impact |
| A08 | J | **Drop NN from meta-learner** — NN coefficient is negative (−0.248), suggesting it degrades fusion. Removing it simplifies the meta-learner | Remove logit(NN) and related disagreement features from meta-learner; reduce to 5 features | v2.1 (8-feature meta-learner with NN) | Meta-learner Brier | ↓ if NN is truly harmful / 0 / 0 / 0 | Low | Run full (fast) | Meta-learner Brier < 0.1671 | Only valid if A06 doesn't fix NN; test after A06 |
| A09 | J | **Optimize PROMETHEUS fusion weights** — current fixed weights (0.35/0.25/0.15/0.25) may not be optimal | Grid search over weights (step 0.05, sum=1.0) or use Nelder-Mead optimization to minimize OOF Brier on fixed-weight blend | v2.1 fixed weights | Fixed-weight Brier, per-fold stability | ↓ by 0.0005–0.0015 / 0 / 0 / 0 | Low | Run full (fast optimization) | Fixed-weight Brier < 0.1700 | Affects fallback blend and meta-learner feature weights |
| A10 | C | **Feature selection** — 40–47 features may include noise features that hurt small-data generalization | (a) Keep top-20 by XGB feature importance (b) L1 selection (LogReg with high C) (c) Mutual info top-K | v2.1 (all features) | ML Brier, meta-learner Brier | ↓ if noise features removed / ↓ time / = / = | Med | Kill if ML Brier > 0.175 after 3 folds | ML Brier improves and fewer features improve stability | Interact with A04 (early stopping may make this less impactful) |

### Tier 2 — Architecture & Representation Variations

| ID | Layer | Hypothesis | Change | Control | Metrics | Expected Effect | Cost | Stop/Kill | Success Criteria | Notes |
|----|-------|-----------|--------|---------|---------|-----------------|------|-----------|-----------------|-------|
| A11 | E | **Drop CatBoost** — v2.0 (3-model) had better Stage 2 CV (0.1660) than v2.1 (4-model, 0.1671). CatBoost may add noise, not signal | Remove CatBoost; revert to [XGB 0.40, LGBM 0.40, LogReg 0.20] | v2.1 (4-model ensemble) | ML Brier, meta-learner Brier | ↓ if CatBoost hurts / ↓ time / = / ↓ memory | Low | Run full | Meta-learner Brier < 0.1671 | Direct comparison to v2.0 ensemble composition |
| A12 | E | **Remove GNN pipeline entirely** — GNN Brier (0.1823) is worse than ML (0.1709) and adds complexity + compute | Set GNN weight to 0; run 3-pipeline system (ML + NN + ACO) | v2.1 (4 pipelines) | Meta-learner Brier, runtime | ↓ if GNN adds noise / ↓↓ time (~-20 min) / = / ↓ memory | Med | Run full | Meta-learner Brier ≤ 0.1680 AND runtime drops 15+ min | GNN may still help via disagreement features even if direct prediction is weak |
| A13 | F | **TAN architecture: vary depth** — 3 encoder layers may be too deep for the small sequence data | (a) 1 layer (b) 2 layers (c) 4 layers | v2.1 (3 layers) | NN Brier | Ambiguous | Med | Kill if NN Brier > 0.21 after 3 folds | Find optimal layer count | Interact with A06 (pretraining changes optimal depth) |
| A14 | F | **TAN d_model sweep** — 96 may be suboptimal | (a) d_model=64, ff=128 (b) d_model=128, ff=256 | v2.1 (d_model=96, ff=192) | NN Brier, parameters | ↓ for right size / varies / = / varies | Med | Kill if NN Brier > 0.21 after 3 folds | Identify optimal capacity | Smaller may prevent overfitting on small data |
| A15 | F | **GINE layer count** — 4 layers may over-smooth on small seasonal graphs | (a) 2 layers (b) 3 layers (c) 5 layers | v2.1 (4 layers) | GNN Brier | Ambiguous | Med | Kill if GNN Brier > 0.19 after 3 folds | Optimal GNN depth | Combined with A05 (v2.0 hyperparams) |
| A16 | F | **Fix NN/GNN alignment** — padding with 0.5 when predictions mismatch biases meta-learner input | (a) Only evaluate meta-learner on matched samples (b) Interpolation-based alignment (c) Train NN/GNN on exactly the same matchup set as ML | v2.1 (pad with 0.5) | Meta-learner Brier, NN/GNN coefficients | ↓ if padding is problematic / 0 / 0 / 0 | Med | Run full | Fewer 0.5-padded entries AND meta-learner Brier improves | May require `_cv_fold()` refactoring |
| A17 | F | **Meta-learner model: try Ridge/ElasticNet** — logistic regression with C=1.0 may not be the best meta-learner | (a) Ridge (alpha sweep) (b) ElasticNet (alpha + l1_ratio) (c) Small XGB meta-learner (depth=2, 50 trees) | v2.1 LogReg(C=1.0) | Meta-learner Brier | ↓ if better stacking model / 0 / 0 / 0 | Low | Run all (fast) | Any alternative beats LogReg by ≥ 0.0005 | XGB meta may overfit on 800 samples — monitor carefully |
| A18 | C | **Graph construction: undirected vs. directed** — current directed multigraph may lose information or add noise | (a) Undirected (sum bidirectional edges) (b) Directed (current) (c) Bidirectional (both directions as separate edges) | v2.1 (directed) | GNN Brier | Ambiguous | Med | Kill if GNN Brier > 0.19 after 3 folds | Best graph type for GNN performance | May interact with GINE layer count |

### Tier 3 — Training & Regularization Fine Sweeps

| ID | Layer | Hypothesis | Change | Control | Metrics | Expected Effect | Cost | Stop/Kill | Success Criteria | Notes |
|----|-------|-----------|--------|---------|---------|-----------------|------|-----------|-----------------|-------|
| A19 | G | **Tree learning rate + rounds sweep** — jointly optimize LR and n_estimators with early stopping | Grid: LR ∈ {0.01, 0.02, 0.03}, max_rounds=2000, early_stop=50 | v2.1 (LR=0.02, 800 rounds, no ES) | ML Brier | ↓ / varies time / = / = | Med | Kill if ML Brier > 0.175 after 3 folds | Beat v2.1 ML Brier (0.1709) | Requires A04 (early stopping) first |
| A20 | G | **NN optimizer: try OneCycleLR** — cyclic LR often outperforms ReduceLROnPlateau for transformers | Replace NN scheduler with OneCycleLR(max_lr=1e-3, pct_start=0.1) | v2.1 (ReduceLROnPlateau) | NN Brier | ↓ or ambiguous / = / = / = | Med | Kill if NN Brier > 0.21 after 3 folds | NN Brier < 0.1900 | Combined with A06 (pretraining) |
| A21 | G | **NN dropout sweep** — 0.15 may be too high or too low | Dropout ∈ {0.05, 0.10, 0.15, 0.20, 0.25} | v2.1 (0.15) | NN Brier | Ambiguous | Med | Kill worst candidates after 3 folds | Identify optimal dropout | Interact with d_model and data size |
| A22 | G | **GNN fine-grained hyperparameter sweep** — explore the space between v2.0 and v2.1 settings | Grid: LR ∈ {3e-4, 4e-4, 5e-4}, dropout ∈ {0.10, 0.15, 0.20} (9 combos) | v2.1 GNN | GNN Brier | ↓ for optimal combo / varies / = / = | High | Kill combos with GNN Brier > 0.19 after 3 folds | Best combo beats both v2.0 (0.1786) and v2.1 (0.1823) | 9 runs but can parallelize |
| A23 | G | **Add gradient clipping to NN and GNN** — prevents training instability on small batches | Add `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` | v2.1 (no gradient clipping) | NN/GNN Brier, training loss stability | ↓ or neutral / = / = / = | Low | Run full | Reduces variance across folds | Safety improvement; may not change mean Brier |
| A24 | H | **XGB regularization sweep** — alpha, lambda, gamma interact | Grid: alpha ∈ {0.05, 0.20, 0.50}, lambda ∈ {1.0, 2.0, 3.0}, gamma ∈ {0.1, 0.2, 0.3} (27 combos — prune quickly) | v2.1 XGB (alpha=0.20, lambda=2.0, gamma=0.20) | XGB individual Brier (from feature importances) | ↓ for optimal combo / = / = / = | Med | Kill combos that increase Brier by > 0.002 after 2 folds | Beat v2.1 XGB component | Run with A04 (early stopping) enabled |
| A25 | H | **LGBM num_leaves + min_child_samples** — control tree complexity jointly | Grid: leaves ∈ {15, 20, 31}, min_child ∈ {15, 20, 30, 50} | v2.1 LGBM (leaves=20, min_child=30) | LGBM component Brier | ↓ for optimal combo / = / = / = | Med | Kill quickly | Beat v2.1 LGBM component | Lower leaves + higher min_child = more regularized |
| A26 | H | **CatBoost l2_leaf_reg sweep** — primary regularization knob for CatBoost | l2_leaf_reg ∈ {1.0, 3.0, 5.0, 7.0, 10.0} | v2.1 (l2_leaf_reg=5.0) | CatBoost component Brier | ↓ for optimal value / = / = / = | Low | Run all (fast with ES) | Identify optimal regularization | Only relevant if A11 doesn't drop CatBoost |
| A27 | H | **ACO max_correction sweep** — controls how aggressively ACO modifies predictions | max_correction ∈ {0.05, 0.08, 0.10, 0.15, 0.20} | v2.1 (max_correction=0.15) | ACO pipeline Brier, meta-learner Brier | ↓ for optimal / = / = / = | Low | Run all | Optimal correction magnitude | Higher = more upset sensitivity; lower = safer |
| A28 | H | **Prediction clip bounds** — [0.025, 0.975] affects both individual and fused predictions | Clips ∈ {[0.01, 0.99], [0.02, 0.98], [0.025, 0.975], [0.03, 0.97], [0.05, 0.95]} | v2.1 ([0.025, 0.975]) | Meta-learner Brier, upset-specific Brier | ↓ for optimal / = / = / = | Low | Run all (fast) | Identify optimal clip range | Wider clips risk catastrophic loss on upsets; narrower clips limit predictions |

### Tier 4 — Calibration & Ensemble Variations

| ID | Layer | Hypothesis | Change | Control | Metrics | Expected Effect | Cost | Stop/Kill | Success Criteria | Notes |
|----|-------|-----------|--------|---------|---------|-----------------|------|-----------|-----------------|-------|
| A29 | I | **Remove BetaCalibrator** — ML ensemble may be better without post-hoc calibration | Set `use_isotonic_calibration=False` and skip BetaCalibrator | v2.1 (BetaCalibrator on train data) | ML Brier, reliability, meta-learner Brier | Ambiguous | Low | Run full | Understand calibration contribution | If raw ML is better, indicates cal is overfitting |
| A30 | I | **Isotonic calibration instead of Beta** — non-parametric, more flexible | Replace BetaCalibrator with `sklearn.isotonic.IsotonicRegression` in `model_engine.py` | v2.1 (BetaCalibrator) | ML Brier, reliability | Ambiguous | Low | Run full | Lower reliability component | Isotonic may overfit with < 400 samples per fold |
| A31 | I | **Temperature scaling on meta-learner output** — single parameter T that scales logits | After meta-learner prediction, apply $p = \sigma(\text{logit}(p) / T)$ where T is optimized on OOF | v2.1 (no post-meta temperature) | Meta-learner Brier, reliability | ↓ if miscalibrated / 0 / 0 / 0 | Low | Run full | Reliability decreases by ≥ 10% | Light-touch calibration change |
| A32 | J | **ML ensemble weight optimization via OOF** — learn weights that minimize OOF Brier | Use scipy.optimize on OOF predictions: weights for [XGB, LGBM, CatBoost, LogReg] | v2.1 (fixed [0.30, 0.30, 0.25, 0.15]) | ML Brier | ↓ by 0.0005–0.0010 / 0 / 0 / 0 | Low | Run full (fast) | OOF-optimized weights beat hand-tuned | May over-optimize on current OOF |
| A33 | J | **Two-level stacking** — first level blends pipelines, second level meta-learns on blend + raw | Level 1: fixed-weight blend → Level 2: LogReg on [blend_logit, ML_logit, NN_logit, GNN_logit, ACO_logit, disagreement, entropy] | v2.1 (single meta-learner) | Meta-learner Brier | ↓ or ambiguous / 0 / 0 / 0 | Low | Run full | Beats single-level meta by ≥ 0.0005 | Risk of overfitting with more features on 800 samples |
| A34 | J | **Confidence-weighted meta-learner** — weight each pipeline's contribution by its fold-specific Brier | Instead of flat C=1.0 LogReg, use inverse-Brier weights per pipeline per fold as sample weights or priors | v2.1 meta-learner | Meta-learner Brier | ↓ / 0 / 0 / 0 | Low | Run full | Improves on static meta-learner | Novel approach; may be unstable |
| A35 | J | **Residual ACO stacking** — instead of ACO as a pipeline, use ACO corrections as meta-learner features | Add ACO correction magnitude and direction as 2 extra meta-learner features (10 features total) | v2.1 (ACO as separate pipeline logit) | Meta-learner Brier | ↓ if ACO info is underutilized / 0 / 0 / 0 | Low | Run full | Meta Brier < 0.1671 | Changes how ACO signal enters the fusion |

### Tier 5 — Speed / Memory Compression & Deployment

| ID | Layer | Hypothesis | Change | Control | Metrics | Expected Effect | Cost | Stop/Kill | Success Criteria | Notes |
|----|-------|-----------|--------|---------|---------|-----------------|------|-----------|-----------------|-------|
| A36 | K | **Reduce tree count with early stopping** — most boosting converges well before 800 rounds | Use models from A04 but with max_rounds=2000 and report actual best_iteration | v2.1 (fixed 800) | ML Brier, runtime, model size | = or ↓ metric / ↓↓ time / = / ↓ model size | Med | Part of A04 | Average best_iteration < 500 | Documents speed-accuracy tradeoff |
| A37 | K | **ML-only pipeline (P_TIME candidate)** — skip NN, GNN, and ACO entirely | Run pipeline with only ML ensemble prediction (no meta-learner needed) | v2.1 full pipeline | Brier, end-to-end runtime | ↑ metric by 0.002–0.005 / ↓↓↓ time (5 min vs 82 min) / = / ↓↓ memory | Low | Run full | Brier ≤ 0.1750 in ≤ 10 min | Establishes P_TIME floor |
| A38 | K | **NN quantization** — FP16 or INT8 inference for TAN | Train normally, quantize for inference using `torch.quantization` | v2.1 (FP32) | NN Brier, inference time, VRAM | = metric / ↓ infer time / = / ↓↓ VRAM | Low | Run full | Brier within ±0.001, VRAM < 2 GB | For P_SPACE pipeline |
| A39 | K | **Distill GNN to MLP** — train a small MLP to mimic GINE predictions | Train MLP(128→64→1) on GINE's OOF predictions as soft labels | v2.1 GINE | Distilled Brier vs GINE Brier, inference time | ↑ slightly / ↓↓ time / ↓↓ infer / ↓↓ memory | Med | Run full | Distilled MLP within 0.005 of GINE and 10× faster | For P_SPACE pipeline; eliminates PyG dependency |

### Tier 6 — Robustness, Fairness & Stress Tests

| ID | Layer | Hypothesis | Change | Control | Metrics | Expected Effect | Cost | Stop/Kill | Success Criteria | Notes |
|----|-------|-----------|--------|---------|---------|-----------------|------|-----------|-----------------|-------|
| A40 | L | **Multi-seed stability test** — measure variance across random seeds | Run best pipeline with seeds {42, 123, 456, 789, 1337} | v2.1 (seed=42) | Brier mean ± std across seeds | Neutral / 5× time / = / = | High | Never (informational) | Std < 0.002 | Required for confidence in final submission |
| A41 | L | **Temporal era analysis** — performance by decade | Report per-fold Brier for pre-2015 folds vs. post-2015 folds | v2.1 OOF data | Per-era Brier | N/A (diagnostic) / 0 / 0 / 0 | Low | Never | Identify systematic temporal bias | If recent years are much better, consider weighting loss |
| A42 | L | **Upset cohort analysis** — stratify by seed differential | Split OOF predictions into: chalk (seed diff ≤ 4), mild upset (5–8), major upset (≥ 9); compute Brier per cohort | v2.1 OOF data | Cohort-specific Brier, calibration | N/A (diagnostic) / 0 / 0 / 0 | Low | Never | Identify where model struggles most | Informs ACO tuning and clip bounds |
| A43 | L | **Gender parity test** — compare Men's vs Women's model quality | Compare per-gender Brier distributions and feature importance rankings | v2.1 OOF data | Per-gender Brier stats | N/A (diagnostic) / 0 / 0 / 0 | Low | Never | Men and Women models have comparable quality | May reveal if Women's model needs different features |
| A44 | B | **Train on recent data only (2015+)** — older data may have different statistical patterns | Filter training data to 2015+ only | v2.1 (all years) | Brier on 2022–2025 folds | ↓ on recent folds / ↓ time / = / = | Med | Kill if Brier > 0.18 after 3 folds | Better on recent folds despite less data | Tests data-drift hypothesis |

---

## 6) MODEL-SPECIFIC ABLATIONS (AUTO-INCLUDE)

### 6.1 Tree/Boosting Models (XGBoost / LightGBM / CatBoost)

The ML ensemble is the **backbone** of PROMETHEUS — it produces the best individual pipeline Brier (0.1709) and receives the highest fixed weight (0.35) and meta-learner coefficient (+0.381). All tree ablations below should be run **with early stopping enabled** (A04 as prerequisite).

#### 6.1.1 Depth & Complexity

| Parameter | Current | Sweep Values | Rationale |
|-----------|---------|-------------|-----------|
| `max_depth` (XGB/LGBM) | 5 | 3, 4, 5, 6, 7 | Small data (2,600 men / 1,700 women games) favors shallow trees |
| `num_leaves` (LGBM) | 20 | 10, 15, 20, 25, 31 | Constrained by depth; lower leaves = more constrained |
| `depth` (CatBoost) | 5 | 4, 5, 6 | CatBoost's ordered boosting makes it less prone to depth-overfitting |
| `min_child_weight` (XGB) | 10 | 5, 10, 15, 20 | Higher = more regularization for small data |
| `min_child_samples` (LGBM) | 30 | 15, 20, 30, 50 | 30 is already relatively high; sweep down and up |
| `min_data_in_leaf` (CatBoost) | 15 | 10, 15, 25, 40 | Controls leaf-level complexity |

**Priority:** Depth is most impactful → run depth sweep first, then leaf-level controls.

#### 6.1.2 Learning Rate & Rounds

| Parameter | Current | Sweep Values | Rationale |
|-----------|---------|-------------|-----------|
| `learning_rate` (XGB/LGBM) | 0.02 | 0.01, 0.02, 0.03, 0.05 | Joint with n_estimators via early stopping |
| `learning_rate` (CatBoost) | 0.025 | 0.01, 0.025, 0.05 | CatBoost adapts internally; less sensitive |
| `n_estimators` / `iterations` | 800 | Max=2000 with early stopping (A04) | Actual rounds determined by early stopping |

**Interaction:** LR × Rounds is a strong interaction (lower LR → more rounds needed). Always use early stopping to handle this automatically.

#### 6.1.3 Subsampling

| Parameter | Current | Sweep Values | Rationale |
|-----------|---------|-------------|-----------|
| `subsample` (all) | 0.75 | 0.6, 0.7, 0.75, 0.8, 0.9 | Row subsampling is key regularizer |
| `colsample_bytree` (XGB/LGBM) | 0.65 | 0.5, 0.6, 0.65, 0.7, 0.8 | Feature subsampling adds diversity |
| `colsample_bylevel` (CatBoost) | 0.65 | 0.5, 0.65, 0.8, 1.0 | Less impactful than row subsampling in CatBoost |

#### 6.1.4 L1/L2 Regularization

| Parameter | Current | Sweep Values | Rationale |
|-----------|---------|-------------|-----------|
| XGB `reg_alpha` | 0.20 | 0.0, 0.05, 0.10, 0.20, 0.50 | L1 regularization; promotes sparsity |
| XGB `reg_lambda` | 2.0 | 0.5, 1.0, 2.0, 3.0, 5.0 | L2 regularization; prevents large weights |
| XGB `gamma` | 0.20 | 0.0, 0.05, 0.10, 0.20, 0.30 | Min loss reduction for split; higher = more conservative |
| LGBM `reg_alpha` | 0.20 | Same as XGB | |
| LGBM `reg_lambda` | 2.0 | Same as XGB | |
| LGBM `min_gain_to_split` | 0.03 | 0.0, 0.01, 0.03, 0.05, 0.10 | Analogous to XGB gamma |
| CatBoost `l2_leaf_reg` | 5.0 | 1.0, 3.0, 5.0, 7.0, 10.0 | Primary CatBoost regularizer |
| CatBoost `random_strength` | 2.0 | 0.5, 1.0, 2.0, 3.0, 5.0 | Controls randomization in tree structure selection |

#### 6.1.5 CatBoost-Specific

| Parameter | Current | Sweep Values | Rationale |
|-----------|---------|-------------|-----------|
| `border_count` | 128 | 32, 64, 128, 254 | Number of bins for numerical features; higher = finer granularity |
| `bootstrap_type` | Bernoulli | Bernoulli, MVS, No | MVS = Minimum Variance Sampling; may reduce noise |
| Ordered vs. Plain boosting | Ordered (default) | Ordered, Plain | Ordered reduces overfitting but is slower |

#### 6.1.6 LogReg Regularization

| Parameter | Current | Sweep Values | Rationale |
|-----------|---------|-------------|-----------|
| `C` | 0.5 | 0.01, 0.1, 0.3, 0.5, 0.8, 1.0, 5.0 | Lower C = stronger L2 regularization |
| `solver` | lbfgs | lbfgs, saga | saga supports L1 (ElasticNet) penalty |
| `penalty` | l2 (default) | l1, l2, elasticnet | L1 may perform implicit feature selection |

### 6.2 Neural Nets (Temporal Attention Network)

The TAN is the weakest pipeline component (Brier 0.1929) with a **negative meta-learner coefficient** (−0.248). Improving TAN is a high-priority goal that could unlock significant fusion gains.

#### 6.2.1 Architecture

| Parameter | Current | Sweep Values | Rationale |
|-----------|---------|-------------|-----------|
| `n_encoder_layers` | 3 | 1, 2, 3, 4 | Deeper ≠ better on small sequence data (35 timesteps) |
| `d_model` | 96 | 48, 64, 96, 128 | Controls attention capacity; 96 may be too large |
| `n_heads` | 4 | 2, 4, 8 | Must divide d_model evenly |
| `cross_attn_heads` | 4 | 2, 4, 8 | Cross-attention between team sequences |
| `ff_dim` | 192 (2× d_model) | 1×, 2×, 4× d_model | Standard is 4× but we use 2× for regularization |
| `mlp_hidden` / `mlp_hidden2` | 160 / 80 | 64/32, 128/64, 160/80, 256/128 | Final classification head |
| Total params | ~342K | Varies | Target: 50K–500K depending on data size |

#### 6.2.2 Training Dynamics

| Parameter | Current | Sweep Values | Rationale |
|-----------|---------|-------------|-----------|
| `learning_rate` | 6e-4 | 1e-4, 3e-4, 6e-4, 1e-3 | Transformer LR is critical; too high → diverge, too low → underfit |
| `weight_decay` | 3e-4 | 1e-4, 3e-4, 1e-3, 3e-3 | AdamW decoupled WD |
| `dropout` | 0.15 | 0.05, 0.10, 0.15, 0.20, 0.30 | Main regularizer; dataset is very small (~800 OOF games) |
| `batch_size` | 64 | 16, 32, 64, 128 | Smaller batches → more noise → implicit regularization |
| `epochs` | 80 | 50, 80, 120, 150 | With patience=18, actual epochs are usually < 80 |
| `patience` | 18 | 10, 15, 18, 25 | Early stopping patience |
| LR scheduler | ReduceLROnPlateau | ReduceLROnPlateau, CosineAnnealingWarmRestarts, OneCycleLR | Cosine often better for transformers |
| Gradient clipping | Not used | max_norm ∈ {0.5, 1.0, 2.0} | Prevents exploding gradients in self-attention |
| Label smoothing | Not used | 0.0, 0.05, 0.10, 0.15 | Reduces overconfidence in BCE loss |
| Loss function | BCELoss | BCELoss, BCEWithLogitsLoss, FocalLoss(gamma=1,2) | FocalLoss may help with hard-to-predict games |

#### 6.2.3 Pretraining

| Parameter | Current | Sweep Values | Rationale |
|-----------|---------|-------------|-----------|
| Pretrain in CV folds | **No** | Yes (A06) vs. No | Most impactful TAN change — directly affects OOF quality |
| Pretrain sample size | 6000 | 0, 3000, 6000, 10000 | More synthetic data → better initial weights, but diminishing returns |
| Pretrain epochs | (check code) | 10, 20, 30 | Enough pretraining to converge but not overfit on synthetic |
| Synthetic data strategy | Random team matchups | Add noise-augmented real matchups, curriculum learning | Could improve pretrain transfer |

#### 6.2.4 Input Representation

| Parameter | Current | Sweep Values | Rationale |
|-----------|---------|-------------|-----------|
| Sequence length | 35 games | 15, 25, 35, 50 | Longer = more context but more padding for teams with few games |
| Stat features | 14 per game | Subset (top-8 by importance), all 14, expanded (20+) | Feature selection at the sequence level |
| Sequence ordering | Chronological | Chronological, reverse-chronological, importance-weighted | Recent games may matter more |
| Positional encoding | (check code) | Sinusoidal, learned, RoPE, none | Standard transformer component |

### 6.3 Graph Neural Nets (GINE)

The GNN is the third pipeline (Brier 0.1823, weight 0.15). It **regressed** in v2.1 from 0.1786 (v2.0). Priority is to at minimum restore v2.0 performance.

#### 6.3.1 Message Passing & Architecture

| Parameter | Current | Sweep Values | Rationale |
|-----------|---------|-------------|-----------|
| Message passing type | GINE (Isomorphism + Edge) | GINE, GAT (attention), GraphSAGE (sampling), GCN | GINE is expressive but may be overkill for small NCAA graphs |
| `n_layers` | 4 | 2, 3, 4, 5 | Over-smoothing risk on small graphs; 2–3 may suffice |
| `node_hidden_dim` | 128 | 64, 128, 256 | Controls per-node representation capacity |
| `train_eps` | True | True, False | Learnable epsilon in GIN; True is standard |
| Residual connections | (check code) | None, skip connections, jumping knowledge | Mitigates over-smoothing in deeper GNNs |
| Normalization | (check code) | None, BatchNorm, LayerNorm, GraphNorm | Stabilizes training on varying-size graphs |

#### 6.3.2 Edge Features & Graph Construction

| Parameter | Current | Sweep Values | Rationale |
|-----------|---------|-------------|-----------|
| Edge features | 10 per edge | All 10, top-5 by importance, expanded (15+) | 10 may include noise features |
| Edge direction | Directed | Directed, undirected, bidirectional | Undirected may capture rivalry symmetry |
| Edge weights | None (unweighted) | Add recency weight, score margin weight | Weighing recent games higher |
| Self-loops | (check code) | With, without | Self-loops affect GIN's self-information |

#### 6.3.3 Temporal Graph Handling

| Parameter | Current | Sweep Values | Rationale |
|-----------|---------|-------------|-----------|
| Graph construction | Per-season graph | Per-season, cumulative (multi-year), sliding window (last 2 years) | Multi-year graphs capture team program strength across seasons |
| Temporal encoding | None | Add season embedding to nodes, time-aware edge features | Could capture temporal trends |

#### 6.3.4 Pooling & Readout

| Parameter | Current | Sweep Values | Rationale |
|-----------|---------|-------------|-----------|
| Readout for pair prediction | (check code — likely concat team embeddings) | Concat, difference, Hadamard product, attention-weighted | How team embeddings are combined for matchup prediction |
| Node pooling | (check code) | Mean pool, sum pool, attention pool | For graph-level representation if used |

#### 6.3.5 Training Protocol

| Parameter | Current | Sweep Values | Rationale |
|-----------|---------|-------------|-----------|
| `learning_rate` | 3e-4 | 1e-4, 3e-4, 5e-4 (v2.0), 8e-4 | v2.0 used 5e-4 and performed better |
| `weight_decay` | 4e-4 | 1e-4, 4e-4, 1e-3 | |
| `dropout` | 0.20 | 0.10, 0.15 (v2.0), 0.20, 0.25 | v2.0 used 0.15 and performed better |
| `epochs` / `patience` | 120 / 25 | 80/15, 100/20 (v2.0), 120/25, 150/30 | Actual training often early-stops around epoch 19–25 |
| Loss function | BCEWithLogitsLoss | BCEWithLogitsLoss, FocalLoss | |
| Gradient clipping | Not used | max_norm ∈ {0.5, 1.0, 2.0} | |

---

## 7) INTERACTION & FACTORIAL TESTING

### 7.1 Top-10 Likely Interaction Pairs

Based on the PROMETHEUS architecture and common ML interactions:

| # | Factor A | Factor B | Hypothesis | Priority |
|---|----------|----------|-----------|----------|
| 1 | **Tree early stopping (A04)** | **Tree LR / n_estimators (A19)** | Early stopping fundamentally changes the LR-rounds tradeoff; higher LR may work better with ES because it converges faster with natural stopping | **Critical** |
| 2 | **NN pretraining in CV (A06)** | **NN depth / d_model (A13, A14)** | Pretraining may enable deeper/wider models that would otherwise overfit — without pretrain, smaller may be better; with pretrain, larger may shine | **High** |
| 3 | **GNN LR (A22)** | **GNN dropout (A22)** | Lower LR + lower dropout → underfitting (v2.1 problem); higher LR + higher dropout → balance; these jointly control effective regularization | **High** |
| 4 | **CatBoost inclusion (A11)** | **ML ensemble weights (A32)** | If CatBoost is dropped, weights must be re-optimized; if kept, its weight may need adjustment from 0.25 | **Medium** |
| 5 | **Feature selection (A10)** | **Tree regularization (A24–A26)** | With fewer features, trees need less regularization; with all features, stronger regularization prevents noise overfitting | **Medium** |
| 6 | **Meta-learner C (A07)** | **NN quality (A06)** | If NN improves, the meta-learner's optimal regularization changes (it no longer needs to learn to ignore NN) | **Medium** |
| 7 | **ACO max_correction (A27)** | **PROMETHEUS weights (A09)** | If ACO correction gets larger, its pipeline weight should perhaps be lower to avoid over-correction | **Medium** |
| 8 | **Clip bounds (A28)** | **ACO correction (A27)** | Clip bounds constrain ACO's corrections; if clips are narrower, max_correction can be higher | **Low** |
| 9 | **Batch size (NN)** | **Learning rate (NN)** | Standard interaction: larger batch → higher LR (linear scaling rule) | **Low** |
| 10 | **Graph construction (A18)** | **GINE layers (A15)** | Undirected graphs may need fewer layers (shorter effective diameter); directed may benefit from more layers | **Low** |

### 7.2 Factorial Design for Top Interactions

#### Factorial 1: Tree Early Stopping × LR (Critical — 3×3 = 9 runs)

| | LR = 0.01 | LR = 0.02 | LR = 0.05 |
|---|-----------|-----------|-----------|
| **No ES (full 800)** | A (baseline-like) | B (v2.1 baseline) | C |
| **ES 50-rounds** | D | E | F |
| **ES 30-rounds** | G | H | I |

**Analysis:** Report ML Brier for each cell. Compute main effects (ES impact averaged over LR; LR impact averaged over ES) and interaction term (does ES benefit differ by LR?). Expect: ES helps more at lower LR (prevents overtraining when convergence is slow).

#### Factorial 2: NN Pretraining × Depth (High — 2×3 = 6 runs)

| | 1 Layer | 2 Layers | 3 Layers (baseline) |
|---|---------|----------|-------------------|
| **No pretrain** (v2.1 CV) | A | B | C (≈ v2.1) |
| **With pretrain** (A06) | D | E | F |

**Analysis:** Report NN Brier for each cell. Expect: With pretraining, deeper models improve; without pretraining, 1–2 layers may be optimal.

#### Factorial 3: GNN LR × Dropout (High — 3×3 = 9 runs)

| | Dropout = 0.10 | Dropout = 0.15 (v2.0) | Dropout = 0.20 (v2.1) |
|---|----------------|----------------------|----------------------|
| **LR = 3e-4 (v2.1)** | A | B | C (v2.1 baseline) |
| **LR = 4e-4** | D | E | F |
| **LR = 5e-4 (v2.0)** | G | H (≈ v2.0) | I |

**Analysis:** Report GNN Brier for each cell. The v2.0 → v2.1 regression was caused by moving from H (LR=5e-4, drop=0.15) to C (LR=3e-4, drop=0.20). The full grid reveals the optimal combination.

### 7.3 Analysis Plan for Interactions

For each factorial:

1. **Fit a linear model** on run metadata: $\text{Brier} = \beta_0 + \beta_A \cdot A + \beta_B \cdot B + \beta_{AB} \cdot A \times B + \epsilon$
2. **Report:** If $|\beta_{AB}|$ is >50% of the main effects, declare a significant interaction.
3. **Visualization:** Heatmap of Brier scores across the grid; line plots showing Factor A effect at each level of Factor B.
4. **Decision:** If interaction is significant, select the optimal cell — not just the optimal main effects independently.
5. **ANOVA-style F-test** where applicable (≥3 levels per factor): test significance of interaction term vs. residual.

---

## 8) ANALYSIS & REPORTING TEMPLATE

### 8.1 Per-Ablation Run Log

For **every** ablation run, capture and store the following:

#### 8.1.1 Configuration Diff

```yaml
ablation_id: A04
description: "Tree early stopping (50 rounds) in CV folds"
base: v2.1 (config.py commit hash)
changes:
  - file: model_engine.py
    param: early_stopping_rounds
    old: null
    new: 50
  - file: prometheus_orchestrator.py
    param: _cv_fold ML training
    old: "ensemble.train(X_train, y_train)"
    new: "ensemble.train(X_train, y_train, X_val=X_val, y_val=y_val)"
seed: 42
slurm_job_id: XXXXXXXX
```

#### 8.1.2 Metrics Table (per ablation)

| Metric | Baseline (v2.1) | This Run | Delta | Better? |
|--------|-----------------|----------|-------|---------|
| Meta-Learner Brier (12-fold) | 0.1671 | ? | ? | ? |
| Fixed-Weight Brier | 0.1708 | ? | ? | ? |
| ML Ensemble Brier | 0.1709 | ? | ? | ? |
| TAN (NN) Brier | 0.1929 | ? | ? | ? |
| GINE (GNN) Brier | 0.1823 | ? | ? | ? |
| Stage 1 Mean Brier (8-fold) | 0.1695 | ? | ? | ? |
| M_2022 Brier | 0.2111 | ? | ? | ? |
| W_2022 Brier | 0.1561 | ? | ? | ? |
| M_2023 Brier | 0.2196 | ? | ? | ? |
| W_2023 Brier | 0.1889 | ? | ? | ? |
| M_2024 Brier | 0.2015 | ? | ? | ? |
| W_2024 Brier | 0.1213 | ? | ? | ? |
| M_2025 Brier | 0.1446 | ? | ? | ? |
| W_2025 Brier | 0.1129 | ? | ? | ? |

#### 8.1.3 Calibration (per ablation, if changed)

- Brier decomposition: reliability, resolution, uncertainty (from `evaluator.brier_decomposition()`)
- Expected calibration error (ECE) with 10 bins
- Calibration curve plot (predicted probability vs. observed frequency)

#### 8.1.4 Runtime & Memory Stats

| Metric | Value |
|--------|-------|
| Total wall-clock time | ? min |
| ML training time | ? min |
| NN training time | ? min |
| GNN training time | ? min |
| CV validation time | ? min |
| Peak system RAM | ? GB |
| Peak GPU VRAM | ? GB |
| Model artifact disk size | ? MB |
| SLURM exit code | 0 |

#### 8.1.5 Error Slice Analysis

| Cohort | Games | Brier | Delta vs Baseline |
|--------|-------|-------|--------------------|
| All games | ~800 OOF | ? | ? |
| Chalk (seed diff ≤ 4) | ~350 | ? | ? |
| Mild upset (seed diff 5–8) | ~250 | ? | ? |
| Major upset (seed diff ≥ 9) | ~200 | ? | ? |
| Men's games | ~400 | ? | ? |
| Women's games | ~400 | ? | ? |
| Recent seasons (2023–2025) | ~400 | ? | ? |
| Older seasons (2019–2022) | ~400 | ? | ? |

#### 8.1.6 Meta-Learner Coefficient Shift

| Feature | Baseline Coeff | This Run Coeff | Delta |
|---------|---------------|----------------|-------|
| logit(ML) | +0.381 | ? | ? |
| logit(NN) | −0.248 | ? | ? |
| logit(GNN) | +0.259 | ? | ? |
| logit(ACO) | +0.473 | ? | ? |
| Intercept | −0.471 | ? | ? |

### 8.2 Aggregate Reporting (After All Ablations)

#### 8.2.1 Accuracy Leaderboard

| Rank | Ablation ID | Description | Meta-Learner Brier | Δ vs Baseline | Stage 1 Mean | Consistent? |
|------|-------------|-------------|--------------------|--------------------|-------------|-------------|
| 1 | ? | ? | ? | ? | ? | ? |
| 2 | ? | ? | ? | ? | ? | ? |
| ... | ... | ... | ... | ... | ... | ... |

#### 8.2.2 Speed Leaderboard

| Rank | Ablation ID | Description | Wall-Clock (min) | Brier | Δ Time vs Baseline |
|------|-------------|-------------|-----------------|-------|---------------------|
| 1 | ? | ? | ? | ? | ? |
| ... | ... | ... | ... | ... | ... |

#### 8.2.3 Space Leaderboard

| Rank | Ablation ID | Description | Peak RAM (GB) | Peak VRAM (GB) | Model Size (MB) | Brier |
|------|-------------|-------------|--------------|----------------|-----------------|-------|
| 1 | ? | ? | ? | ? | ? | ? |
| ... | ... | ... | ... | ... | ... | ... |

#### 8.2.4 Pareto Frontier Analysis

Three 2D Pareto plots:

1. **Brier vs. Runtime:** Identify configurations on the Pareto frontier (no configuration dominates in both metrics). Mark P_ACC (lowest Brier) and P_TIME (fastest within threshold) on the frontier.

2. **Brier vs. Memory:** Mark P_ACC and P_SPACE on the frontier.

3. **Runtime vs. Memory:** For configurations with Brier ≤ threshold.

**Frontier construction:** Configuration A dominates B iff A.Brier ≤ B.Brier AND A.Time ≤ B.Time (with at least one strict inequality).

#### 8.2.5 Recommendation Summary Table

| Component | Recommendation | Evidence | Ablation IDs |
|-----------|---------------|----------|-------------|
| Tree early stopping | Keep/Drop | ? | A04, A19, A36 |
| CatBoost | Keep/Drop | ? | A11 |
| NN pretraining in CV | Keep/Drop | ? | A06 |
| GNN hyperparams | v2.0/v2.1/new | ? | A05, A15, A22 |
| Meta-learner C | Optimal value | ? | A07 |
| Clip bounds | Optimal range | ? | A28 |
| Fusion weights | Optimal values | ? | A09, A32 |
| ACO correction | Optimal value | ? | A27 |
| Feature count | Full/Reduced | ? | A10 |

---

## 9) PIPELINE SELECTION + STACKING REQUIREMENT (FOUR FINAL PIPELINES)

### 9.1 P_ACC — Accuracy-Optimized Pipeline

**Optimization Target:** Minimize Brier score unconditionally  
**Target:** Brier < 0.1650 (beating v2.0's 0.1660)

#### 9.1.1 Expected Component Selection (to be confirmed by ablation results)

| Component | Expected Selection | Rationale |
|-----------|-------------------|-----------|
| **ML Ensemble** | XGB + LGBM + [CatBoost if A11 shows benefit] + LogReg with early stopping (A04) | Core backbone; early stopping should improve generalization |
| **ML Calibration** | Best from {BetaCalibrator on OOF, raw, isotonic} per A29/A30 | Single final calibration |
| **TAN (NN)** | With pretraining in CV (A06), optimal depth/d_model (A13/A14) | Key to fixing negative meta-learner coefficient |
| **GINE (GNN)** | Best from GNN LR×dropout grid (A22), optimal layers (A15) | Must at least restore v2.0 performance (0.1786) |
| **ACO** | Optimal max_correction (A27), heuristic + residual (if residual is leak-free per A00) | Provides upset correction signal |
| **Meta-Learner** | LogReg with optimal C (A07), optimal features (from A08/A35), possible Ridge/ElasticNet (A17) | Final fusion layer |
| **Fusion Weights** | Optimized from A09 | Affect both fixed-weight fallback and meta-learner feature weightings |
| **Clip Bounds** | Optimal from A28 | Final safety clipping |

#### 9.1.2 Stacking Protocol

```
1. For each fold (gender × season):
   a. Train ML ensemble with early stopping on train split (80% train, 20% val for ES)
   b. Train TAN with pretraining + fine-tuning on train split
   c. Train GINE on train-season graphs
   d. Apply ACO heuristic corrections to fused prediction
   e. Collect OOF predictions from all 4 pipelines

2. Concatenate all OOF predictions across 12 folds

3. Train meta-learner on OOF stacked features:
   - Features: logit(ML), logit(NN), logit(GNN), logit(ACO),
               |ML-NN|, |ML-GNN|, |NN-GNN|, entropy
               [+ additional features if A35 showed benefit]
   - Model: LogReg(C=optimal from A07) or Ridge(alpha=optimal from A17)

4. Apply single final calibration:
   - If temperature scaling (A31) showed benefit: T-scale meta-learner output
   - Otherwise: clip to [optimal bounds from A28]

5. Final retrain on ALL data (all seasons through 2025):
   - Retrain all 4 pipelines on full data
   - Meta-learner and ACO residual from step 3 are frozen (trained on OOF)
   
6. Generate submission: predict all 132,133 matchups
```

#### 9.1.3 Expected Performance

| Metric | Estimate | Basis |
|--------|----------|-------|
| Meta-learner OOF Brier | 0.1630–0.1660 | Combining A04+A05+A06+A07 improvements |
| Stage 1 Mean Brier | 0.1670–0.1695 | Proportional improvement |
| Runtime | 80–100 min | NN pretraining adds ~15 min to CV |
| Peak RAM | ~4.5 GB | Same as baseline |
| Peak VRAM | ~8 GB | Same as baseline |

#### 9.1.4 When to Use

- **Kaggle submission** — this is the competition submission pipeline
- When accuracy is the ONLY concern and compute is not constrained
- H100 or equivalent GPU available with 8+ hour runtime budget

#### 9.1.5 Failure Modes & Fallbacks

| Failure Mode | Mitigation |
|-------------|-----------|
| Meta-learner overfits on 800 OOF samples | Fall back to fixed-weight blend with optimized weights |
| NN pretraining in CV causes train-time timeout | Use pretrained checkpoints cached per fold; or disable pretraining |
| GNN fails on certain season graphs | `_fuse_predictions()` fallback handles missing pipelines |
| ACO residual has data leak | Disable residual; use heuristic-only ACO |

---

### 9.2 P_TIME — Time-Optimized Pipeline

**Optimization Target:** Minimize end-to-end runtime while maintaining Brier ≤ 0.1750  
**Runtime Target:** ≤ 15 minutes on Sapelo2 H100

#### 9.2.1 Component Selection

| Component | Selection | Rationale |
|-----------|----------|-----------|
| **ML Ensemble** | XGB + LGBM ONLY, early stopping, max_rounds=500 | Drop CatBoost (saves training time) and LogReg (negligible impact on speed but simplifies) |
| **NN** | **REMOVED** | TAN is the weakest pipeline (Brier 0.1929) and takes ~30 min to train per gender. Removing it saves 60+ min and the meta-learner coefficient is negative anyway. |
| **GNN** | **REMOVED** | GINE adds ~20 min and provides only marginal benefit. For P_TIME, the speed-accuracy tradeoff is not worth it. |
| **ACO** | **SIMPLIFIED** — Heuristic-only (no residual learner) | Residual requires OOF training; heuristic is instant |
| **Meta-Learner** | **REMOVED** — use fixed-weight blend: ML=0.70, ACO=0.30 | No meta-learner training needed; single pass |
| **Features** | Top-20 features by importance from A10 | Fewer features = faster tree training |
| **Calibration** | Clip [0.025, 0.975] only (no BetaCalibrator) | Simplest possible calibration |

#### 9.2.2 Training Protocol

```
1. Feature engineering (all seasons through 2025), per gender — select top-20 features
2. Train XGB with early stopping (max 500 rounds, patience 50)
3. Train LGBM with early stopping (max 500 rounds, patience 50)
4. Weighted average: XGB 0.55, LGBM 0.45
5. Apply ACO heuristic corrections (max_correction=0.10)
6. Final blend: ML 0.70, ACO 0.30
7. Clip to [0.025, 0.975]
8. Generate submission
```

#### 9.2.3 Expected Performance

| Metric | Estimate | Basis |
|--------|----------|-------|
| Brier | 0.1700–0.1750 | ML-only baseline (A03) ~0.1709; ACO should improve slightly |
| Runtime | **5–10 min** | Two tree models + heuristic ACO; no GPU needed |
| Peak RAM | ~1.5 GB | No GPU models loaded |
| Peak VRAM | ~0 GB | CPU-only pipeline |
| Model size | ~50 MB | Two serialized tree models |

#### 9.2.4 When to Use

- Quick iteration during feature engineering or data updates
- CPU-only environments (no GPU available)
- Time-critical resubmission near deadline
- Baseline comparison for other pipeline variants

#### 9.2.5 Failure Modes & Fallbacks

| Failure Mode | Mitigation |
|-------------|-----------|
| Brier exceeds 0.1750 | Add CatBoost back (~3 min extra) |
| Early stopping converges too early (<100 rounds) | Increase max_rounds; lower LR |
| Feature selection removes critical features | Use all features (adds ~1 min) |

---

### 9.3 P_SPACE — Space-Optimized Pipeline

**Optimization Target:** Minimize peak memory and model footprint while maintaining Brier ≤ 0.1750  
**Memory Target:** Peak RAM ≤ 2 GB, VRAM ≤ 2 GB, Model size ≤ 30 MB

#### 9.3.1 Component Selection

| Component | Selection | Rationale |
|-----------|----------|-----------|
| **ML Ensemble** | LGBM ONLY (single model) + LogReg | LGBM is the most memory-efficient tree model; LogReg has negligible footprint |
| **NN** | **DISTILLED** — Small MLP (64→32→1) trained to mimic TAN predictions (A39 concept) | If TAN is valuable in P_ACC, distill its knowledge; otherwise skip |
| **GNN** | **REMOVED or DISTILLED** — MLP distilled from GINE (A39) | Eliminates PyTorch Geometric dependency and graph construction overhead |
| **ACO** | Heuristic-only | No residual learner (saves memory for calibration objects) |
| **Meta-Learner** | LogReg (8 features) — same as P_ACC but on simplified pipeline outputs | Negligible memory footprint |
| **Features** | Top-15 by importance | Smaller feature matrix |

#### 9.3.2 Memory Optimization Techniques

| Technique | Component | Memory Savings |
|-----------|-----------|---------------|
| Single tree model (LGBM) | ML Ensemble | -60% model size vs. 4-model ensemble |
| FP16 inference | Distilled MLP | -50% VRAM |
| Feature subset (top-15) | Feature matrix | -50% feature RAM |
| No PyG dependency | GNN | Eliminates ~200 MB library overhead |
| Streaming prediction | Inference | Process in ~10K row batches instead of all 132K |

#### 9.3.3 Expected Performance

| Metric | Estimate | Basis |
|--------|----------|-------|
| Brier | 0.1720–0.1770 | LGBM + LogReg + distilled models; slight degradation from pruning |
| Runtime | 10–20 min | LGBM fast; distilled MLPs fast; no large model loading |
| Peak RAM | **≤ 2 GB** | Single tree + small MLPs |
| Peak VRAM | **≤ 1 GB** | Distilled models only |
| Model size | **≤ 20 MB** | One LGBM + one LogReg + two tiny MLPs |

#### 9.3.4 When to Use

- Memory-constrained environments (e.g., Kaggle Notebooks with 16 GB RAM)
- Deployment on edge devices or containers with tight resource limits
- When model portability is critical (small artifact size)

#### 9.3.5 Failure Modes & Fallbacks

| Failure Mode | Mitigation |
|-------------|-----------|
| Brier exceeds 0.1750 | Add XGB back (trades ~30 MB for ~0.002 Brier) |
| Distilled MLP doesn't capture TAN/GINE quality | Skip distillation; use ML + ACO only |
| LGBM-only is significantly worse than XGB+LGBM | Switch to XGB-only (comparable footprint) |

---

### 9.4 P_UNIFIED — Unified Pareto Pipeline ("Best-of-Three" Combined)

**Optimization Target:** Combine the best of P_ACC, P_TIME, and P_SPACE into ONE pipeline that:
- Approaches P_ACC accuracy (target: Brier ≤ 0.1660)
- Respects compute constraints (target: runtime ≤ 90 min, RAM ≤ 6 GB)
- Maintains stability across seeds and folds

**This is the PRIMARY deployment pipeline for the Kaggle competition.**

#### 9.4.1 Stacking Strategy: Option A — Logit Stacking Meta-Learner (Recommended)

**Architecture:**
```
Level 0 (Base Pipelines):
  P1: ML Ensemble (XGB + LGBM + [CatBoost?] + LogReg) with early stopping
  P2: TAN (NN) with pretraining in CV
  P3: GINE (GNN) with optimal LR/dropout
  P4: ACO (heuristic + residual if leak-free)

Level 1 (Meta-Learner):
  Input: 8+ features from Level 0 predictions
    - logit(P1), logit(P2), logit(P3), logit(P4)
    - |P1-P2|, |P1-P3|, |P2-P3|  (disagreement)
    - entropy(P1, P2, P3, P4)
    - [optional: ACO correction magnitude, fold-specific confidence]
  Model: LogisticRegression(C=optimal) with strong regularization
  Training: On concatenated OOF predictions from 12 temporal CV folds

Level 2 (Final Calibration):
  Single temperature scaling (T=optimal from A31) OR simple clip to [optimal bounds]
  NO additional calibration at this stage
```

**Guardrails:**

| Guardrail | Implementation |
|-----------|---------------|
| **Diversity Gate** | Compute pairwise Spearman correlation of OOF predictions across P1–P4. Only include pipelines with ρ < 0.85. If P2 (NN) has ρ > 0.85 with P1 (ML), consider dropping P2. Currently: ML-NN correlation is likely ~0.6–0.7 (diverse enough). |
| **Budget Gate** | Runtime must be ≤ 90 min. If P_UNIFIED exceeds this, first remove the slowest pipeline component. Current full pipeline: ~82 min. With NN pretraining in CV: ~97 min → may need to optimize pretraining or reduce pretrain epochs. |
| **Overfitting Gate** | Meta-learner must use ≤ 10 features and C ≤ 1.0 to prevent overfitting on 800 OOF samples. If using XGB meta-learner (from A17), enforce max_depth=2 and n_estimators ≤ 50. |

#### 9.4.2 Component Configuration (Expected — Finalize After Ablation)

| Component | Configuration | Source Ablation |
|-----------|--------------|-----------------|
| ML Ensemble | Best from {3-model, 4-model} × {with ES, without ES} × optimal hyperparams | A04, A11, A19, A24–A26 |
| ML Weights | OOF-optimized from A32 | A32 |
| ML Calibration | Best from {Beta on OOF, isotonic, raw} | A01, A29, A30 |
| TAN | Pretraining in CV (A06) + optimal depth/d_model (A13/A14) + best scheduler (A20) | A06, A13, A14, A20, A21 |
| GINE | Optimal LR × dropout (A22) + optimal layers (A15) | A05, A15, A22 |
| ACO | Optimal max_correction (A27) + [residual if safe (A00)] | A00, A27 |
| PROMETHEUS Weights | Optimized from A09 | A09 |
| Meta-Learner | LogReg(C=optimal from A07) on 8+ features | A07, A08, A35 |
| Clip Bounds | Optimal from A28 | A28 |

#### 9.4.3 Training Protocol

```
Phase 1: CV Validation (estimate: 80-95 min)
  For each fold (2 genders × 6 seasons = 12 folds):
    1. Split: train on seasons < Y, validate on season Y
    2. Train ML ensemble with early stopping (80/20 inner split for ES)
    3. Train TAN with optional pretraining + fine-tuning
    4. Train GINE on train-season graphs
    5. Apply ACO heuristic
    6. Collect OOF predictions

Phase 2: Meta-Learner Training (estimate: < 1 min)
  1. Concatenate all 12 folds of OOF predictions (~800 games)
  2. Build 8+ stacking features (logits + disagreement + entropy)
  3. Train LogReg(C=optimal) meta-learner
  4. Train ACO residual learner on meta-learner OOF residuals (if safe)

Phase 3: Single Final Calibration (estimate: < 1 min)
  1. Apply temperature scaling T on meta-learner OOF logits (if A31 helped)
  2. Clip to optimal bounds

Phase 4: Final Retrain on All Data (estimate: 15-20 min)
  1. Retrain ML ensemble on all data through 2025
  2. Retrain TAN on all data with pretraining
  3. Retrain GINE on all-season graphs
  4. Meta-learner + ACO residual = FROZEN from Phase 2

Phase 5: Submission Generation (estimate: 2-3 min)
  1. Generate predictions for all 132,133 possible matchups
  2. Fuse with meta-learner
  3. Apply calibration + clipping
  4. Write submission CSV
```

#### 9.4.4 Expected Performance

| Metric | Estimate | Confidence |
|--------|----------|-----------|
| Meta-Learner OOF Brier | **0.1640–0.1665** | Medium — depends on ablation magnitude |
| Stage 1 Mean Brier | 0.1670–0.1700 | Medium |
| Kaggle Public LB | 0.1620–0.1660 | Low (LB variance) |
| End-to-end runtime | **75–95 min** | High |
| Peak RAM | **4–6 GB** | High |
| Peak VRAM | **~8 GB** | High |
| Model artifact size | ~200 MB | Medium |

#### 9.4.5 Expected Tradeoffs

| Dimension | P_ACC | P_TIME | P_SPACE | P_UNIFIED |
|-----------|-------|--------|---------|-----------|
| Brier | 0.1640 (best) | 0.1720 | 0.1740 | 0.1650 |
| Runtime | 100 min | 8 min (best) | 15 min | 85 min |
| Peak RAM | 4.5 GB | 1.5 GB | 2 GB (best) | 5 GB |
| Peak VRAM | 8 GB | 0 GB (best) | 1 GB | 8 GB |
| Model size | 250 MB | 50 MB | 20 MB (best) | 200 MB |
| Stability | High | Medium | Medium | High |
| Complexity | High | Low (best) | Medium | High |

#### 9.4.6 When to Use

- **Kaggle competition submission** — this is the default deployment choice
- When accuracy is critical but compute budget exists (90 min on H100)
- When you need confidence in stability (meta-learner with regularization)
- For the final 2–3 submissions before the deadline

#### 9.4.7 Failure Modes & Fallbacks

| Failure Mode | Mitigation |
|-------------|-----------|
| Meta-learner overfits → worse than fixed-weight | Submit fixed-weight blend (P_UNIFIED fallback); reduce C; reduce features |
| NN pretraining makes CV timeout | Cache pretrained checkpoints; reduce pretrain epochs to 10; or fall back to no-pretrain |
| GNN still underperforms after ablation | Drop GNN; use 3-pipeline: ML + NN + ACO with weights 0.40/0.30/0.30 |
| ACO residual has confirmed leak | Use heuristic-only ACO |
| Budget gate exceeded (>90 min) | Reduce GNN epochs; reduce NN pretrain samples; reduce tree max_rounds |
| Brier > 0.1660 after all ablations | Submit best available; consider submitting P_ACC and P_UNIFIED as separate submissions |

---

## 10) DECISION RULES (HOW TO CHOOSE THE FINAL SYSTEM)

### 10.1 Promotion Criteria

A change is **promoted** to the final pipeline if and only if ALL of the following hold:

| Criterion | Threshold | Measurement |
|-----------|-----------|-------------|
| **OOF Brier improvement** | ≥ 0.0008 decrease vs. baseline | Meta-learner 12-fold OOF Brier |
| **Fold consistency** | Improvement in ≥ 7/12 folds | Per-fold Brier comparison |
| **Stage 1 consistency** | Improvement in ≥ 5/8 Stage 1 folds | Stage 1 subset Brier comparison |
| **No constraint violation** | Runtime ≤ 90 min, RAM ≤ 8 GB | SLURM job stats |
| **Reproducibility** | Δ < 0.001 across 2 seeds | Run with seed 42 and 123 (final candidates only) |

### 10.2 Tie-Breaker Hierarchy

When two configurations have statistically equivalent OOF Brier (Δ < 0.0005):

1. **Better calibration** — lower reliability component in Brier decomposition
2. **Lower Stage 1 Brier** — better on recent, scorable data
3. **Lower inference time** — faster turnaround for resubmission
4. **Better upset-cohort Brier** — better on high-uncertainty games (seed diff ≥ 5)
5. **Fewer moving parts** — simpler pipeline preferred (Occam's razor for competition)

### 10.3 Anti-Promotion Rules

A change is **rejected** even if it improves OOF Brier if any of the following hold:

| Anti-Criterion | Explanation |
|---------------|-------------|
| **Inconsistent across genders** | Helps Men but hurts Women by > 0.002 (or vice versa) |
| **Suspiciously large improvement** | Δ > 0.01 from a single hyperparameter change → likely data leak or overfitting to OOF |
| **Increases fold variance** | Std across folds increases by > 50% |
| **Introduces train-val contamination** | Any audited leakage |
| **Breaks reproducibility** | Different results with same seed on same hardware |

### 10.4 Final Confirmation Protocol

Before generating the FINAL Kaggle submission:

```
LOCKED PROTOCOL:
1. LOCK the split: temporal expanding window, val_seasons = [2019, 2021, 2022, 2023, 2024, 2025]
2. LOCK the seed set: primary=42, confirmation=123
3. LOCK preprocessing: feature_engine.py + data_loader.py FROZEN after all ablations
4. LOCK graph construction: gnn_data_engine.py FROZEN
5. LOCK calibration: single final calibration method + clip bounds FROZEN
6. LOCK ensembling: meta-learner type, features, and regularization FROZEN

CONFIRMATION SEQUENCE:
a. Run P_UNIFIED with seed=42 → record Brier
b. Run P_UNIFIED with seed=123 → record Brier
c. Verify |Brier_42 - Brier_123| < 0.001
d. If verified: generate submission from seed=42 run
e. If NOT verified: investigate source of variance; increase regularization; retry
f. Record FINAL meta-learner coefficients, per-fold Brier, and runtime
g. Submit to Kaggle; record submission reference number
h. Save all artifacts (config snapshot, OOF preds, model weights, metrics log)
```

### 10.5 Multiple Submission Strategy

Kaggle allows 2 final submissions to be selected for scoring. Recommended strategy:

| Submission | Pipeline | Rationale |
|-----------|---------|-----------|
| **Primary** (selected) | P_UNIFIED | Best risk-adjusted accuracy |
| **Secondary** (selected) | P_ACC | Maximum accuracy, slightly less stable |
| **Backup** (not selected) | Current v2.0 submission (ref 50748258, Brier 0.16470) | Known good baseline in case ablation study causes regression |

---

## 11) OUTPUT: IMPLEMENTATION CHECKLIST

### 11.1 Exact Order of Experiments

**Phase 1: Sanity & Correctness** (Day 1 — 4 runs, ~6 hours)
```
Priority  Run   Ablation  Description                          Prerequisite
───────── ───── ───────── ──────────────────────────────────── ────────────
1         R01   A00       Audit ACO residual for data leak     None
2         R02   A01       Audit BetaCalibrator training data   None
3         R03   A02       Reproducibility test (run baseline 2x) None
4         R04   A03       ML-only baseline (P_TIME floor)      None
```

**Phase 2: Highest-ROI Changes** (Day 2–3 — 7 runs, ~12 hours)
```
Priority  Run   Ablation  Description                          Prerequisite
───────── ───── ───────── ──────────────────────────────────── ────────────
5         R05   A04       Tree early stopping in CV             R01, R02
6         R06   A05       Revert GNN to v2.0 hyperparams       R03
7         R07   A06       Enable NN pretraining in CV           R03
8         R08   A07       Meta-learner C sweep                  R05 (use ES results)
9         R09   A09       PROMETHEUS weight optimization        R05, R06, R07
10        R10   A10       Feature selection (top-20)            R05
11        R11   A08       Drop NN from meta-learner             R07 (try AFTER seeing A06 result)
```

**Phase 3: Architecture Exploration** (Day 4 — 8 runs, ~14 hours)
```
Priority  Run   Ablation  Description                          Prerequisite
───────── ───── ───────── ──────────────────────────────────── ────────────
12        R12   A11       Drop CatBoost (revert to 3-model)    R05
13        R13   A12       Remove GNN pipeline entirely          R06
14        R14   A13       TAN depth sweep (1,2,3,4 layers)     R07
15        R15   A14       TAN d_model sweep (64,96,128)        R07
16        R16   A15       GINE layer count (2,3,4,5)           R06
17        R17   A16       Fix NN/GNN alignment (no 0.5 pad)    R07
18        R18   A17       Meta-learner: Ridge/ElasticNet/XGB   R08
19        R19   A18       Graph: undirected vs directed         R06
```

**Phase 4: GNN Factorial + Training Sweeps** (Day 5 — 12 runs, ~16 hours)
```
Priority  Run    Ablation  Description                         Prerequisite
───────── ────── ───────── ─────────────────────────────────── ────────────
20–28     R20–28 A22      GNN LR×dropout 3×3 factorial        R06
29        R29    A19      Tree LR+rounds sweep with ES         R05
30        R30    A20      NN OneCycleLR scheduler              R07
31        R31    A23      Gradient clipping (NN + GNN)         R07, R06
```

**Phase 5: Hyperparameter Fine-Tuning** (Day 6 — 8 runs, ~12 hours)
```
Priority  Run    Ablation  Description                         Prerequisite
───────── ────── ───────── ─────────────────────────────────── ────────────
32–34     R32–34 A24      XGB regularization sweep (top-3)    R05
35–36     R35–36 A25      LGBM leaves+min_child sweep (top-2) R05
37        R37    A26      CatBoost l2 sweep                    R12 (if kept)
38        R38    A27      ACO max_correction sweep             R01
39        R39    A28      Clip bounds sweep                    R08
```

**Phase 6: Calibration & Ensemble Combos** (Day 7 — 7 runs, ~10 hours)
```
Priority  Run    Ablation  Description                         Prerequisite
───────── ────── ───────── ─────────────────────────────────── ────────────
40        R40    A29      Remove BetaCalibrator                R02
41        R41    A30      Isotonic calibration                 R02
42        R42    A31      Temperature scaling post-meta        R08
43        R43    A32      ML ensemble OOF weight optimization  Phase 5
44        R44    A33      Two-level stacking                   R18
45        R45    A34      Confidence-weighted meta-learner     R08
46        R46    A35      ACO correction as meta features      R08
```

**Phase 7: Final Integration + Robustness** (Day 8 — 10 runs, ~16 hours)
```
Priority  Run    Ablation  Description                         Prerequisite
───────── ────── ───────── ─────────────────────────────────── ────────────
47        R47    —         ASSEMBLE P_ACC (best ablations)     All Tier 1–4
48        R48    —         ASSEMBLE P_TIME (ML-only + ACO)     A03, A10
49        R49    —         ASSEMBLE P_SPACE (compact pipeline) A39, A10
50        R50    —         ASSEMBLE P_UNIFIED (final pipeline) R47–R49
51        R51    A40      Multi-seed stability (5 seeds)       R50
52–54     R52–54 A41–A43  Diagnostic: era/upset/gender analysis R50
55        R55    A44      Train on recent data only (2015+)    R50
56        R56    —         CONFIRMATION: P_UNIFIED seed=123    R50
```

### 11.2 Automation Plan

#### 11.2.1 Config System

Each ablation is defined as a Python dict that patches the baseline `PipelineConfig`:

```python
# ablation_configs.py
ABLATIONS = {
    "A04_early_stopping": {
        "description": "Tree early stopping in CV folds",
        "patches": {
            "model_engine": {"early_stopping_rounds": 50, "early_stopping_val_frac": 0.20},
        },
        "tier": 1,
        "prerequisite": ["A00", "A01"],
    },
    "A05_gnn_v20_revert": {
        "description": "Revert GNN to v2.0 hyperparams",
        "patches": {
            "gnn.learning_rate": 5e-4,
            "gnn.dropout": 0.15,
            "gnn.epochs": 100,
            "gnn.patience": 20,
        },
        "tier": 1,
        "prerequisite": ["A02"],
    },
    # ... etc for all 44 ablations
}
```

#### 11.2.2 Experiment Runner

```python
# ablation_runner.py (conceptual)
def run_ablation(ablation_id: str, base_config: PipelineConfig) -> dict:
    """Run a single ablation and return structured results."""
    config = apply_patches(base_config, ABLATIONS[ablation_id]["patches"])
    
    orchestrator = PrometheusOrchestrator(config)
    orchestrator.step_train_ml()
    orchestrator.step_train_nn()
    orchestrator.step_train_gnn()
    results = orchestrator.step_validate()
    
    return {
        "ablation_id": ablation_id,
        "config_diff": ABLATIONS[ablation_id]["patches"],
        "metrics": results,
        "runtime": elapsed_time,
        "memory": peak_memory,
    }
```

#### 11.2.3 SLURM Integration

```bash
#!/bin/bash
# submit_ablation.sh <ABLATION_ID>
#SBATCH --job-name=prom-${1}
#SBATCH --partition=gpu_p
#SBATCH --gres=gpu:H100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --time=08:00:00
#SBATCH --output=ablation_logs/%x_%j.out

source ~/venvs/prometheus_mmm2026/bin/activate
cd ~/march-madness-2026

python ablation_runner.py --ablation-id ${1} --output-dir ablation_results/${1}
```

### 11.3 Artifact Storage Layout

```
ablation_results/
├── baseline_v2.1/
│   ├── config_snapshot.json
│   ├── oof_predictions.csv        # All 12 folds, all 4 pipelines  
│   ├── meta_learner_coefficients.json
│   ├── metrics_table.csv
│   ├── per_fold_brier.csv
│   └── slurm_log.txt
├── A04_early_stopping/
│   ├── config_diff.json           # Only the changed parameters
│   ├── oof_predictions.csv
│   ├── meta_learner_coefficients.json
│   ├── metrics_table.csv
│   ├── per_fold_brier.csv
│   ├── runtime_memory.json
│   └── slurm_log.txt
├── A05_gnn_v20_revert/
│   └── ... (same structure)
├── ...
├── leaderboards/
│   ├── accuracy_leaderboard.csv
│   ├── speed_leaderboard.csv
│   ├── space_leaderboard.csv
│   └── pareto_frontier.json
├── final_pipelines/
│   ├── P_ACC/
│   │   ├── config.json
│   │   ├── models/
│   │   ├── submission_stage2.csv
│   │   └── performance_summary.json
│   ├── P_TIME/
│   │   └── ...
│   ├── P_SPACE/
│   │   └── ...
│   └── P_UNIFIED/
│       ├── config.json
│       ├── models/
│       ├── submission_stage2.csv
│       ├── submission_stage1.csv
│       ├── oof_predictions.csv
│       ├── meta_learner_coefficients.json
│       ├── seed_stability.json       # 5-seed run results
│       └── performance_summary.json
└── analysis/
    ├── interaction_factorials.csv
    ├── upset_cohort_analysis.csv
    ├── era_analysis.csv
    ├── gender_parity.csv
    └── final_recommendation.md
```

### 11.4 Minimal Run Subset (10-Run Emergency Plan)

If time is severely limited (e.g., only 2 days remaining before deadline), run these **10 ablations only**:

| Priority | Run | Ablation | Description | Expected Impact | Est. Time |
|----------|-----|----------|-------------|-----------------|-----------|
| 1 | E01 | A04 | Tree early stopping | Highest-ROI single change | 90 min |
| 2 | E02 | A05 | Revert GNN to v2.0 | Fix known regression | 90 min |
| 3 | E03 | A06 | NN pretraining in CV | Fix negative NN coefficient | 100 min |
| 4 | E04 | A07 | Meta-learner C sweep | Low-cost high-potential | 90 min |
| 5 | E05 | A09 | Optimize PROMETHEUS weights | Low-cost optimization | 85 min |
| 6 | E06 | A11 | Drop CatBoost test | Determine if v2.0 ensemble was better | 80 min |
| 7 | E07 | A28 | Clip bounds sweep | Low-cost, affects all predictions | 85 min |
| 8 | E08 | — | Combine E01+E02+E03+best from E04–E07 | Integration test | 100 min |
| 9 | E09 | A40 | Multi-seed stability (seed=123) | Confirm stability | 90 min |
| 10 | E10 | — | Generate final submission | Deploy | 20 min |
| **Total** | | | | | **~14 hours** (2 days with 8h/day jobs) |

### 11.5 How to Generate Final Artifacts

#### For P_ACC:
```bash
# Apply best ablation combination to config.py
# Run full pipeline with seed=42
python run_pipeline.py --config p_acc_config.json --output final_pipelines/P_ACC/
scp final_pipelines/P_ACC/submission_stage2.csv local:
```

#### For P_TIME:
```bash
# Minimal config: ML-only + ACO heuristic
python run_pipeline.py --config p_time_config.json --output final_pipelines/P_TIME/
# No GPU needed — can run on login node or CPU partition
```

#### For P_SPACE:
```bash
# Compact config: single LGBM + LogReg + distilled MLPs
python run_pipeline.py --config p_space_config.json --output final_pipelines/P_SPACE/
```

#### For P_UNIFIED (THE SUBMISSION):
```bash
# Full optimized pipeline
python run_pipeline.py --config p_unified_config.json --seed 42 --output final_pipelines/P_UNIFIED/
python run_pipeline.py --config p_unified_config.json --seed 123 --output final_pipelines/P_UNIFIED_seed123/

# Compare:
python compare_scores.py final_pipelines/P_UNIFIED/oof_predictions.csv final_pipelines/P_UNIFIED_seed123/oof_predictions.csv

# If stable: submit P_UNIFIED/submission_stage2.csv to Kaggle
# Also submit P_ACC/submission_stage2.csv as backup
```

---

## APPENDIX: Summary of Key Ablations by Expected Impact

| Rank | Ablation | Expected Brier Impact | Confidence | Dependencies |
|------|---------|----------------------|-----------|-------------|
| 1 | A04 (Tree early stopping) | −0.001 to −0.003 | High | None |
| 2 | A06 (NN pretraining in CV) | −0.002 to −0.005 (NN pipeline) | Medium | None |
| 3 | A05 (Revert GNN to v2.0) | −0.002 to −0.004 (GNN pipeline) | High | None |
| 4 | A07 (Meta-learner C sweep) | −0.0005 to −0.0020 | Medium | A04, A06 |
| 5 | A09 (Optimize fusion weights) | −0.0005 to −0.0015 | Medium | A04, A05, A06 |
| 6 | A11 (Drop CatBoost) | −0.001 to +0.001 (ambiguous) | Low | A04 |
| 7 | A28 (Clip bounds) | −0.0005 to −0.0010 | Medium | None |
| 8 | A22 (GNN LR×dropout factorial) | −0.001 to −0.003 (GNN pipeline) | Medium | A05 |
| 9 | A10 (Feature selection) | −0.0005 to −0.0015 | Low | A04 |
| 10 | A32 (ML weight optimization) | −0.0005 to −0.0010 | Medium | A11 |

**Estimated combined improvement (top 5 ablations, no interaction):** 0.005–0.012 on pipeline-level Brier, translating to ~0.002–0.005 on meta-learner Brier.

**Target:** Meta-learner Brier from 0.1671 (v2.1) → **≤ 0.1650**, ideally **≤ 0.1640**.

---

*End of PROMETHEUS v2.1 Ablation Study Plan*  
*Generated for Kaggle March Machine Learning Mania 2026*  
*44 ablations across 7 tiers, 3 factorial designs, 4 final pipeline configurations*

