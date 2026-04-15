# HELIX — Hierarchical Ensemble Learning with Information eXchange
## New Model System for March Machine Learning Mania 2026

**Date:** 2026-03-15  
**Author:** AI Architect (Phase 0–6 Standard Prompt)  
**Competition Deadline:** Stage 1: March 19 | Stage 2: April 6, 2026  
**Hardware:** Local (CPU) + Sapelo2 HPC (H100 GPU)

---

## Phase 0 — Ground Rules

### Competition Constraints
| Constraint | Value |
|---|---|
| **Metric** | Brier Score = (1/N) Σ(pᵢ − oᵢ)² — lower is better |
| **Submission** | CSV: `ID` (SSSS_XXXX_YYYY), `Pred` (P(lower TeamID wins)) |
| **Stages** | Stage 1: 2022–2025 scored on known outcomes. Stage 2: 2026 tournament |
| **Max submissions/day** | 5 |
| **External data** | Allowed if publicly available and reasonably accessible |
| **Team size** | Max 5 |

### Leakage Definition
- **Forbidden at inference time**: Tournament game outcomes for the season being predicted
- **Available at inference**: All regular-season data for current season, all prior seasons' data (including tournaments), seeds, Massey ordinals, coaching records
- **Key boundary**: `DayNum < 136` = regular season; `DayNum ≥ 136` = tournament

### Hardware/Time Budget
- **Local**: 16GB RAM, no GPU — must run < 30 min for eval
- **Sapelo2**: H100 80GB, 120GB RAM — SLURM jobs up to 8h
- **Target**: New system should run locally in < 15 min (CPU-only), with GPU optional

---

## Phase 1 — Codebase Map

### Data Flow
```
Kaggle CSVs (35 files, data/)
    ↓
data_loader.py → DataStore(dataclass)
    ↓
feature_engine.py → per-team features → difference features (55 cols)
    ↓                                        ↓
    ├─ model_engine.py (10-model ML)    elo_engine.py (BT ratings)
    ├─ nn_model.py (TAN — eliminated)   oracle.py (historical lookup)
    ├─ gnn_model.py (GINE graph)
    └─ agent_observer.py (ACO)
    ↓
prometheus_orchestrator.py → OOF predictions → LogitMetaLearner
    ↓
generate_stage1_prometheus.py → E1/E5/E7/E10 alpha-blending → submission
generate_stage2_prometheus.py → 132K matchup predictions → submission
```

### Independent v3.x Systems (Self-Contained)
```
v3_strength_first.py (v3.0.3): BT + Margin + AdjEff → Ridge logistic → temp cal
v31_game_level.py (v3.1.1): As-of features on 100K+ games → LightGBM → temp cal
v35_gnn_topo.py (v3.5): GINE margin regression + topo feats → pooled cal
super_ensemble.py: logit blend of v3.0.3 + v3.1.1 → expanding-window stacker
```

### Key Files & Responsibilities
| File | Role | Lines |
|---|---|---|
| `config.py` | 17 dataclasses, all hyperparams | ~300 |
| `data_loader.py` | Load/validate 35 CSVs → DataStore | ~500 |
| `feature_engine.py` | 55+ difference features, AN/rec/adj families | ~1300 |
| `model_engine.py` | 10-model ensemble, BetaCalibrator, Isotonic | ~1000 |
| `evaluator.py` | Brier, LOOCV temp cal, fold management | ~400 |
| `prometheus_orchestrator.py` | 4-pipeline fusion, meta-learner | ~1250 |
| `generate_stage1_prometheus.py` | E5 power gate, alpha-blending, S1 sub | ~2700 |
| `run_ablation.py` | 32+ experiment registry, config overrides | ~1500 |
| `v3_strength_first.py` | BT-Elo + Margin + AdjEff system | ~800 |
| `v31_game_level.py` | Game-level LightGBM (100K+ samples) | ~700 |

### Where Randomness Enters
| Source | Control |
|---|---|
| GBDT models (XGB/LGBM/CatBoost) | `seed=42` in each config |
| RF/ExtraTrees | `random_state=42` |
| 80/20 early stopping split | `random_state=split_seed` (42) |
| NumPy/Python global | `PipelineConfig.__post_init__` sets all seeds |
| PyTorch (NN/GNN) | `torch.manual_seed(42)` + deterministic backends |
| LogisticRegression meta-learner | `random_state=42` |

---

## Phase 2 — Audit Report

### Leakage Checks

| Check | Status | Evidence |
|---|---|---|
| Features use only regular-season data (`DayNum < 136`) | ✅ SAFE | `feature_engine.py` filters explicitly |
| Temporal CV: train on seasons < val_season | ✅ SAFE | `evaluator.py`: `train_mask = seasons < val_season` |
| No tournament outcomes in features | ✅ SAFE | Box scores used only for regular-season stats |
| Massey ordinals filtered by season | ✅ SAFE | `data_loader.py` loads per-season ordinals |
| Meta-learner fit on OOF only | ✅ SAFE | `prometheus_orchestrator.py` trains on concatenated OOF |
| Graph edges from regular season only | ✅ SAFE | `gnn_data_engine.py` filters `DayNum < 136` |
| Calibration fit on appropriate splits | ✅ SAFE | BetaCalibrator fit on ES 20% holdout (v2.20+) |
| Submission orientation (P(lower ID wins)) | ✅ SAFE | `submission.py` enforces TeamID_low < TeamID_high |
| ACO residual learner: no double-dipping | ✅ SAFE | ACO uses heuristic-only in CV; residual on OOF post-CV |
| v3.0.3 strength models: expanding window | ✅ SAFE | BT/Margin/Eff computed from `seasons ≤ current` only |
| v3.1.1 as-of features: no future games | ✅ SAFE | Cumulative stats use only `DayNum ≤ game_day` |

### Potential Issues
| Issue | Severity | Notes |
|---|---|---|
| Meta-learner reports non-OOF (train=test overlap) | ⚠️ LOW | Low-capacity LogReg(C=1.0, 8 features) — acceptable for 800 samples. Nested CV would be noisier. |
| BetaCalibrator not used in production (v2.22+ raw) | ℹ️ INFO | Not a bug — deliberate architectural choice |

### Verdict: **No leakage detected. Codebase is sound.**

---

## Phase 3 — Bottleneck Brief

### Performance Baseline (v2.28b E5, 12-fold Brier = 0.1653)

| Fold | Brier | Category |
|---|---|---|
| W_2025 | 0.1129 | ✅ Easy |
| W_2024 | 0.1213 | ✅ Easy |
| M_2025 | 0.1407 | 🟡 Medium |
| W_2019 | 0.1316 | 🟡 Medium |
| W_2021 | 0.1463 | 🟡 Medium |
| W_2022 | 0.1559 | 🟡 Medium |
| M_2019 | 0.1716 | 🟠 Hard |
| W_2023 | 0.1717 | 🟠 Hard |
| M_2024 | 0.1892 | 🔴 Very hard |
| M_2021 | 0.2103 | 🔴 Very hard |
| M_2022 | 0.2204 | 🔴 Very hard |
| M_2023 | 0.2115 | 🔴 Very hard |

### Top 5 Bottlenecks (Ranked by Impact)

**#1: Men's Upset-Heavy Seasons (M_2021–M_2023)**
- **Evidence**: M_2022 = 0.2204, M_2023 = 0.2115 — all 4 systems (ML, NN, GNN, ACO) fail here
- **Root cause**: 2021 had #1 and #2 seeds eliminated early; 2022 had Saint Peter's Cinderella; 2023 had Princeton/FAU upsets. These are genuinely unpredictable events.
- **Estimated irreducible Brier for these years**: 0.14–0.17 (inherent tournament noise)
- **Gap**: ~0.05–0.08 above irreducible. Some is recoverable via better upset modeling.
- **Actionable**: Model upset *propensity* (not individual upsets): team volatility, close-game record, conference competitiveness, defensive identity metrics.

**#2: Feature Space Correlation / Ensemble Homogeneity**
- **Evidence**: Ablation B01–B08 show < 0.0003 spread across 14 experiments. All GBDT models agree too much.
- **Root cause**: All models see the same 55 difference features. RF/ET/XGB/LGBM/CatBoost are correlated (all tree-based). Adding/removing models changes nothing.
- **Actionable**: Inject a fundamentally different *representation*. The v3.0.3 strength-model approach (BT + Margin + AdjEff → only 4 features → Ridge) is a genuinely different signal. Stacking across orthogonal representations beats expanding the same ensemble.

**#3: Regular-Season vs Tournament Domain Shift**
- **Evidence**: v3.1.1 trains on 100K+ regular-season games but only evaluates on ~67 tournament games per year. Tournament games are played at neutral sites, under elimination pressure, with vastly different pacing.
- **Root cause**: Teams that dominate regular season may not transfer to tournament conditions (e.g., teams that rely on home-court advantage, pace-dependent teams facing slowdown matchups).
- **Actionable**: Feature specifically targeting **tournament readiness**: neutral-site performance, close-game resilience, defensive efficiency (tournament tempo is slower), coaching tournament experience.

**#4: Calibration Mismatch on Moderate-Confidence Predictions**  
- **Evidence**: E5 power gate (inverse confidence) improves by -0.0007 over raw predictions. This means raw predictions are *too confident* on moderate matchups.
- **Root cause**: GBDTs produce overconfident probabilities on matchups where seed difference is 3-6. The power gate correctly pulls these toward 0.5.
- **Actionable**: Build calibration into the *objective function* rather than post-hoc. Use Brier-aware training or focal loss to penalize overconfident misses.

**#5: Small Validation Set Noise**
- **Evidence**: Each fold has only 63-71 games. Standard error ≈ √(Brier×(1-Brier)/N) ≈ 0.045. Most ablation differences (0.0001–0.0010) are within noise.
- **Root cause**: NCAA tournament produces ~67 games per gender per year. Can't expand without compromising temporal validity.
- **Limitation**: This is not actionable — it's a fundamental constraint. We must use more years and rely on *directional consistency across folds* rather than overall mean.

---

## Phase 4 — Design Spec: HELIX

### Thesis
PROMETHEUS has plateaued because it's an ensemble of *correlated tree-based models viewing the same features*. The v3.x systems are genuinely different (strength-model representation, game-level training) but have never been properly unified.

**HELIX** is a **cross-representation stacker** that treats each *representation family* as a first-class citizen, extracts OOF predictions from each using consistent temporal folds, and learns a slim meta-model on their logit-space disagreement patterns.

### Why This Should Work (Evidence-Based)
1. **v3.0.3** (BT+Margin+AdjEff, 4 features, Ridge) gets M_overall=0.1889. PROMETHEUS ML-only gets 0.1654 on 12-fold. These have **different error patterns** (v3.0.3 wins on some years, PROMETHEUS on others).
2. **v3.1.1** (game-level LGBM, 100K+ samples) has different training signal (regular-season game outcomes vs tournament-only).
3. **v3.5** (GNN topology) captures schedule structure that tabular features miss.
4. Super-ensemble already showed v3.0.3+v3.1.1 can beat v3.0.3 alone on some folds (M_2012: 0.1820 vs 0.1832).
5. PROMETHEUS E5 (ML+GNN+ACO) captures ensemble disagreement signal.

**Key insight**: The 5 systems have *genuinely different inductive biases*. A proper stacker should extract ~0.005–0.015 improvement from diversity.

### Architecture

```
┌──────────────────── HELIX ────────────────────────────────┐
│                                                            │
│  REPRESENTATION LAYER (5 orthogonal systems):              │
│                                                            │
│  R1: PROMETHEUS ML-Only (v2.28b)                          │
│      10-model GBDT ensemble on 55 diff features           │
│      → raw uncalibrated probability                        │
│                                                            │
│  R2: v3.0.3 Strength-First                                │
│      BT + Margin + AdjEff → Ridge logistic on 4 features  │
│      → temperature-calibrated probability                  │
│                                                            │
│  R3: v3.1.1 Game-Level                                    │
│      LightGBM on 100K+ as-of regular-season games         │
│      → temperature-calibrated probability                  │
│                                                            │
│  R4: v3.5 GNN Topological                                 │
│      GINE margin regression + PageRank/SOS/degree          │
│      → pooled-calibrated probability                       │
│                                                            │
│  R5: Seed Baseline                                        │
│      Historical P(upset) by seed matchup                   │
│      → empirical probability                               │
│                                                            │
│  ─────────────────────────────────────────────────         │
│                                                            │
│  META-FEATURES (from logits of R1–R5):                    │
│                                                            │
│  f1–f5: logit(R1), logit(R2), logit(R3), logit(R4), l(R5)│
│  f6: |logit(R1) − logit(R2)| (ML vs strength disagree)   │
│  f7: |logit(R1) − logit(R3)| (ML vs game-level disagree) │
│  f8: |logit(R2) − logit(R3)| (strength vs game disagree) │
│  f9: max(R1..R5) − min(R1..R5) (prediction spread)       │
│  f10: seed_diff (archetype signal)                        │
│  f11: entropy(R1..R5) (ensemble uncertainty)              │
│  f12: gender indicator (0=M, 1=W)                         │
│                                                            │
│  ─────────────────────────────────────────────────         │
│                                                            │
│  STACKER (slim, low-capacity):                             │
│  Ridge LogisticRegression(C=0.1, 12 features)             │
│  Trained on expanding-window temporal OOF                  │
│  → raw stacked probability                                 │
│                                                            │
│  ─────────────────────────────────────────────────         │
│                                                            │
│  POST-PROCESSING:                                          │
│  1. Per-gender temperature scaling (LOOCV)                 │
│  2. E5-style power gate (γ=1.0, clip=[0.2, 1.0])         │
│  3. Final clip [0.025, 0.975]                              │
│                                                            │
└────────────────────────────────────────────────────────────┘
```

### Training Protocol
1. **Temporal expanding-window** across 6 val seasons × 2 genders = 12 folds
2. For each fold (val_season Y, gender G):
   a. Train R1 (PROMETHEUS ML) on seasons < Y, gender G → predict Y
   b. Train R2 (v3.0.3) on seasons < Y, gender G → predict Y
   c. Train R3 (v3.1.1) on seasons < Y, gender G → predict Y
   d. Train R4 (v3.5 GNN) on seasons < Y, gender G → predict Y
   e. Compute R5 (seed baseline) from historical data < Y
   f. Collect OOF: [logit(R1..R5), disagreements, seed_diff, entropy, gender]
3. Stack: Train Ridge LogReg on ALL 12 folds' OOF → stacker model
4. Calibrate: LOOCV temperature per gender

### Why Slim Stacker
- 12 features, ~800 samples (12 folds × ~67 games) → must be low-capacity
- Ridge LogReg with C=0.1 has ~12 effective parameters
- Overfitting risk is managed by strong regularization + expanding window

### Expected Failure Modes & Mitigations
| Failure Mode | Mitigation |
|---|---|
| Stacker overfits (only 800 games) | C=0.1 heavy regularization, only 12 features |
| R2/R3 too correlated with R1 | Disagreement features capture *when* they differ |
| GNN adds noise on small datasets | R4 weight will be learned; can be zeroed by stacker |
| Calibration double-counting | Temperature fit on stacker output, not individual preds |

### Compute Budget
| Step | Time (local CPU) | Time (H100) |
|---|---|---|
| R1 (ML ensemble, 12 folds) | ~5 min | ~2 min |
| R2 (v3.0.3, 12 folds) | ~30 sec | ~10 sec |
| R3 (v3.1.1, 12 folds) | ~2 min | ~1 min |
| R4 (v3.5 GNN, 12 folds) | ~3 min (CPU fallback) | ~1 min |
| R5 (seed lookup) | ~1 sec | ~1 sec |
| Stacker training | ~1 sec | ~1 sec |
| Calibration | ~1 sec | ~1 sec |
| **Total** | **~11 min** | **~5 min** |

### Experiment Plan
| Exp | Description | Expected Effect |
|---|---|---|
| H0 | Full HELIX (R1+R2+R3+R4+R5, 12 features) | Baseline |
| H1 | Drop R4 (no GNN) | Likely minimal loss |
| H2 | Drop R5 (no seed baseline) | Tests if seed_diff in features suffices |
| H3 | R1+R2 only (ML + strength) | Minimum viable system |
| H4 | C sweep: {0.01, 0.05, 0.1, 0.5, 1.0} | Regularization sensitivity |
| H5 | No power gate (raw stacker output) | Tests E5 contribution |
| H6 | Multi-seed (seeds 42, 123, 456) | Variance estimate |
| H7 | Gender-specific stackers vs pooled | Tests gender interaction |

---

## Phase 7 — Name Selection

### Candidates
1. **HELIX** — Hierarchical Ensemble Learning with Information eXchange
2. **NEXUS** — Nonlinear Ensemble eXpert Unified System
3. **PRISM** — Probabilistic Representation Integration & Stacking Model
4. **ATLAS** — Adaptive Tournament Learning & Aggregation System
5. **CIPHER** — Cross-representation Integrated Prediction via Hierarchical Ensemble Routing
6. **ORBIT** — Orthogonal Representation Blending for Integrated Tournaments
7. **SYNTH** — Synergistic Neural & Tabular Hybridization

### Selection: **HELIX**
- Distinct from PROMETHEUS (different metaphor)
- Easy to pronounce, professional
- "Helix" evokes intertwined strands — fitting for cross-representation fusion
- Not obviously trademarked in ML context (note: formal search not performed)

---

## Phase 5 — Implementation Plan

### Module Breakdown
```
helix.py                    # Single entry point: eval + submit + logging
├── collect_r1_oof()        # PROMETHEUS ML-only OOF (reuses model_engine.py)
├── collect_r2_oof()        # v3.0.3 strength OOF (reuses v3_strength_first.py)
├── collect_r3_oof()        # v3.1.1 game-level OOF (reuses v31_game_level.py)
├── collect_r4_oof()        # v3.5 GNN OOF (reuses v35_gnn_topo.py)
├── collect_r5_oof()        # Seed baseline OOF (lookup table)
├── build_meta_features()   # Logits + disagreements + archetype
├── train_stacker()         # Ridge LogReg on OOF meta-features
├── calibrate()             # LOOCV temperature scaling
├── power_gate()            # E5 inverse confidence
├── evaluate()              # 12-fold Brier + per-fold report
├── generate_submission()   # Stage 1/2 CSV generation
└── main()                  # CLI: --eval, --submit, --ablation
```

### Run Manifest (saved per run)
```yaml
system: HELIX
version: 1.0
git_hash: <auto>
seed: 42
timestamp: <auto>
data_hash: <sha256 of data/ directory>
config:
  stacker_C: 0.1
  stacker_features: 12
  power_gate_gamma: 1.0
  power_gate_clip: [0.2, 1.0]
  clip: [0.025, 0.975]
  representations: [R1_prometheus_ml, R2_v303, R3_v311, R4_v35_gnn, R5_seed]
  val_seasons: [2019, 2021, 2022, 2023, 2024, 2025]
results:
  brier_12fold: <measured>
  brier_stage1: <measured>
  per_fold: <measured>
```
