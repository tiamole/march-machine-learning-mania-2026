# PROMETHEUS Ablation Study — Status Tracker
**Updated:** 2026-03-15 | **Codebase:** v2.18 | **Baseline:** Meta-Learner 12-fold Brier ≈ 0.1660

---

## Implementation Status

The codebase evolved from v2.1 → v2.18, implementing many Tier 0/1 ablations incrementally.
This tracker reflects what has been done vs. what remains.

### Already Implemented (12 ablations)

| ID | Tier | Description | Version | Key Result |
|----|------|-------------|---------|------------|
| A00 | 0 | ACO residual leak audit | v2.18 | Clean — standard 2-level stacking, not a leak |
| A01 | 0 | BetaCalibrator audit | v2.18 | Clean — fitted on ES val (20% hold-out), gender-specific |
| A04 | 1 | Tree early stopping (50 rounds) | v2.5 | 80/20 split, n_est=1600, LR halved |
| A05 | 1 | GNN revert to v2.0 | v2.2 | lr=5e-4, dropout=0.15, epochs=100, patience=20 |
| A06 | 1 | NN pretraining in CV | v2.6 | Temporal filtering (v2.7 fix) |
| A07 | 1 | Meta-learner regularization | v2.8 | alpha=2.0 (C=0.5), best Brier=0.1648 |
| A09 | 1 | Fusion weight optimization | v2.3 | ml=0.45, nn=0.10, gnn=0.20, aco=0.25 |
| A13 | 2 | TAN depth sweep | v2.4 | d_model=64, ff_dim=128, dropout=0.25 |
| A14 | 2 | TAN d_model sweep | v2.4 | d_model=64 (down from 96) |
| A19 | 3 | Tree LR + rounds sweep | v2.5 | LR=0.01 (XGB/LGBM), 0.012 (CB), n_est=1600 |
| A23 | 3 | Gradient clipping | v2.7+ | NN clips at 1.0 |

### Pending Experiments (27 ablations)

#### Tier 0 — Sanity (MUST RUN FIRST)
| ID | Description | Priority | Est. Time |
|----|-------------|----------|-----------|
| **A02** | Baseline reproducibility (seed=42) | CRITICAL | ~82 min |
| **A03** | ML-only floor (no NN/GNN/ACO) | HIGH | ~30 min |

#### Tier 1 — Highest ROI
| ID | Description | Priority | Rationale |
|----|-------------|----------|-----------|
| **A08** | Drop NN from pipeline | HIGH | NN weight=0.10, negative meta coef |
| **A10** | Feature selection (top-K) | MEDIUM | Noise features hurt small-data |

#### Tier 2 — Architecture
| ID | Description | Variants | Priority |
|----|-------------|----------|----------|
| **A11** | Drop CatBoost | 1 | MEDIUM |
| **A12** | Remove GNN entirely | 1 | MEDIUM |
| **A15** | GINE layer count | A15a(2), A15b(3), A15c(5) | LOW |
| **A16** | NN/GNN alignment fix | 1 | LOW |
| **A17** | Meta-learner model (Ridge/EN) | A17a-d | MEDIUM |
| **A18** | Graph direction (undirected) | 1 | LOW |

#### Tier 3 — Training Sweeps
| ID | Description | Variants | Priority |
|----|-------------|----------|----------|
| **A20** | NN OneCycleLR | 1 | LOW |
| **A21** | NN dropout sweep | A21a-d | LOW |
| **A22** | GNN LR × dropout grid | A22a-i (9 combos) | MEDIUM |
| **A24** | XGB regularization | A24a-c | MEDIUM |
| **A25** | LGBM leaves/samples | A25a-d | LOW |
| **A26** | CatBoost l2_leaf_reg | A26a-d | LOW |
| **A27** | ACO max_correction | A27a-c | MEDIUM |
| **A28** | Clip bounds sweep | A28a-d | **HIGH** |

#### Tier 4 — Calibration
| ID | Description | Priority |
|----|-------------|----------|
| **A29** | Remove calibration entirely | MEDIUM |
| **A30** | Isotonic calibration | LOW |
| **A31** | Temperature scaling on meta | LOW |
| **A32** | ML weight optimization via OOF | MEDIUM |
| **A33** | Two-level stacking | LOW |

#### Tier 5 — Speed
| ID | Description | Priority |
|----|-------------|----------|
| **A37** | ML-only speed benchmark | LOW |

#### Tier 6 — Robustness
| ID | Description | Variants | Priority |
|----|-------------|----------|----------|
| **A40** | Multi-seed stability | A40a-e (5 seeds) | **HIGH** |
| **A41** | Temporal era analysis | 1 | LOW |
| **A42** | Upset cohort analysis | 1 | MEDIUM |
| **A44** | Train on 2015+ only | 1 | LOW |

---

## Recommended Execution Order (Sapelo2)

### Batch 1: Foundation (2 jobs, ~3 GPU-hours)
```
sbatch --array=0-1 submit_ablation.sh    # A02 (reproducibility) + A03 (ML floor)
```

### Batch 2: High-ROI Architecture (3 jobs, ~4 GPU-hours)
```
sbatch --array=2-4 submit_ablation.sh    # A08, A10, A11
```

### Batch 3: Sweeps (indices 5-19, ~20 GPU-hours)
```
sbatch --array=5-19 submit_ablation.sh   # A12-A28 variants
```

### Batch 4: Robustness (5 jobs, ~7 GPU-hours)
```
sbatch --array=22-26 submit_ablation.sh  # A40 multi-seed
```

### Between Batches:
```
python analyze_ablations.py --summary    # After each batch completes
```

---

## Infrastructure Files

| File | Purpose |
|------|---------|
| `run_ablation.py` | Main ablation runner with experiment registry + config override engine |
| `submit_ablation.sh` | SLURM array job script for Sapelo2 (maps array index → ablation ID) |
| `analyze_ablations.py` | Results analyzer: leaderboard, variant comparison, meta-coef tracking |
| `output/ablations/*.json` | Per-experiment JSON results |

---

## Decision Rules

1. **Kill threshold**: If any fold exceeds kill_threshold early, abort experiment
2. **Improvement criterion**: Δ Brier < −0.0005 (12-fold mean) to be considered a win
3. **Incorporation criteria**: If win, update config.py defaults and bump version
4. **Re-baseline**: After incorporating a win, re-run A02 to establish new baseline
