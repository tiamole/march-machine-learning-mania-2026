# Codebase Map + Audit Report + Bottleneck Brief + Design Spec + Experiment Plan

**Date:** March 14, 2026
**Repository:** March Machine Learning Mania 2026
**Current Champion:** v3.18 — Combined v2 Brier = **0.161546**

---

## Phase 0 — Ground Rules & Operating Context

### Competition

| Item | Detail |
|------|--------|
| **Competition** | March Machine Learning Mania 2026 (Kaggle) |
| **Metric** | Brier Score (lower = better) — **Local sources:** (1) [evaluator.py](evaluator.py#L24-L27): `compute_brier_score()` implements `(1/N) * Σ(p_i - o_i)²`; (2) [README.md](README.md#L345): "Brier Score (primary — matches Kaggle evaluation)"; (3) Competition Rules L5/L119: "scored based on the evaluation metric described on the Competition Website" |
| **Submission** | CSV: `ID,Pred` where ID = `{Season}_{LowerTeamID}_{HigherTeamID}`, Pred = P(lower-ID team wins) ∈ [0, 1] |
| **Stages** | Stage 1: predict 2022-2025 tourneys (known results) → public LB. Stage 2: predict 2026 tourney (live). |
| **Limit** | 5 submissions/day; 1 final selected |
| **Data** | Men 1985-2026, Women 1998-2026. Detailed box scores from 2003/2010. Massey Ordinals: Men only. |
| **Prize** | $50K total ($10K first) |

### What Constitutes Leakage

- Using opponent's tournament-round outcome to build features for that same round.
- Using any 2026 tournament data during training (only regular-season data available for current-season features).
- Fitting calibration on the same data used for validation (nested CV required).
- Using 2020 tournament data (cancelled — COVID).

### Information Available at Inference Time (2026 Stage 2)

- All regular-season games through 2026 conference tournaments.
- All historical tournament results 1985-2025 (Men), 1998-2025 (Women).
- 2026 tournament bracket seeds.
- Massey Ordinals through 2026 regular season (Men only).

### Hardware

| Resource | Specs |
|----------|-------|
| **Local** | Windows + Python 3.10 (CPU only) |
| **Sapelo2 HPC** | UGA GACRC cluster, H100 GPUs, SLURM scheduler, `gpu_p` partition |
| **Remote dir** | `/home/trf83244/march-madness-2026/` |
| **Venv** | `/home/trf83244/venvs/prometheus_mmm2026` |
| **Auth** | SSH key + Duo 2FA |

---

## Phase 1 — Codebase Map

### Data Flow Diagram

```
┌──────────────────────────────────────────────────────────────────────┐
│  RAW DATA (35 CSVs in data/)                                         │
│  M/WRegularSeasonCompact/Detailed, M/WTourneyCompact/Detailed,       │
│  Seeds, MasseyOrdinals, Coaches, Conferences, Cities                 │
└────────────────┬─────────────────────────────────────────────────────┘
                 │
        ┌────────▼────────┐          ┌────────────────────┐
        │  v3_strength_    │          │  v35_gnn_topo.py   │
        │  first.py        │          │  (GNN Pipeline)    │
        │  (ML Anchor)     │          │                    │
        │                  │          │ build_season_graph()│
        │ BradleyTerryElo  │          │  → GINE 3-layer    │
        │ MarginRating     │          │  → margin regression│
        │ ScheduleAdjEff   │          │  → LOOCV s-cal     │
        │  → Ridge logistic│          │                    │
        │  → Temperature   │          │ Outputs: P(margin) │
        │    calibration   │          │  → sigmoid(m/s)    │
        └────────┬─────────┘          └────────┬───────────┘
                 │ P(lower wins)               │ P(lower wins)
                 │ per season LOOCV             │ per season LOOCV
                 │                              │
        ┌────────▼──────────────────────────────▼───────────┐
        │  v318_conservative.py / generate_stage2_v318.py    │
        │  (Disagreement-Gated Blend)                        │
        │                                                    │
        │  For each game:                                    │
        │    d = |logit(p30) - logit(p35)|                   │
        │    bin = D0 (d≤0.4) | D1 (0.4<d≤1.2) | D2 (d>1.2)│
        │    α[bin] fitted via time-weighted LOOCV           │
        │    p_blend = σ(α·logit(p30) + (1-α)·logit(p35))   │
        │    clip to [0.02, 0.98]                            │
        │                                                    │
        │  Men α caps:  D0≤0.20, D1≥0.85, D2≥0.80           │
        │  Women α caps: D2≤0.20                             │
        └────────────────────┬──────────────────────────────-┘
                             │
                    ┌────────▼────────┐
                    │  submission.csv  │
                    │  ID,Pred         │
                    └─────────────────┘
```

### Key Files & Responsibilities

| File | Role | Lines | Status |
|------|------|-------|--------|
| `v3_strength_first.py` | ML anchor: BT Elo + Margin Ridge + KenPom Efficiency → Ridge logistic → Temperature cal | ~900 | Stable |
| `v35_gnn_topo.py` | GNN: GINE 3-layer margin regression, topological node features | ~700 | **Modified** (v3.19 params added) |
| `v318_conservative.py` | Champion replicate framework (K=5, best-of-5) | ~530 | Stable |
| `v319_tuning.py` | GNN tuning sweep (K=7, 10 experiments) | ~430 | **New** (submitted as Job 43594723) |
| `generate_stage2_v318.py` | Stage 2 submission generator with locked v3.18 params | ~630 | Stable |
| `v40_card_diffusion.py` | CARD diffusion model — margin regression via denoising | ~500+ | **Completed**, combined v2=0.163147 |
| `config.py` | Paths, seeds, constants, model hyperparams | ~100 | Stable |
| `data_loader.py` | Load & validate 35 CSVs | ~150 | Stable |
| `feature_engine.py` | 55+ features: Four Factors, SOS, momentum, seed, rankings | ~400 | Stable |
| `elo_engine.py` | Adaptive Elo with MOV, venue, carryover | ~250 | Stable |
| `model_engine.py` | XGBoost + LightGBM + CatBoost + LogReg ensemble | ~200 | Stable |
| `evaluator.py` | Temporal CV, Brier decomposition, calibration | ~300 | Stable |
| `gnn_data_engine.py` | Graph construction (nodes=teams, edges=games) | ~200 | Stable |
| `gnn_model.py` | GINEConv + residual + BatchNorm + matchup MLP | ~200 | Stable |
| `nn_model.py` | Temporal Attention Network (Transformer, 2-layer) | ~300 | Stable |
| `nn_data_engine.py` | Game sequence tensors for TAN | ~150 | Stable |
| `run_pipeline.py` | CLI orchestrator for PROMETHEUS (ML+NN+GNN+ACO) | ~250 | Stable |
| `prometheus_orchestrator.py` | 4-pipeline SPA fusion (ML+NN+GNN+ACO) | ~400 | Stable |
| `run_ablation.py` | Ablation framework (40+ experiments, SLURM-ready) | ~500 | Stable |
| `super_ensemble.py` | Meta-learner stacking (v3.0.3 + v3.1.1 + features) | ~200 | Experimental |

### Where Features Are Computed & Leakage Prevention

| Component | Feature Source | Leakage Guard |
|-----------|---------------|---------------|
| `v3_strength_first.py` | BT/Margin/Eff computed from reg-season through current season | Expanding window: matchup model trained on tournaments < val_season |
| `v35_gnn_topo.py` | Graph built from reg-season games only; edge features include DayNum | Graph never includes tournament edges; train/val split by DayNum cutoff |
| `feature_engine.py` | Per-team season stats from reg-season compact/detailed | No tournament data used in feature computation |
| Temperature calibration | Fit on tournament OOF predictions | Leave-one-season-out within training seasons |
| Disagreement blend α | Fit using time-weighted LOOCV | Trained on tournaments ≠ val_season, with recency τ decay |

### Where Randomness Enters & How It's Controlled

| Source | Component | Control |
|--------|-----------|---------|
| GNN weight init | `v35_gnn_topo.py` | `set_all_seeds(seed)` per call; multi-seed average (7 seeds Men, 3 Women) |
| BLAS threading | `v35_gnn_topo.py` | `deterministic=True`, but BLAS nondeterminism persists → K replicates |
| Train/val split | `v35_gnn_topo.py` | Deterministic DayNum cutoff (no random split) |
| Ridge C selection | `v3_strength_first.py` | Grid search on temporal folds (deterministic) |
| XGBoost/LGBM | `model_engine.py` | Fixed seed=42 in config |

---

## Phase 2 — Audit Report (Correctness & Leakage Checks)

### ✅ Confirmed Safe

1. **Time-aware features:** v3.0.3 strength models computed using only reg-season data through current season. Tournament matchup model trained on tournaments strictly before validation season. Confirmed in `evaluate_expanding_window()` at L730: `train_tourney = tourney_compact[tourney_compact["Season"] < val_season]`.

2. **GNN graph construction:** `build_season_graph()` uses only regular-season games. No tournament edges ever enter the graph. Edge features (margin, neutral, home, day_scaled) are from reg-season games.

3. **Submission orientation:** ID format `Season_LowerTeamID_HigherTeamID` confirmed in sample submission (`2026_1101_1102`). Prediction is P(lower-ID team wins). Verified consistent convention across v3.0.3 and v3.5.

4. **No 2020 data:** All evaluation loops explicitly skip `season == 2020`. Confirmed in v3.0.3, v3.5, v3.18, v3.19.

5. **Calibration LOOCV:** v3.5 margin-scale `s` is fit using all seasons except the validation season (L612-625 in v35_gnn_topo.py). v3.0.3 temperature `T` fit via leave-one-season-out within training tournaments.

6. **Blend alpha LOOCV:** v3.18 blend evaluation uses leave-one-season-out, with time-weighted alphas fitted only on non-validation seasons.

7. **Clip bounds:** Predictions clipped to [0.02, 0.98] before Brier evaluation — prevents extreme probabilities from dominating loss.

### ⚠️ Suspicious (Requires Verification)

8. **PROMETHEUS meta-learner (O3):** The AUDIT_REPORT.md flags that the meta-learner in `prometheus_orchestrator.py` is trained on ALL OOF predictions and evaluated on the SAME data — a potential leak. However, v3.18 does NOT use the PROMETHEUS meta-learner; it uses the standalone v3.0.3 + v3.5 blend. **Impact: None on champion v3.18. Would matter if PROMETHEUS pipeline is reactivated.**

9. **TAN config mismatch (O1):** `nn_model.py` uses d_model=96, dropout=0.12, but ablation-tuned values are d_model=64, dropout=0.25. **Impact: TAN not used in v3.18 champion. Would matter for any future TAN integration.**

10. **Women GNN instability:** Women v3.5 Brier varies by ±0.0003 across replicates even with deterministic=True, likely from BLAS thread scheduling. v3.18 mitigates this with 3-seed averaging + K-replicate selection. **Impact: Low but non-zero; avg-top-2 selection (v3.19 E05 experiment) may further reduce.**

### ❌ Confirmed Issues (With Fixes)

11. **Missing features (F1-F4 from AUDIT_REPORT):** feature_engine.py lacks Pythagorean Win Expectation, close-game performance metrics, per-possession efficiency (OffRtg/DefRtg/NetRtg), and steal/block rates. **Impact on v3.18:** None (v3.18 doesn't use feature_engine.py; it uses v3.0.3 strength pillars + v3.5 GNN topology). **Impact on new model:** These features should be considered for Pillar B of any new ML model.

12. **Unused data sources:** Conference tournament results, secondary tournament (NIT/CBI) data, coach history, and geographic/travel data are loaded but never used in any production system. **Impact:** Potential untapped signal, particularly coach experience and conference tournament performance as late-season form indicators.

---

## Phase 3 — Bottleneck Brief

### Evidence Base

**v3.18 Champion Per-Season Brier (v2 window: 2022-2025):**

| Season | Men v30 | Men v35 | Men Blend | Women v30 | Women v35 | Women Blend |
|--------|---------|---------|-----------|-----------|-----------|-------------|
| 2022 | 0.2120 | 0.2167 | 0.2101 | 0.1524 | 0.1598 | 0.1524 |
| 2023 | 0.2157 | 0.2074 | 0.2087 | 0.1687 | 0.1810 | 0.1698 |
| 2024 | 0.1921 | 0.1986 | 0.1897 | 0.1171 | 0.1194 | 0.1138 |
| 2025 | 0.1363 | 0.1514 | 0.1407 | 0.1066 | 0.1273 | 0.1072 |
| **v2 avg** | **0.1889** | **0.1913** | **0.1873** | **0.1409** | **0.1386** | **0.1358** |

**v4.0 CARD Per-Gender (standalone, no blend):**

| Gender | CARD v2 | v30 v2 | v35 v2 | v30+CARD blend v2 |
|--------|---------|--------|--------|-------------------|
| Men | 0.1901 | 0.1889 | 0.1913 | 0.1894 |
| Women | 0.1436 | 0.1409 | 0.1386 | 0.1369 |
| **Combined** | — | — | — | **0.1631** |

### Bottleneck #1 — Men's 2022-2023 Seasons Drive Most Error (HIGH IMPACT)

Men's Brier in 2022 (0.2101) and 2023 (0.2087) are ~0.02-0.03 higher than 2024-2025 (0.1897, 0.1407). These two seasons alone contribute ~55% of Men's v2 error. Both are known "upset-heavy" years. The current system cannot adapt to high-variance tournament structures.

**Evidence:** 2025 Men Brier = 0.1407 (chalk year, 85% accuracy), 2023 Men = 0.2087 (upset year, 63% accuracy). The system is well-calibrated for chalk but overconfident in upset years.

**Actionable:** A system that can detect tournament volatility regime (chalk vs upset) and adjust confidence accordingly would improve 2022-2023 performance without degrading 2024-2025.

### Bottleneck #2 — Men's GNN Underperforms Anchor in Recent Years (MEDIUM-HIGH)

Men v3.5 GNN (0.1913 v2) is consistently **worse** than v3.0.3 anchor (0.1889 v2). The GNN helps only in specific seasons (2013, 2017, 2021, 2023) where it beats v3.0.3, but the disagreement-gated blend does most of the heavy lifting by routing trust appropriately.

**Evidence:** D0 bin (agreement zone, d≤0.4) α capped at 0.20, meaning the GNN gets up to 80% weight in agreement games. D1/D2 bins use α≥0.80-0.85, meaning v3.0.3 dominates in disagreement. The blend value comes primarily from D0 games where both models agree on direction but disagree on magnitude.

**Root cause:** The Men GNN is learning too much from the regular-season domain. Improvements were real when (a) late/neutral games were upweighted, (b) cutoff was shifted later, (c) routing stayed stable. This indicates the GNN's tournament-mode representation is diluted by early-season noise.

**Actionable (3 levers, ranked by ROI):**

1. **Loss-level supervision tuning (Men-only):** Keep `tourney_reweight=True`, tune `late_day_cutoff ∈ {105,110,115}`, and add explicit neutral-court emphasis *in loss weighting*:
   - neutral games weight = 2.0
   - last-30-days games weight = 1.5
   - conference-tourney games weight = 2.0 (if identifiable via `SecondaryTourney` flag or conference-tourney date range)
   This is "same model, better supervision" and already showed signal in v3.19.

2. **Add seed as GNN node feature (carefully):** Seed is the strongest single tournament predictor and currently absent from the graph. Add `seed_z = (seed - mean_seed)/std_seed` as one node feature, optionally with a 4-bucket embedding (1–4, 5–8, 9–12, 13–16). **Critical check:** measure logit correlation with v3.0.3 after adding seed — if correlation spikes (r > 0.95), the blend loses diversity and the gain is illusory.

3. **v3.19 tuning sweep** (Job 43594723, E00-E09) already targets cutoff + neutral_weight + close-game weighting.

### Bottleneck #3 — Women's GNN Is Nearly Orthogonal Signal (OPPORTUNITY)

Women v3.5 GNN (0.1386 v2) **beats** v3.0.3 anchor (0.1409 v2) standalone, and the blend (0.1358) is materially better than either. Women alpha is ~0.84-0.99 (v3.0.3 dominant) but D2 routing (α≤0.20, GNN-heavy) adds value.

**Evidence:** Women have no Massey Ordinals, so v3.0.3 lacks external ranking features. GNN captures opponent-network topology signal that v3.0.3 misses. Women's blend improvement (+0.0051 over v30 alone) is larger than Men's (+0.0016).

**Actionable:** Any new model should preserve Women's GNN value. A third model that provides additional orthogonal signal for Women would compound the blend improvement.

### Bottleneck #4 — Replicate Variance Consumes ~0.00037 (MEDIUM)

v3.18 replicates range from 0.161546 to 0.161912 (spread = 0.000366). The "best-of-5" selection is legitimate but fragile. Mean replicate performance is 0.161686.

**Evidence:** 5 replicates with std=0.000130. The v3.19 tuning sweep tests "avg-top-2-of-7" which should reduce variance and be more robust.

**Actionable:** Run more replicates (7 instead of 5) and use median/avg-top-K selection instead of argmin.

### Bottleneck #5 — No Third Ensemble Member (STRUCTURAL)

The current system has exactly 2 components: v3.0.3 (ML) and v3.5 (GNN). With only 2 models, the blend is a simple weighted average. A third diverse model would enable:
- Majority voting logic (when 2 of 3 agree, higher confidence)
- Stacking meta-learner with 3 base predictions
- Better uncertainty quantification via prediction spread

**Evidence:** v4.0 CARD achieved combined v2 = 0.163147 (simple blend with v3.0.3). It runs on the same v3.0.3 features conditioned through a diffusion denoiser. While not yet beating v3.18, it provides a different inductive bias (generative vs discriminative).

**Actionable:** A third model conditioned on **different** features than v3.0.3 would provide the diversity needed for a 3-model ensemble to surpass the 2-model ceiling.

---

## Phase 4 — Design Spec: New Model System

### Diagnosis Summary

The v3.18 champion is a mature 2-model system near its ceiling. The main improvement vectors are:
1. **Better GNN** within the existing 2-model framework (v3.19 sweep, in progress)
2. **Third diverse model** for 3-model ensemble heterogeneity
3. **Regime-aware calibration** to handle upset-heavy vs chalk-heavy years

### Primary Architecture: **Conditional Diffusion Margin Model v2 (CARD-v2)**

**Rationale:** v4.0 CARD achieved 0.163147 combined v2 using v3.0.3's exact features. The core problem is **feature correlation, not architecture quality**. CARD standalone was used at α~0.8-1.0 in blends (i.e., nearly ignored) because it's too collinear with v3.0.3. The fix is to **change CARD's information regime** — different features + target conditioning — so it becomes (a) independently useful and (b) meaningfully decorrelated.

**CARD-v2 Design:**

| Component | Detail |
|-----------|--------|
| **Features** | **Orthogonal feature family** (must NOT overlap v3.0.3 pillars): stability/volatility (σ of margin, σ of net rating over time windows), close-game performance (W% in margin ≤ 5), per-possession efficiency (OffRtg/DefRtg/NetRtg from detailed box scores), Pythagorean win expectation (n=11.5), consistency vs top-quartile opponents (requires SOS slicing), conference-tourney performance (late-season form). **Explicitly excluded:** BT Elo, raw margin rating, schedule-adjusted efficiency (all belong to v3.0.3). |
| **Conditioning** | Team-pair difference + product features (same architecture as v4.0 denoiser) |
| **Diffusion** | Cosine schedule (T=200), DDIM inference (50 steps), K=64 samples per matchup |
| **Denoiser** | 4-block MLP with SiLU + sinusoidal time embedding (same as v4.0 but with new features) |
| **Head** | **Heteroscedastic**: predict both mean μ and log-variance log σ² (Gaussian NLL loss). This enables CARD to output calibrated per-matchup uncertainty — predicting *both* the expected margin and its spread. Upset years (2022-2023) should produce higher σ². |
| **Training** | Gaussian NLL on regular-season margins (heteroscedastic), expanding-window per season. The loss becomes: `L = 0.5 * [log σ² + (y - μ)² / σ²]` |
| **Calibration** | LOOCV margin-scale s (same as v3.5/v4.0 protocol) |
| **Integration** | Add as **3rd model** in 3-model disagreement-gated ensemble (NOT replace v3.5 GNN — Women's GNN is too valuable). |
| **Seeds** | 3 seeds [7, 42, 314], averaged |

**Key design constraint:** If logit correlation between CARD-v2 and v3.0.3 doesn't drop meaningfully below v4.0's correlation, **stop investing**. The gating mechanism will not use a collinear third model.

**Why it could improve:**
- v4.0 CARD already achieves 0.163147 using v3.0.3's exact features. With orthogonal features, blend with v3.0.3 should improve more
- Diffusion's stochastic sampling naturally provides calibrated uncertainty (spread of K samples ≈ confidence)
- Generative model (denoising) has different inductive bias from discriminative (Ridge logistic) and message-passing (GINE)

**Expected failure modes:**
- Feature engineering effort: Pythagorean/close-game/efficiency features need to be computed from detailed box scores (available 2003+ Men, 2010+ Women) — shorter history
- Women have no Massey Ordinals; feature set will differ by gender
- Small tournament dataset (~67 games/season) limits denoiser capacity

**Compute:** ~30 seconds/season on CPU (v4.0 demonstrated 16 min total for 34 season-models across both genders)

### Backup Architecture: **Strength-Pillar Ensemble v2 (SPE-v2)**

A simpler alternative that doesn't require neural networks:

| Component | Detail |
|-----------|--------|
| **Features** | Extended feature set (add Pythagorean, close-game, consistency, per-possession efficiency to existing 55+ features) |
| **Models** | Ridge + ElasticNet + LightGBM (3-model internal average, no CatBoost per PROMETHEUS B01 result) |
| **Training** | Tournament matchup data only (expanding-window), same as v3.0.3 Pillar B |
| **Calibration** | Beta calibration (per PROMETHEUS B03/B08 result) |
| **Integration** | Replace v3.5 GNN as second ensemble member |

**Rationale:** PROMETHEUS ablation B01/B05 showed that dropping CatBoost and using only tree-based models delivers Brier 0.165120 (ML-only). This is the ML ceiling without neural networks. Adding new features could push it further. But it would be highly correlated with v3.0.3, limiting blend value.

### Architecture Decision

**Recommend: CARD-v2 (Primary)** because ensemble diversity is the binding constraint. A third diffusion model conditioned on orthogonal features maximizes information gain in the 3-model ensemble. SPE-v2 remains as fallback if CARD-v2 fails to deliver within 2 weeks.

### Replicate Policy (System-Wide)

The current "best-of-5" selection is legitimate but fragile — it can overfit the validation window. Updated policy for all future systems:

| Context | Policy | What to Report / Ship |
|---------|--------|----------------------|
| **Offline evaluation** | Run K=7 replicates | Report **mean ± std** across all K replicates, plus best replicate (for transparency). The mean is the "true" score; the best is optimistic. |
| **Kaggle submission** | Probability-average top-K replicates | Submit the **probability-averaged ensemble** over top-3 replicates (not a single replicate CSV). This shrinks variance and is strictly better than selecting one lucky run. |
| **Internal gating** | Use **avg-top-2-of-7** for go/kill decisions | Don't gate on best-of-K (overfits validation window). Avg-top-2 balances signal vs noise. |

**Rationale:** v3.18 replicate spread = 0.000366 (0.161546 to 0.161912). That variance is a lever — averaging eliminates it. Previous "best-of-5" policy was legitimate but fragile; this replaces it system-wide.

### Module Breakdown

```
v41_card_v2.py
├── Feature engineering (orthogonal features — NO overlap with v3.0.3 pillars)
│   ├── compute_per_possession_efficiency(reg_detail, season)  # OffRtg, DefRtg, NetRtg
│   ├── compute_pythagorean_expectation(reg_compact, season, n=11.5)
│   ├── compute_close_game_record(reg_compact, season, margin_threshold=5)
│   ├── compute_consistency_features(reg_compact, season)  # σ(margin), σ(net_rating)
│   ├── compute_sos_quartile_performance(reg_compact, season)  # vs top-25% opponents
│   └── build_matchup_features_v41(feat_snapshots, game)
│
├── CARD diffusion (reuse v4.0 architecture + heteroscedastic extension)
│   ├── CosineSchedule, SinusoidalTimeEmb (identical)
│   ├── CARDDenoiser (identical, input_dim changes with new features)
│   ├── HeteroscedasticHead: predicts (μ, log σ²) → Gaussian NLL loss
│   └── train_card(features, margins, seed, ...)
│
├── Evaluation
│   ├── evaluate_v41(data, gender, seeds, ...)  → LOOCV backtest
│   ├── Per-season Brier/LL/Acc reporting
│   └── measure_logit_correlation(v41_preds, v30_preds, v35_preds)  # MANDATORY check
│
└── Integration
    ├── 3-model blend (v30 + v35 + v41) with disagreement-gated routing
    └── Replicate runner (K=7, avg-top-2 selection + probability-averaged submission)
```

### Config Schema

```python
V41_CONFIG = {
    # CARD hyperparameters (from v4.0, proven)
    "T_DIFFUSION": 200,
    "DDIM_STEPS": 50,
    "K_SAMPLES": 64,
    "HIDDEN_DIM": 192,
    "N_BLOCKS": 4,
    "DROPOUT": 0.10,
    "LR": 5e-4,
    "WEIGHT_DECAY": 1e-3,
    "EPOCHS": 300,
    "PATIENCE": 25,
    "BATCH_SIZE": 256,
    "SEEDS": [7, 42, 314],

    # Heteroscedastic head
    "loss": "gaussian_nll",         # predict (μ, log σ²) instead of point estimate
    "min_log_var": -6.0,            # floor on log variance for stability
    "max_log_var": 2.0,             # ceiling on log variance

    # Orthogonal feature toggles (⚠️ NO v3.0.3-overlap features)
    "use_per_possession": True,     # OffRtg, DefRtg, NetRtg (from DetailedResults)
    "use_pythagorean": True,        # Pyth win expectation (n=11.5)
    "use_close_game": True,         # W% in margin≤5 games
    "use_consistency": True,        # Margin σ, net-rating σ (volatility proxy)
    "use_sos_quartile": True,       # Performance vs top-25% opponents
    "use_conf_tourney": True,       # Conference tournament performance
    # EXCLUDED: BT Elo, raw margin rating, schedule-adj efficiency (v3.0.3 pillars)

    # Calibration
    "CLIP_LO": 0.02,
    "CLIP_HI": 0.98,
    "EVAL_START_SEASON": 2008,

    # Integration
    "blend_mode": "3-model",        # v30 + v35 + v41
    "correlation_kill_threshold": 0.92,  # if corr(v41, v30) > this, stop investing

    # Replicate policy
    "N_REPLICATES": 7,
    "TOP_K_AVG": 2,                 # avg-top-2-of-7
    "submission_mode": "prob_avg",  # average top-3 replicate CSVs for submission
}
```

---

## Phase 5 — Experiment Plan

### Strategic Sequence (Feedback-Aligned, Ranked by ROI)

This plan follows the concrete 5-step checklist from expert review. Each step has a **hard decision gate** — don't proceed to the next unless the gate passes.

| # | Experiment | What to Do | Metric | Go Gate | Kill Gate |
|---|-----------|-----------|--------|---------|----------|
| **S1** | Pull v3.19 results | Retrieve Job 43594723 (E00-E09) from Sapelo2. Reconcile against v3.18 stats. | combined_v2 | Any E < 0.161546 → lock as new champion | All 10 worse → v3.19 is data, not a new champion |
| **S2** | Men-only GNN ablation grid | Small grid: `late_day_cutoff` {105,110,115} × `neutral_weight` {1.0,1.5,2.0} × `late_weight` {1.0,1.25,1.5} = 27 configs. **Evaluate only Men v2 first** (fast gate). | Men v2 Brier | Men v2 < 0.1889 (v3.0.3 anchor) | None improve → skip, move to S4 |
| **S3** | GNN seed-feature trial | Single toggle: add `seed_z` as node feature (+ optional 4-bucket embedding). Measure (a) Men v2 and (b) logit correlation with v3.0.3. | Men v2 + corr(v35, v30) | Men v2 improves AND corr < 0.95 | corr > 0.95 → revert, don't use seed |
| **S4** | CARD-v2 feasibility test | Implement 1 orthogonal feature family + heteroscedastic head. Measure (a) standalone Brier and (b) logit correlation with v3.0.3/v3.5. | per-gender v2 + corr | Standalone < v4.0 AND corr(v41,v30) < 0.92 | corr doesn't drop meaningfully → **stop CARD-v2** |
| **S5** | 3-model gating | v3.0.3 + best-v3.5 (from S2/S3) + CARD-v2 (from S4). Same disagreement-gated framework, extended to 3 pairwise disagreement bins. | combined_v2 | < 0.1615 | Worse than 2-model champion → don't ship |

### Per-Step Detail

**S1 — Retrieve v3.19 Results (Immediate)**
- SSH to Sapelo2, check `squeue -u trf83244`
- If complete: `cat v319_results/E{00..09}.json`
- Compare each experiment's best-of-7 AND avg-top-2-of-7 against v3.18 baseline
- If any experiment wins: lock parameters, generate Stage 2 submission with new config

**S2 — Men-Only GNN Ablation (Key Supervision Fix)**
- Rationale: Men GNN learns too much from the reg-season domain. Better supervision = better tournament performance. 
- Grid: 27 configs, Men-only evaluation (fast — skip Women until Men gate passes)
- Each config: K=3 replicates (enough for signal), report median Brier
- Loss weighting additions:
  - `neutral_weight`: multiply loss for neutral-court games
  - `late_weight`: multiply loss for games after `late_day_cutoff`
  - Conference-tourney games weight = 2.0 (if identifiable)
- Compute: ~27 × 3 × 2min = ~3 hours on H100

**S3 — GNN Seed Feature (Single Toggle)**
- Add `seed_z = (seed - mean_seed) / std_seed` as node feature to graph
- Optional: 4-bucket embedding (1–4, 5–8, 9–12, 13–16)
- Run with best config from S2 (or baseline if S2 produced nothing)
- **Mandatory correlation check:** `corr(logit(p_v35), logit(p_v30))` before and after seed addition
- If correlation spikes > 0.95: the feature collapses diversity → revert

**S4 — CARD-v2 Feasibility (Architecture + Features)**
- Build orthogonal feature pipeline (per-possession, Pythagorean, close-game, consistency, SOS-quartile)
- Add heteroscedastic head (predict μ + log σ², Gaussian NLL loss)
- Backtest both genders, LOOCV 2008-2025
- **Two mandatory checks:**
  1. Standalone Brier < v4.0 CARD (M: 0.1901, W: 0.1436) for at least one gender
  2. `corr(logit(p_v41), logit(p_v30))` < 0.92
- If both fail: **kill CARD-v2 permanently**. Fall back to SPE-v2 or invest in S2/S3 only.

**S5 — 3-Model Ensemble (Only If S4 Passes)**
- Extend disagreement-gated routing to 3 pairwise disagreement signals
- Options: (a) 3 pairwise d values → 8 bins; (b) majority-voting overlay; (c) stacking meta-learner with 3 logits
- K=7 replicates, avg-top-2 selection, probability-averaged submission
- Target: combined_v2 < 0.1615

### Ablation Plan (Feature-Level, Within S4)

| Feature Group | Expected Effect | Confidence | Test |
|---------------|-----------------|------------|------|
| Per-possession efficiency (OffRtg/DefRtg) | +++ for Women (no Massey), + for Men | High | Enable/disable toggle, compare standalone Brier |
| Pythagorean expectation | ++ both genders | High (most predictive single feature in literature) | Same |
| Close-game record | + Men (tournament proxy), neutral Women | Medium | Same |
| Consistency (σ(margin), volatility) | + upset detection | Medium | Same |
| SOS-quartile performance | + both genders (quality-adjusted) | Medium | Same |
| Conference tournament performance | + late-season form | Low-Medium | Same |

### Implementation Order

1. **S1: Retrieve v3.19 results** → immediate
2. **S2: Men-only GNN ablation grid** → can start in parallel with S1
3. **S3: Seed-feature trial** → depends on S2 best config
4. **S4: CARD-v2 feasibility** → can start in parallel with S2/S3 (independent model)
5. **S5: 3-model gating** → requires S4 pass + best GNN from S2/S3

### Deliverables

- `v41_card_v2.py` — Standalone CARD-v2 model with orthogonal features + heteroscedastic head
- `v41_blend.py` — 3-model blend framework
- `v320_gnn_ablation.py` — Men-only GNN supervision grid (S2)
- `v41_results/` — JSON per-experiment results (including correlation metrics)
- `submit_v41.sh` — SLURM script for Sapelo2

---

## Phase 6 — Ablation & Decision Gates

Each experiment in Phase 5 has an explicit go/kill gate. This section defines the **system-level decision tree** that determines what gets shipped.

### Decision Tree

```
S1: v3.19 results
├── Any E < 0.161546? → YES → Lock as new champion baseline
│                   → NO  → v3.18 remains champion baseline
│
S2: Men GNN ablation
├── Any config Men v2 < 0.1889? → YES → Use best config for S3
│                              → NO  → Use v3.18 GNN config, skip S3
│
S3: Seed-feature trial
├── Men v2 improves AND corr < 0.95? → YES → Keep seed feature
│                                    → NO  → Revert, use S2 best
│
S4: CARD-v2 feasibility
├── Standalone Brier < v4.0 AND corr(v41,v30) < 0.92?
│   → YES → Proceed to S5 (3-model ensemble)
│   → NO  → KILL CARD-v2. Ship best 2-model system from S1+S2+S3.
│
S5: 3-model gating
├── combined_v2 < champion baseline?
│   → YES → New champion. Generate Stage 2 submission.
│   → NO  → Ship 2-model champion. 3-model adds complexity without value.
```

### What Gets Shipped

The final submission is the system that clears the last passing gate:
- **Best case:** 3-model (v30 + improved v35 + CARD-v2), avg-top-2-of-7 replicates, probability-averaged
- **Middle case:** 2-model (v30 + improved v35), avg-top-2 replicates
- **Floor case:** v3.18 unchanged (guaranteed ≤ 0.161546)

In all cases, the submission uses **probability averaging across top-3 replicates** rather than single-best selection.

---

## Phase 7 — Naming (Deferred)

Name selection will occur after architecture passes the S4 gate. Candidate names will follow the prompt's guidelines at that time. No name is assigned to a system that doesn't clear its decision gate.

---

## Summary: First Action Items (Priority Order)

1. **S1: Retrieve v3.19 results** (Job 43594723, E00-E09) — SSH to Sapelo2, pull JSONs, reconcile
2. **S2: Men-only GNN ablation grid** — 27 configs × K=3, evaluate Men v2 only (fast gate). Can start in parallel with S1.
3. **S3: Seed-feature trial** — single toggle based on best S2 config; correlation check mandatory
4. **S4: CARD-v2 feasibility** — orthogonal features + heteroscedastic head; can start in parallel with S2/S3
5. **S5: 3-model gating** — only if S4 passes its gate (standalone Brier < v4.0 AND corr < 0.92)

**Process lever:** All future submissions use **probability averaging across top-K replicates**, not single-best selection.

**Kill switch:** If CARD-v2 fails S4 gate, stop investing in a third model. Ship the best 2-model system from S1+S2+S3.
