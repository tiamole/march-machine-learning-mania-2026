# Strategy: Targeting Brier 0.1000–0.1100

**Date:** 2026-03-11  
**Current Best:** 0.1648 (PROMETHEUS v2.0 Kaggle LB) / 0.1654 (v3.0.3 OOF)  
**Target:** 0.1000–0.1100 (Combined OOF Brier)  
**Gap:** ~0.060 (36–39% reduction)

---

## 1. Reality Check & Theoretical Bounds

### Irreducible Brier Score

For NCAA tournament prediction, the **irreducible Brier** (Bayes-optimal, perfectly calibrated oracle) is:

$$\text{Brier}_{\min} = \frac{1}{N}\sum_{i=1}^N p_i^*(1-p_i^*)$$

where $p_i^*$ is the **true** win probability for game $i$. Estimated range:

| Tournament Profile | Estimated Irreducible Brier |
|---|---|
| Chalk-heavy year (e.g., 2025) | 0.10–0.12 |
| Average year | 0.12–0.14 |
| Upset-heavy year (e.g., 2023) | 0.14–0.17 |
| **Weighted average (2019–2025)** | **0.12–0.14** |

### Per-Fold Evidence

The system ALREADY achieves near-target scores on easy folds:

| Fold | Current Brier | Status |
|---|---|---|
| W_2025 | 0.1129 | ✅ IN TARGET |
| W_2024 | 0.1213 | 🔶 Near target |
| M_2025 | 0.1446 | ❌ Gap: 0.035 |
| W_2022 | 0.1561 | ❌ Gap: 0.046 |
| M_2024 | 0.2015 | ❌ Gap: 0.095 |
| W_2023 | 0.1889 | ❌ Gap: 0.080 |
| M_2022 | 0.2111 | ❌ Gap: 0.101 |
| M_2023 | 0.2196 | ❌ Gap: 0.110 |

**Key insight:** The target is achievable ONLY if we can dramatically improve performance on hard years (2022–2024 Men, 2023 Women). These years had many upsets — improving on them requires either better upset prediction or accepting that these are noise-floor years.

### Realistic Projection

| Improvement Tier | Expected Brier | Probability |
|---|---|---|
| All optimizations (Tier 1–4) | 0.140–0.150 | High (70%) |
| + Super-ensemble synthesis | 0.130–0.140 | Medium (40%) |
| + Novel data/features | 0.120–0.130 | Low (20%) |
| + Oracle-level upset prediction | 0.100–0.110 | Very low (5%) |

**For 2026 specifically:** If 2026 is a predictable year (like 2025), achieving 0.10–0.11 on that single year is plausible with a well-optimized system.

---

## 2. Highest-Impact Strategies (Ranked by Expected Gain)

### STRATEGY 1: Super-Ensemble Synthesis (Expected: -0.010 to -0.020)

**Concept:** Create a "meta-PROMETHEUS" that treats PROMETHEUS v2.x, v3.0.3, v3.1.1, and v3.1.2a as four diverse base systems, then stacks them with a new meta-learner.

**Why this is #1:** The systems have fundamentally different architectures:
- PROMETHEUS: 10-model ML ensemble + Transformer + GNN + ACO
- v3.0.3: BT-Elo + Margin Rating + Adj. Efficiency + Ridge Logistic
- v3.1.1: Game-level LightGBM on 100K+ regular-season games
- v3.1.2a: Logit-space blend of v3.0.3 + v3.1.1

Different error patterns → ensemble diversity → fusion gain.

**Implementation:**
```
1. Collect OOF predictions from all 4 systems (same temporal folds)
2. Stack: LogReg/Ridge on [logit(PROM), logit(v303), logit(v311), logit(v312a)]
3. Expected Brier: min(individual) - 0.005 to -0.015
```

**Status:** New development needed. Requires harmonizing fold definitions across systems.

---

### STRATEGY 2: Game-Level Training Integration (Expected: -0.005 to -0.015)

**Concept:** Train PROMETHEUS ML ensemble on **regular-season games** (not just tournament), then calibrate/fine-tune on tournament data.

**Why:** Currently trains on ~2,600 Men / ~1,700 Women tournament games. Adding ~40K regular-season games per gender dramatically increases signal. The v3.1.1 approach does this but with a simpler model — doing it with the full PROMETHEUS feature set should be stronger.

**Implementation:**
```
1. feature_engine.py: Add create_regular_season_training_data()
2. model_engine.py: Pre-train trees on regular season, fine-tune on tournament
3. Calibrate predictions on tournament OOF data
```

**Risk:** Regular-season games have different dynamics than tournament games (home advantage, rest days, motivation). Need careful domain adaptation.

---

### STRATEGY 3: Fix NN Pipeline Contribution (Expected: -0.005 to -0.010)

**Concept:** Transform NN from a liability (negative meta-coefficient) to a positive contributor. The NN currently achieves Brier 0.1929 — worse than simple seed baseline. This is wasted diversity.

**Root Causes:**
1. Transformer architecture too complex for 35-timestep game sequences
2. Pretraining on synthetic data may not transfer well
3. Small training data per fold (~200–400 games)

**Fix Options (try in order):**
```
A. Replace TAN with TabNet or MLP — simpler architectures for tabular data
B. FocalLoss instead of BCE — helps with hard-to-classify games
C. Label smoothing (0.05–0.10) — reduces overconfidence
D. Knowledge distillation from ML ensemble — train NN to mimic ML predictions
E. Increase dropout to 0.30–0.35 — extreme regularization for small data
```

---

### STRATEGY 4: Calibration Optimization (Expected: -0.003 to -0.008)

**Concept:** Brier = Calibration Error + Discrimination. Even with perfect discrimination, poor calibration wastes Brier score.

**Current Issues:**
- BetaCalibrator damages Men's Brier by +0.037 (already reverted to temp scaling)
- Temperature scaling is conservative (only 1 parameter)
- Meta-learner clip at [0.025, 0.975] may be too tight or too loose

**Fix Options:**
```
A. Venn-Abers calibration — guaranteed well-calibrated (multi-probability formulation)
B. Conformal prediction — exact coverage guarantees
C. Platt scaling with log-loss optimization on OOF (separate cal fold)
D. Per-archetype calibration: different T for high-seed, mid-seed, low-seed matchups
E. Optimize clip bounds per gender: Men might need [0.03, 0.97], Women [0.02, 0.98]
```

---

### STRATEGY 5: Feature Engineering Expansion (Expected: -0.003 to -0.010)

**Concept:** Add features that capture dimensions the current 55 features miss.

**High-Value New Features:**
```
A. Vegas-derived features (if allowed by competition rules):
   - Historical closing spreads/moneylines as features
   - Market-implied probabilities

B. Pace-adjusted stats:
   - Possessions per game (tempo)
   - All stats normalized to per-100-possessions

C. Opponent-quality-adjusted stats:
   - SOS-weighted offensive/defensive ratings
   - Quality wins (wins vs top-25, vs top-50)

D. Trajectory features:
   - Team Win% trend (improving/declining through season)
   - Rating momentum (last 5 games vs season average)
   - Late-season wins vs early-season wins

E. Matchup-specific features:
   - Style compatibility (fast team vs slow team → history)
   - Conference cross-matchup history
   - Experience vs athleticism mismatches (from box scores)

F. Tournament-specific features:
   - Round number (1st round vs Sweet 16 dynamics differ)
   - Rest days between games
   - Travel distance (geographic bracket effects)
```

---

### STRATEGY 6: Advanced Stacking Architecture (Expected: -0.002 to -0.005)

**Concept:** Replace single LogReg meta-learner with more sophisticated stacking.

**Options:**
```
A. Bayesian Model Averaging:
   - Weight each system by posterior model probability
   - Naturally handles uncertainty

B. Stacking with target encoding:
   - Add seed_diff archetype, conference, round as meta-features
   - Learn "trust ML more for chalk, trust ACO more for upsets"

C. Multi-level stacking:
   - Level 1: Within-system blending (ML models, NN, GNN)
   - Level 2: Cross-system stacking (PROMETHEUS + v3.x)
   - Level 3: Calibration layer

D. Quantile-based stacking:
   - Predict P(win) as median of posterior distribution
   - Use quantile regression for uncertainty
```

---

### STRATEGY 7: Upset-Specific Modeling (Expected: -0.003 to -0.008)

**Concept:** The bulk of Brier error comes from ~30% of games that are upsets (lower seed wins). Build specialized upset detection.

**Implementation:**
```
A. Two-model approach:
   - Model 1: P(upset occurs) — binary classifier on seed_diff > threshold
   - Model 2: P(team A wins | upset occurred)
   - Blend: P(A) = P(A|no upset)*P(no upset) + P(A|upset)*P(upset)

B. Features predictive of upsets:
   - Massey rating difference vs seed difference (quality mismatch)
   - Team experience (tournament appearances, Final Four experience)
   - Coach tournament experience
   - Late-season form (hot team with bad seed = upset candidate)

C. ACO refinement:
   - Currently max_correction=0.15 — may be too blunt
   - Per-matchup correction based on upset probability
```

---

### STRATEGY 8: Ensemble Diversity Maximization (Expected: -0.002 to -0.005)

**Concept:** The 10-model ML ensemble may have high correlation → limited diversity gain. Maximize diversity.

**Options:**
```
A. Add fundamentally different model families:
   - k-NN (instance-based, very different error profile)
   - Gaussian Process (Bayesian, calibrated by construction)
   - RuleFit (interpretable, different inductive bias)

B. Feature subset ensembling:
   - Train 5 models on 5 random feature subsets (50% each)
   - Diversity from different feature perspectives

C. Negative correlation learning:
   - Train models to explicitly disagree on uncertain games
   - NCL penalty: minimize MSE + λ*correlation_with_other_models
```

---

## 3. Execution Roadmap

### Phase 1: Quick Wins (Days 1–3) — Expected: 0.165 → 0.150

| # | Task | Expected Δ | Effort | Environment |
|---|---|---|---|---|
| 1.1 | Build super-ensemble (PROMETHEUS + v3.0.3 + v3.1.1) | -0.008 | Medium | Local |
| 1.2 | Optimize meta-learner regularization (C sweep) | -0.002 | Low | Local |
| 1.3 | Per-gender clip bound optimization | -0.001 | Low | Local |
| 1.4 | Run ablation A05 (GNN v2.0 revert) — ALREADY DONE | 0 | Done | — |
| 1.5 | Run ablation A04 (early stopping) — ALREADY DONE | 0 | Done | — |

### Phase 2: NN Fix + Calibration (Days 4–7) — Expected: 0.150 → 0.140

| # | Task | Expected Δ | Effort | Environment |
|---|---|---|---|---|
| 2.1 | Replace TAN with TabNet or simple MLP | -0.005 | High | Sapelo2 |
| 2.2 | Implement Venn-Abers calibration | -0.003 | Medium | Local |
| 2.3 | Label smoothing + FocalLoss for all pipelines | -0.002 | Medium | Sapelo2 |
| 2.4 | Per-archetype calibration (by seed bucket) | -0.002 | Medium | Local |

### Phase 3: Training Data Expansion (Days 8–12) — Expected: 0.140 → 0.130

| # | Task | Expected Δ | Effort | Environment |
|---|---|---|---|---|
| 3.1 | Game-level pretraining for ML ensemble | -0.005 | High | Sapelo2 |
| 3.2 | Add trajectory/momentum features | -0.003 | Medium | Local |
| 3.3 | Add quality-win features | -0.002 | Medium | Local |

### Phase 4: Upset Modeling + Polish (Days 13–17) — Expected: 0.130 → 0.120

| # | Task | Expected Δ | Effort | Environment |
|---|---|---|---|---|
| 4.1 | Build upset probability model | -0.005 | High | Sapelo2 |
| 4.2 | Multi-level stacking | -0.003 | Medium | Local |
| 4.3 | Seed stability (multi-seed averaging) | -0.002 | Medium | Sapelo2 |

### Phase 5: Final Push (Days 18–25) — Expected: 0.120 → 0.110?

| # | Task | Expected Δ | Effort | Environment |
|---|---|---|---|---|
| 5.1 | Vegas line features (if competition allows) | -0.005 | High | Local |
| 5.2 | Full hyperparameter sweep (Optuna) | -0.003 | High | Sapelo2 |
| 5.3 | Final super-ensemble with all systems | -0.002 | Medium | Local |

---

## 4. Priority 1 Implementation: Super-Ensemble

The single highest-ROI task is building the super-ensemble. Here's the design:

### Architecture

```
                    ┌──────────────────────┐
                    │   Super Meta-Learner │
                    │   (Ridge, α sweep)    │
                    └──────────┬───────────┘
                               │
            ┌──────────┬───────┴──────┬──────────┐
            │          │              │          │
    ┌───────┴───┐  ┌───┴────┐  ┌─────┴─────┐  ┌─┴──────────┐
    │ PROMETHEUS│  │ v3.0.3 │  │  v3.1.1   │  │  v3.1.2a   │
    │  (meta)   │  │strength│  │ game-lvl  │  │   blend    │
    └───────────┘  └────────┘  └───────────┘  └────────────┘
```

### Input Features (per matchup)

```python
features = [
    logit(p_prometheus),     # PROMETHEUS meta-learner output
    logit(p_v303),           # v3.0.3 strength-first
    logit(p_v311),           # v3.1.1 game-level
    logit(p_v312a),          # v3.1.2a blend
    |p_prom - p_v303|,       # cross-system disagreement
    |p_prom - p_v311|,
    seed_diff,               # archetype
]
```

### Evaluation Protocol

Same temporal expanding-window CV as PROMETHEUS:
- Train super-meta on OOF predictions from all systems for seasons < Y
- Predict season Y
- Combined Brier across all folds

### Expected Benefit

If the 4 systems have **correlation ρ ≈ 0.85** (different architectures should give this), then:

$$\text{Brier}_{\text{ensemble}} \approx \text{Brier}_{\text{best}} - (1-\rho) \cdot \text{spread}$$

With spread ~0.02 and ρ~0.85: improvement ≈ 0.003–0.010.

---

## 5. Key Metrics to Track

For every experiment, track:

| Metric | Baseline | Target |
|---|---|---|
| Combined OOF Brier (12 folds) | 0.1671 | < 0.1100 |
| Men OOF Brier (6 folds) | ~0.195 | < 0.1400 |
| Women OOF Brier (6 folds) | ~0.142 | < 0.1000 |
| Stage 1 Brier (8 folds) | 0.1695 | < 0.1200 |
| Worst fold Brier | 0.2196 | < 0.1800 |
| Calibration ECE | ~0.04 | < 0.02 |

---

## 6. Critical Success Factors

1. **Ensemble diversity is king** — adding systems with different error patterns matters more than optimizing any single system
2. **Calibration is free Brier** — a well-calibrated model with worse discrimination can beat a miscalibrated model with better discrimination
3. **Don't overfit the meta-learner** — only ~800 OOF games; keep meta-learner simple (Ridge/LogReg)
4. **Test on hard years** — 2023 Men is the acid test. If you can't improve there, the change is fragile
5. **Upset prediction is the frontier** — beyond ~0.13 Brier, the remaining error is almost entirely from upsets that are inherently unpredictable
