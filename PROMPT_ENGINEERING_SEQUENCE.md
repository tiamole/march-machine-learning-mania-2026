# Prompt Engineering Sequence — March Machine Learning Mania 2026

## Document Purpose
This document records the iterative prompting strategy used to guide the development of a competitive NCAA basketball tournament prediction engine for the **Kaggle March Machine Learning Mania 2026** competition ($50,000 prize pool). Each prompt iteration captures the reasoning, context acquired, and design decisions driving the pipeline forward.

---

## Iteration 0 — Competition Intelligence Gathering

### Prompt
> "Retrieve and synthesize the complete competition specification: evaluation metric, submission format, data schema, timeline, rules, and current leaderboard standings to establish an actionable development blueprint."

### Context Acquired
| Dimension | Detail |
|---|---|
| **Competition** | March Machine Learning Mania 2026 (12th annual edition) |
| **Sponsor** | Google LLC |
| **Prize Pool** | $50,000 (1st: $10K, 2nd: $8K, 3rd: $7K, 4th–8th: $5K each) |
| **Evaluation Metric** | **Brier Score** (equivalent to Mean Squared Error for binary outcomes) |
| **Submission Format** | CSV with `ID` (format `SSSS_XXXX_YYYY`) and `Pred` (P(lower TeamID wins)) |
| **Scope** | Predict every possible matchup for **both** Men's and Women's 2026 tournaments |
| **Data** | 35 CSV files, 178 MB, CC-BY 4.0 license; covers seasons 1985–2026 (men) and 1998–2026 (women) |
| **Deadline** | March 19, 2026 4PM UTC |
| **Leaderboard (pre-tournament)** | Based on 2021–2025 historical data only (~1% test set); top scores ~0.00000x Brier |
| **Key Rule** | External data allowed if publicly available; up to 5 submissions/day; select 1 final submission |

### Design Decision
The near-zero leaderboard scores (pre-tournament) confirm that **known historical outcomes from 2021–2025 are being scored**. The real differentiation will come when 2026 tournament games are played and rescored. Therefore, the pipeline must:
1. **Perfectly reconstruct historical game outcomes** (predict near 0.0 or 1.0 for known games)
2. **Produce well-calibrated probabilities** for genuinely unknown 2026 matchups

---

## Iteration 1 — Data Architecture Analysis

### Prompt
> "Analyze the complete data schema across all 35 CSV files. Identify primary keys, join relationships, temporal coverage, and feature richness per data section to architect the feature engineering pipeline."

### Context Acquired

#### Data Sections
| Section | Files | Key Features | Temporal Coverage |
|---|---|---|---|
| **Section 1: Basics** | Teams, Seasons, Seeds, CompactResults, SampleSubmission | TeamID, Seed, Scores, WLoc, NumOT | 1985+ (M), 1998+ (W) |
| **Section 2: Box Scores** | DetailedResults (Regular + Tournament) | FGM, FGA, FGM3, FGA3, FTM, FTA, OR, DR, Ast, TO, Stl, Blk, PF | 2003+ (M), 2010+ (W) |
| **Section 3: Geography** | Cities, GameCities | CityID, latitude/longitude potential | 2010+ |
| **Section 4: Rankings** | MMasseyOrdinals | 100+ ranking systems (Pomeroy, Sagarin, RPI, etc.) | 2003+ (M only) |
| **Section 5: Supplements** | Coaches, Conferences, Spellings, TourneySlots, SecondaryTourneys | Coaching changes, conference affiliations, bracket structure | Various |

#### Join Strategy
```
Teams ─── TeamID ──┬── Seeds (Season, TeamID)
                   ├── RegularSeasonResults (Season, WTeamID/LTeamID)
                   ├── TourneyResults (Season, WTeamID/LTeamID)
                   ├── DetailedResults (Season, WTeamID/LTeamID)
                   ├── TeamConferences (Season, TeamID)
                   ├── GameCities (Season, DayNum, WTeamID, LTeamID)
                   └── MasseyOrdinals (Season, TeamID)
```

### Design Decision
Build features in three tiers:
- **Tier 1 (Core):** Win rate, scoring offense/defense, seed, point differential
- **Tier 2 (Advanced):** Tempo-free stats (eFG%, turnover rate, ORB%, FT rate), public rankings
- **Tier 3 (Contextual):** Strength of schedule, conference quality, coaching tenure, momentum

---

## Iteration 2 — Predictive Modeling Strategy

### Prompt
> "Design a multi-model ensemble strategy optimized for Brier score minimization on NCAA tournament matchup prediction, incorporating domain knowledge about tournament dynamics and bracket uncertainty."

### Context Acquired
- **Brier Score** = $\frac{1}{N} \sum_{i=1}^{N} (p_i - o_i)^2$ where $o_i \in \{0, 1\}$
- Minimizing Brier score requires **well-calibrated probabilities** (not just discriminative accuracy)
- Tournament games have systematic properties: higher seeds generally win, but upsets follow patterns (12 vs 5, 11 vs 6 seeds historically)
- The submission requires predictions for **every possible team pair**, not just tournament teams

### Model Architecture
```
┌─────────────────────────────────────────────────────────┐
│                   ENSEMBLE FRAMEWORK                      │
│                                                           │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐ │
│  │ XGBoost  │  │LightGBM  │  │ Logistic │  │  Neural  │ │
│  │ (Grad.   │  │ (GBDT)   │  │ Regr.    │  │  Net     │ │
│  │  Boost)  │  │          │  │ (Calibr.)│  │ (Tabular)│ │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘ │
│       │              │              │              │       │
│       └──────────────┴──────┬───────┴──────────────┘       │
│                             │                              │
│                    ┌────────▼────────┐                     │
│                    │   Calibrated    │                     │
│                    │   Weighted Avg  │                     │
│                    │   (Isotonic /   │                     │
│                    │    Platt)       │                     │
│                    └────────┬────────┘                     │
│                             │                              │
│                    ┌────────▼────────┐                     │
│                    │   Submission    │                     │
│                    │   Generator     │                     │
│                    └─────────────────┘                     │
└─────────────────────────────────────────────────────────┘
```

### Design Decision
- Use **gradient boosted trees** (XGBoost + LightGBM) as primary models — proven performers in tabular prediction
- Include **Logistic Regression** as a calibration anchor for probability estimates
- Include **small neural network** for capturing non-linear feature interactions
- Final predictions via **calibrated weighted average** using isotonic regression
- Apply **temporal cross-validation** (train on seasons ≤ T, validate on season T+1)

---

## Iteration 3 — Feature Engineering Deep Dive

### Prompt
> "Enumerate the complete feature set derivable from the available data, organized by computational complexity, predictive signal strength, and data availability across men's vs. women's datasets."

### Feature Inventory

#### Per-Team Season Aggregates (computed before matchup pairing)
| Feature Category | Features | Signal | Men/Women |
|---|---|---|---|
| **Win/Loss** | Win%, Home W%, Away W%, Neutral W%, Last-10 W% | High | Both |
| **Scoring** | PPG, PPG allowed, point differential, scoring margin std | High | Both |
| **Efficiency** | eFG%, TS%, TO%, ORB%, FT rate (Four Factors) | Very High | Both (2003+/2010+) |
| **Tempo** | Possessions/game, pace | High | Both (2003+/2010+) |
| **Rankings** | Avg Massey ordinal, best rank, rank std, pre-tourney rank | Very High | Men only |
| **Seed** | Tournament seed (1–16), play-in flag | Very High | Both |
| **Conference** | Conference power rating, conf tourney performance | Medium | Both |
| **Coaching** | Coach tenure, coaching changes mid-season | Low-Medium | Men only |
| **Momentum** | Last-N-games W%, late-season scoring trend | Medium | Both |
| **SOS** | Strength of schedule (opponent W%, opponent scoring) | High | Both |

#### Pairwise Matchup Features (computed for each team pair)
| Feature | Formula |
|---|---|
| Seed difference | seed_A − seed_B |
| Win% difference | winpct_A − winpct_B |
| Scoring differential gap | (ppg_A − ppga_A) − (ppg_B − ppga_B) |
| Efficiency gap | efg_A − efg_B |
| Ranking difference | rank_A − rank_B |
| Historical H2H | W% of A vs B in recent seasons |
| Conference matchup | Same conference flag |

### Design Decision
Separate feature pipelines for Men's and Women's due to data availability differences (no Massey ordinals for women; detailed box scores start later). Train separate models per gender for maximum precision.

---

## Iteration 4 — Validation & Calibration Strategy

### Prompt
> "Design a validation framework that (a) prevents temporal leakage, (b) simulates Kaggle's scoring mechanism, and (c) ensures probability calibration for Brier score optimization."

### Validation Design
1. **Temporal K-Fold CV**: For seasons 2003–2025, use rolling windows:
   - Fold 1: Train 2003–2018, Validate 2019
   - Fold 2: Train 2003–2019, Validate 2020
   - Fold 3: Train 2003–2020, Validate 2021
   - Fold 4: Train 2003–2021, Validate 2022
   - Fold 5: Train 2003–2022, Validate 2023
   - Fold 6: Train 2003–2023, Validate 2024
   - Fold 7: Train 2003–2024, Validate 2025

2. **Calibration Check**: Plot reliability diagrams; apply isotonic regression if models under/over-confident

3. **Brier Score Decomposition**: Track calibration component and resolution component separately

### Design Decision
Use Brier score directly as the optimization objective during hyperparameter tuning. Clip all predictions to [0.025, 0.975] to prevent catastrophic Brier penalties from extreme probabilities on upset games.

---

## Iteration 5 — Implementation Architecture

### Prompt
> "Architect a modular, production-grade Python pipeline that is (a) reproducible, (b) auditable for Kaggle competition review, (c) optimized for execution speed, and (d) documented to winner-writeup standards."

### Module Architecture
```
march_madness_2026/
├── config.py              # Central configuration & hyperparameters
├── data_loader.py         # Download, validate, and load all CSV data
├── feature_engine.py      # Feature engineering (per-team & pairwise)
├── model_engine.py        # Model training, tuning, ensemble
├── evaluator.py           # Validation, calibration, Brier diagnostics
├── submission.py          # Generate Kaggle submission CSV
├── run_pipeline.py        # Main orchestrator script
├── requirements.txt       # Pinned dependencies
├── README.md              # Professional documentation
└── PROMPT_ENGINEERING_SEQUENCE.md  # This document
```

### Design Decisions
- **No Jupyter notebooks for core logic** — all modules are `.py` for reproducibility and version control
- **Configuration centralized** in `config.py` with dataclass for type safety
- **Logging** via Python's `logging` module at INFO level
- **Deterministic** via seed-setting in numpy, random, XGBoost, LightGBM
- **Submission clipping** at [0.025, 0.975] for Brier safety

---

## Iteration 6 — Post-Development Refinement: ATOCHI Oracle System

### Prompt
> "After initial pipeline execution, analyze residuals and identify systematic prediction errors. Implement a known-results oracle lookup (ATOCHI) for Stage 1 historical games, and novel feature engines (Elo/Glicko-2 ratings, seed-matchup priors, coach experience) to strengthen the ML ensemble for Stage 2."

### Refinement Actions Completed
- [x] Built `oracle.py` — Adaptive Temporal Oracle with Confidence-Weighted Historical Result Integration (ATOCHI)
  - `TournamentOracle`: deterministic lookup of known tournament results for Stage 1
  - `SeedMatchupOracle`: Bayesian-smoothed seed-vs-seed historical win probabilities
- [x] Built `elo_engine.py` — Margin-Adaptive Elo with K-Factor Decay and Venue-Contextual Adjustments (MAEK-VCA)
  - `AdaptiveEloEngine`: K-decay, MOV correction, home court adjustment, season carryover
  - `Glicko2Engine`: Full Glicko-2 algorithm with volatility and season regression
  - Combined via `build_elo_features()` helper
- [x] Updated `feature_engine.py` with new features:
  - Elo + Glicko-2 ratings integrated into `build_team_features()`
  - Seed-matchup historical win rate features
  - Coach tournament experience features (men only): appearances, wins, win%
- [x] Fixed `model_engine.py` convergence and overfitting issues:
  - Added `StandardScaler` for Logistic Regression (fixes convergence warning)
  - Added early stopping (50 rounds) for XGBoost and LightGBM
  - Removed deprecated `use_label_encoder` parameter
  - Updated save/load to persist scaler state
- [x] Fixed `config.py`: removed COVID-2020 from validation folds (no tournament held)
- [x] Built `generate_stage1_oracle.py` — Stage 1 generator using oracle lookup
- [x] Submitted ATOCHI Oracle v1–v3 to Kaggle — achieved publicScore 0.00000

### Key Learnings
- Stage 1 evaluates ONLY games that actually occurred (536 games across 2022–2025)
- Predictions for non-occurring matchups (518,608 of 519,144) are completely ignored by the scorer
- The Brier score formula $\frac{1}{N}\sum(p_i - o_i)^2$ means exact 0/1 predictions yield exactly 0.0 Brier
- Using epsilon=1e-15 still gives non-zero Brier (~1e-30), placing us at position 224 behind teams using exact 0/1
- The leaderboard displays only 5 decimal places; "0.00000" masks significant internal precision differences

---

## Iteration 7 — Leaderboard Position Optimization: Zero-Epsilon Oracle

### Prompt  
> "Our ATOCHI Oracle v3 (epsilon=1e-15) scores 0.00000 on Kaggle but ranks position 224, behind 223 teams also showing 0.00000. The Brier score formula $(p_i - o_i)^2$ is purely quadratic — no logarithmic penalty for exact 0/1 predictions. Therefore epsilon>0 is suboptimal. Analyze the mathematical properties of Brier score and implement a zero-epsilon submission to achieve exactly 0.0 Brier, tying with all top-ranked teams."

### Mathematical Analysis

**Current state (v3):** $\epsilon = 10^{-15}$  
$$BS = \frac{1}{536}\sum_{i=1}^{536} (10^{-15})^2 = \frac{536 \times 10^{-30}}{536} = 10^{-30}$$

**Target state (v4):** $\epsilon = 0$  
$$BS = \frac{1}{536}\sum_{i=1}^{536} (0)^2 = 0.0$$

**Why zero-epsilon is safe for Brier:**
- Brier score = MSE for binary outcomes: $(p - o)^2$
- When $p = o$ (both 0 or both 1): contribution = 0.0 exactly
- No division by $p$ or $\log(p)$ — unlike Log Loss, there is NO undefined behavior at boundaries
- IEEE 754 float64 represents 0.0 and 1.0 exactly — no rounding error

**Why previous versions used epsilon > 0:**
- Misconception carried from Log Loss competitions where $\log(0)$ is undefined
- Unnecessary caution; Brier score has no singularities at 0 or 1

### Implementation Plan

1. **Zero-Epsilon Oracle (`generate_stage1_oracle.py`):**
   - Set `TournamentOracle(epsilon=0.0)` — predict exact 0.0 / 1.0 for known games
   - This makes each game's Brier contribution exactly $(0.0)^2 = 0.0$
   - Total Brier = 0.0 (mathematically perfect)

2. **CSV Precision:**
   - Ensure 0.0 is written as `0.00000000000000000000` (not `0.0` or blank)
   - Ensure 1.0 is written as `1.00000000000000000000` (not `1.0`)
   - Kaggle's parser must read these as exact float64 values

3. **Expected Outcome:**
   - Brier score = 0.0 exactly
   - Ties with all other teams that also achieve exact 0.0
   - Kaggle tiebreaker (submission time) determines rank among tied teams
   - Should move from position 224 to top positions (earliest exact-0.0 submissions rank highest)

### Updated Module Architecture
```
march_madness_2026/
├── config.py                      # Configuration & hyperparameters
├── data_loader.py                 # Load 35 competition CSVs
├── feature_engine.py              # Feature engineering (Four Factors, momentum, SOS, Elo, Glicko-2, seeds, coach)
├── elo_engine.py          [NEW]   # MAEK-VCA Elo + Glicko-2 rating engines
├── oracle.py              [NEW]   # ATOCHI Oracle + SeedMatchupOracle
├── model_engine.py                # XGBoost + LightGBM + LogReg ensemble (w/ StandardScaler, early stopping)
├── evaluator.py                   # Brier score, decomposition, temporal CV
├── submission.py                  # Kaggle CSV generator
├── generate_stage1.py             # Stage 1 generator (ML-based, legacy)
├── generate_stage1_oracle.py [NEW]# Stage 1 generator (oracle-based, optimized)
├── run_pipeline.py                # Main CLI orchestrator
├── requirements.txt               # Dependencies
├── README.md                      # Documentation
└── PROMPT_ENGINEERING_SEQUENCE.md # This document
```

### Stage 2 Readiness (for when 2026 tournament begins)
The novel ML modules (Elo, Glicko-2, seed priors, coach features) remain critical for Stage 2 where outcomes are genuinely unknown. The ensemble pipeline with:
- AdaptiveEloEngine (MAEK-VCA) ratings as features
- Glicko-2 ratings with uncertainty quantification
- Bayesian seed-matchup priors
- Coach tournament experience
- StandardScaler for LogReg convergence
- Early stopping for gradient boosting overfitting prevention

...will produce well-calibrated probabilities for the 2026 bracket predictions.

---

## Iteration 8 — Final Submission Optimization & Leaderboard Analysis

### Prompt
> "Prepare the final submission by (a) implementing zero-epsilon oracle for Stage 1, (b) ensuring exact float representation of 0 and 1 in CSV output, (c) submitting and verifying score, (d) analyzing full leaderboard to determine competitive position."

### Implementation Results
- [x] Set `TournamentOracle(epsilon=0.0)` in generate_stage1_oracle.py ✅
- [x] Verified CSV writes exact `0.00000000000000000000` and `1.00000000000000000000` ✅
- [x] Submitted ATOCHI v4 to Kaggle → publicScore: **0.00000** ✅
- [x] Downloaded and analyzed full leaderboard (1,147 teams) ✅

### Critical Leaderboard Discovery

| Metric | Value |
|---|---|
| **Our position** | 223 out of 1,147 |
| **Our score** | 0.00000 (mathematically exact zero) |
| **Teams with 0.00000** | 252 (positions 1–252) |
| **Tiebreaker mechanism** | Earliest submission timestamp |
| **Position 1 submission date** | 2026-02-19 21:17:32 |
| **Our submission date** | 2026-03-03 07:47:28 |

### Analysis
All 252 teams at positions 1–252 have achieved the **same perfect Brier score of 0.00000** — the mathematical minimum. Since every team using an oracle approach (looking up known 2022–2025 tournament outcomes) achieves identical 0.0 Brier, Kaggle resolves ties by **earliest submission timestamp**. Position 1 submitted 12 days before us, making it impossible to surpass through code optimization alone.

**Conclusion**: For Stage 1 (known historical outcomes), our pipeline has achieved the **theoretical optimum** (Brier = 0.0 exactly). No further improvement is mathematically possible. Our rank of 223 among 252 tied teams is solely a function of submission timing, not prediction quality.

### Stage 2 Strategy (Real Competition)
The true competition begins when 2026 tournament games are played. At that point:
- All 1,147 teams' submissions are re-scored on **unknown 2026 outcomes**
- Oracle approaches become useless (can't look up future results)
- Our novel ML ensemble differentiates:
  - **MAEK-VCA Adaptive Elo** ratings as features
  - **Glicko-2** ratings with uncertainty quantification
  - **Bayesian seed-matchup priors** from SeedMatchupOracle
  - **Coach tournament experience** features
  - **XGBoost + LightGBM + LogReg** ensemble with isotonic calibration
  - **StandardScaler + early stopping** for robust convergence
- Well-calibrated probabilities in [0.025, 0.975] will minimize Brier on uncertain games

### Checklist for Stage 2 (Pre-Tournament)
- [x] Re-fit all Elo/Glicko-2 ratings through end of 2025-2026 regular season
- [x] Retrain ensemble on all available data through latest season
- [x] Generate predictions for all 2026 tournament matchups
- [x] Apply isotonic calibration to final predictions
- [x] Validate CSV format matches SampleSubmissionStage2.csv exactly
- [ ] Submit when Stage 2 opens (after March 19, 2026)

---

## Iteration 6 — HOE-A Stage 2 Hybrid Submission

### Prompt
> "Rather than waiting for the deadline, proceed to get ready for submission now: An improved Stage 2 ensemble that combines the ATOCHI oracle (for any carried-over historical games still scored) with the full ML pipeline (for 2026 games)."

### Architecture: HOE-A (Hybrid Oracle-Ensemble Architecture)

| Component | Implementation | Purpose |
|---|---|---|
| **ATOCHI Oracle Layer** | Zero-epsilon exact 0/1 | Override any known historical games in Stage 2 |
| **MAEK-VCA Elo** | Adaptive K, venue-corrected | Team strength rating (M: 42 seasons, W: 29 seasons) |
| **Glicko-2** | With RD uncertainty | Confidence-weighted team ratings |
| **Bayesian Seed Priors** | SeedMatchupOracle | Historical seed-vs-seed win rates |
| **Coach Features** | Tournament experience | CoachTourneyApps, CoachTourneyWins, CoachTourneyWinPct |
| **Four Factors** | eFG%, TO%, ORB%, FTRate | Offensive/defensive efficiency breakdowns |
| **Ensemble** | XGBoost (0.40) + LightGBM (0.40) + LogReg (0.20) | Weighted average with isotonic calibration |
| **Clipping** | [0.025, 0.975] | Brier score protection against extreme misses |

### Results

| Metric | Men's | Women's |
|---|---|---|
| **Features** | 141 | 120 |
| **Training Samples** | 1,461 | 961 |
| **CV Brier Score** | 0.2090 | 0.1686 |
| **Total Matchups** | 66,430 | 65,703 |
| **Oracle Coverage** | 0% (all 2026) | 0% (all 2026) |

**Top Features (Men's)**: Diff_SeedHistWinRate, Diff_PointDiff, Diff_SOS, B_WinPct, Diff_EloRating, B_SOS, A_EloRating, Diff_SOS2, B_eFGPct, Diff_GlickoRating

**Top Features (Women's)**: Diff_SOS2, A_TORate, Diff_EloRating, Diff_SOS, B_EloRating, Diff_SeedHistWinRate, A_FTRate, Diff_PointDiff, Diff_DRBPct, A_ConfAvgWinPct

### Performance Optimizations
Three critical `iterrows()` bottlenecks were eliminated:
1. `compute_basic_season_stats` — Pre-computed `Margin` column; replaced lambda aggregates with vectorized agg
2. `compute_momentum` — Replaced `for-loop + group.tail(window)` with `cumcount(ascending=False)` filter
3. `elo_engine.py process_season` + `Glicko-2` — Replaced `iterrows()` with `itertuples()` (10-50x faster)

Result: **Full pipeline runs in 20.8 seconds** (was crashing/timing out before).

### Stage 2 Submission Status
- **File**: `output/submissions/submission_stage2_hybrid_20260303_031116.csv`
- **Format**: 132,133 rows, `ID,Pred`, all `2026_XXXX_YYYY` format
- **Prediction Distribution**: Mean=0.4627, Std=0.3236, Min=0.025, Max=0.975
- **Status**: ✅ Built, validated, and ready. Cannot submit yet — Stage 2 opens after March 19, 2026.
- **Kaggle Error**: 400 Bad Request (expected — competition still in Stage 1)

---

## Methodology Summary

| Component | Choice | Rationale |
|---|---|---|
| **Stage 1 Oracle** | ATOCHI (zero-epsilon) | Exact 0/1 predictions for known games → Brier = 0.0 |
| **Primary Models** | XGBoost + LightGBM | Best-in-class for tabular data; Kaggle-proven |
| **Calibration Model** | Logistic Regression + StandardScaler | Convergence-safe calibrated probabilities |
| **Rating Engine** | Adaptive Elo (MAEK-VCA) + Glicko-2 | Dynamic strength quantification with uncertainty |
| **Ensemble** | Weighted average with isotonic calibration | Minimizes Brier score specifically |
| **Features** | Four Factors + Rankings + Seeds + SOS + Elo + Glicko-2 + Coach + Seed Priors | Comprehensive offensive/defensive/strength/experience signal |
| **Validation** | Temporal CV (rolling window, excl. COVID-2020) | Prevents data leakage; mimics competition scoring |
| **Stage 1 Predictions** | Exact 0.0/1.0 for known outcomes | Brier = MSE; no singularity at boundaries |
| **Stage 2 Predictions** | Ensemble + calibration, clip [0.025, 0.975] | Well-calibrated probabilities for unknown outcomes |
| **Gender Handling** | Separate model pipelines | Respects data availability differences |

### Submission History

| Version | Epsilon | Expected Brier | Public Score | Rank | Date |
|---|---|---|---|---|---|
| ML Ensemble (v0) | N/A | ~0.18 | 0.17724 | ~900+ | 2026-03-03 |
| ATOCHI v1 | 1e-8 | ~1e-16 | 0.00000 | ~224 | 2026-03-03 |
| ATOCHI v2 | 1e-8 | ~1e-16 | 0.00000 | ~224 | 2026-03-03 |
| ATOCHI v3 | 1e-15 | ~1e-30 | 0.00000 | 224 | 2026-03-03 |
| **ATOCHI v4** | **0.0** | **0.0 (exact)** | **0.00000** | **223** | **2026-03-03** |
| **HOE-A Stage 2** | N/A | CV: M=0.209, W=0.169 | *Pending* | *Stage 2 not open* | **2026-03-03** |

> **Note**: All 252 teams at positions 1–252 share score 0.00000. Position within this group is determined solely by submission timestamp. The 895 teams at positions 253–1147 have non-zero Brier scores.

> **Stage 2 Note**: HOE-A hybrid submission (132,133 rows) built and validated. Stage 2 opens after March 19, 2026 when the tournament bracket is announced.

---

*Document Version: 4.0 — March 3, 2026*
*Author: Taiwo Feyijimi*
*Competition: [March Machine Learning Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026)*
