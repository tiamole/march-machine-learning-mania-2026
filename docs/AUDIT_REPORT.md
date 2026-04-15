# PROMETHEUS Pipeline — Comprehensive Brier Score Audit Report

**Date:** March 7, 2026  
**Current Best Meta-Learner Brier:** 0.1649  
**Target Brier:** 0.01–0.10  
**Auditor:** PROMETHEUS Code Audit Agent

---

## Executive Summary

After a thorough analysis of all 8 critical files plus `config.py`, `data_loader.py`, and `elo_engine.py`, I identified **42 specific findings** across the pipeline. The most significant discoveries are:

1. **TANConfig mismatch** — The ablation-tuned hyperparameters in `config.py` are NOT being applied to the TAN model. The orchestrator uses `nn_model.py`'s defaults instead.
2. **Feature engineering gaps** — 6 loaded data files are never used for features. Key basketball analytics metrics (Pythagorean expectation, close-game win%, per-possession efficiency, steal/block rates) are missing.
3. **Wrong loss function for Brier** — TAN and GINE both train with BCELoss (cross-entropy), which is NOT equivalent to Brier score. MSELoss directly optimizes Brier.
4. **Temporal leakage** in NN data engine — opponent strength uses final season win%, not cumulative-to-date.
5. **Prediction alignment is broken** in CV — NN/GNN predictions are padded/truncated without ID matching, potentially misaligning predictions with labels.

---

## Data Files Inventory

### Available in `data/` (35 files):

| File | Used in Features? | Used in Pipeline? |
|------|:-:|:-:|
| Cities.csv | NO | Loaded only |
| Conferences.csv | NO | Loaded only |
| MConferenceTourneyGames.csv | NO | Loaded only |
| MGameCities.csv | NO | Loaded only |
| MMasseyOrdinals.csv | YES | Rankings |
| MNCAATourneyCompactResults.csv | YES | Training labels |
| MNCAATourneyDetailedResults.csv | NO | Loaded only |
| MNCAATourneySeedRoundSlots.csv | NO | Loaded only |
| MNCAATourneySeeds.csv | YES | Seed features |
| MNCAATourneySlots.csv | NO | Loaded only |
| MRegularSeasonCompactResults.csv | YES | Core features |
| MRegularSeasonDetailedResults.csv | YES | Four Factors |
| MSeasons.csv | NO | Loaded only |
| MSecondaryTourneyCompactResults.csv | NO | Loaded only |
| MSecondaryTourneyTeams.csv | NO | Loaded only |
| MTeamCoaches.csv | YES | Coach features |
| MTeamConferences.csv | YES | Conference strength |
| MTeams.csv | NO | Loaded only |
| MTeamSpellings.csv | NO | Loaded only |
| SampleSubmissionStage1.csv | YES | Stage 1 |
| SampleSubmissionStage2.csv | YES | Stage 2 |
| W* (14 files) | Partial | Same pattern as M* |

**6 data files loaded but NEVER used for features:** Cities, Conferences, ConferenceTourneyGames, GameCities, TourneyDetailedResults, TourneySlots/SeedRoundSlots, SecondaryTourneyResults.

---

## Finding Details by File

---

### 1. `feature_engine.py` (888 lines) — HIGHEST IMPACT

This is the most impactful area. The feature set determines the ceiling for all downstream models.

#### FINDING F1 — HIGH: Missing Pythagorean Win Expectation
**Location:** `compute_basic_season_stats()` (line ~80)  
**Issue:** No Pythagorean win expectation, one of the most predictive basketball metrics.  
**Fix:** Add `PythagWin = PF^n / (PF^n + PA^n)` where n = 11.5 for college basketball (Bill James / Dean Oliver). This has been shown in March Madness competitions to be more predictive than actual win% because it regresses out luck.

```python
# Pythagorean Win Expectation (n=11.5 for college basketball)
basic["PythagWin"] = basic["PPG"]**11.5 / (basic["PPG"]**11.5 + basic["PPG_Allowed"]**11.5)
```

#### FINDING F2 — HIGH: No Close-Game Performance Features
**Location:** `compute_basic_season_stats()`  
**Issue:** No features for performance in close games. Tournament games are disproportionately close. Teams that are good in close games (margin <= 5) perform better than their season stats suggest.  
**Fix:** Add win% in close games, OT win%, and "clutch" metrics:

```python
gl["CloseGame"] = (gl["Margin"].abs() <= 5).astype(int)
close = gl[gl["CloseGame"] == 1].groupby(["Season", "TeamID"])["Won"].agg(
    CloseWinPct="mean", CloseGames="count"
).reset_index()
```

#### FINDING F3 — HIGH: Missing Per-Possession Efficiency (Adj. Offense & Defense)
**Location:** `compute_detailed_stats()` (line ~170)  
**Issue:** Tempo is computed but per-possession efficiency (the KenPom core metric: offensive/defensive rating per 100 possessions) is NOT. This is arguably the single most important basketball metric.  
**Fix:**

```python
agg["OffRtg"] = np.where(agg["Poss"] > 0, agg["TotalScore"] / agg["Poss"] * 100, 0.0)
agg["DefRtg"] = np.where(agg["OppPoss"] > 0, agg["TotalOppScore"] / agg["OppPoss"] * 100, 0.0)
agg["NetRtg"] = agg["OffRtg"] - agg["DefRtg"]
```

#### FINDING F4 — HIGH: Steal Rate and Block Rate Aggregated But Never Output
**Location:** `compute_detailed_stats()`, line ~213-216  
**Issue:** `Stl` and `Blk` are summed in the aggregation but `StlRate` and `BlkRate` are NEVER computed or returned. The aggregated raw sums are NOT in `feature_cols` either. Complete waste of available data.  
**Fix:**

```python
agg["StlRate"] = np.where(agg["OppPoss"] > 0, agg["Stl"] / agg["OppPoss"], 0.0)
agg["BlkRate"] = np.where(agg["OppFGA"] > 0, agg["Blk"] / agg["OppFGA"], 0.0)
```

Note: `OppStl` and `OppBlk` are NOT in the current aggregation. Need to add opponent steal/block columns to the detailed game log.

#### FINDING F5 — HIGH: Conference Tournament Results Not Used
**Location:** `build_team_features()`  
**Issue:** `MConferenceTourneyGames.csv` is loaded (`ds.m_conf_tourney`) but NEVER used. Whether a team won their conference tournament is a strong signal:
- Conference tournament champions get automatic bids (often mid-major upsets)  
- Teams that lose early in conf. tourneys may have momentum issues  
**Fix:** Add binary feature `WonConfTourney` and `ConfTourneyGames`.

#### FINDING F6 — MEDIUM-HIGH: No Game-to-Game Consistency Features
**Location:** `compute_basic_season_stats()`  
**Issue:** Only `PointDiffStd` captures consistency. Missing:
- Standard deviation of score, opponent score
- Coefficient of variation of key stats
- Max winning streak, max losing streak
- Variance in eFG%, TO%, etc.  
**Fix:** Add `ScoreStd`, `eFGPctStd`, `PointDiffCV` (CoV = Std/Mean).

#### FINDING F7 — MEDIUM: No Travel/Geography Features
**Location:** N/A (absent)  
**Issue:** `Cities.csv` and `MGameCities.csv` are loaded but never used. In tournament settings, travel distance to game location can affect performance.  
**Fix:** For tournament predictions, compute distance between team's home city and tournament venue. This is medium impact because tournament games are mostly at neutral sites, but travel fatigue is real.

#### FINDING F8 — MEDIUM: No Scoring Trend Features
**Location:** `compute_momentum()` (line ~125)  
**Issue:** Momentum only captures last-10-game average win%, PPG, margin. It doesn't capture the *trend* (slope) of these metrics. A team averaging 75 PPG with an upward trend (70->80) is different from one averaging 75 PPG with a downward trend (80->70).  
**Fix:** Compute linear regression slope of scoring over last 10 games.

#### FINDING F9 — MEDIUM: SeedHistWinRate is Marginal, Not Pairwise
**Location:** `build_team_features()`, line ~613  
**Issue:** The seed feature is just the overall historical win rate for each seed number (1-16). It's NOT the pairwise seed matchup probability (e.g., P(5-seed beats 12-seed)). The `SeedMatchupOracle` IS built but only used for the marginal, not pairwise feature.  
**Fix:** Add as a matchup-level feature `SeedMatchupHistProb` = P(SeedA beats SeedB) from historical data. This should be added in `create_training_data` as a matchup feature alongside the diff features.

#### FINDING F10 — MEDIUM: Missing Secondary Tournament Data
**Location:** `build_team_features()`  
**Issue:** `MSecondaryTourneyCompactResults.csv` (NIT, CBI) is loaded but unused. Teams that played in the NIT the previous year and are now in the NCAA tournament may have different preparation.  
**Fix:** Add `PlayedNITLastYear`, `NITWinsLastYear` features.

#### FINDING F11 — LOW: No Opponent-Adjusted Features
**Location:** `compute_detailed_stats()`  
**Issue:** All efficiency stats are raw. There's no adjustment for opponent quality (adjusted offensive efficiency, adjusted defensive efficiency). Simple adjustments: multiply by (national_avg_opp_stat / team_opp_stat).

#### FINDING F12 — LOW: `build_matchup_features()` Function Is Broken
**Location:** Line ~680  
**Issue:** The function only returns `feature_cols` (a list of strings), not a DataFrame. It never actually computes matchup features. However, it doesn't appear to be called anywhere. `create_training_data()` computes its own matchup features inline.

---

### 2. `prometheus_orchestrator.py` (1338 lines)

#### FINDING O1 — CRITICAL: TANConfig Mismatch — Ablation Values Not Applied
**Location:** `__init__()` line ~225  
**Issue:** The orchestrator creates `TANConfig()` from `nn_model.py` (defaults: d_model=96, dropout=0.12, ff_dim=192, mlp_hidden=160), but `config.py`'s `NNConfig` has ablation-tuned values (d_model=64, dropout=0.25, ff_dim=128, mlp_hidden=96). The `NNConfig` from config.py is NEVER used.

```python
self.tan_cfg = tan_cfg or TANConfig()  # Uses nn_model.py defaults!
# Should use: config.py NNConfig values
```

**Impact:** The TAN is running with a model ~2.2x larger than ablation study determined was optimal, with less regularization (0.12 vs 0.25 dropout). This likely explains why TAN Brier is 0.1929 — it's overfitting.

**Fix:** Either:
1. Pass config.py's NNConfig values to TANConfig in the orchestrator
2. Update TANConfig defaults in nn_model.py to match config.py

#### FINDING O2 — HIGH: Prediction Alignment Is Broken in CV
**Location:** `_cv_fold()`, `_align_nn_to_ml()` (line ~825)  
**Issue:** `_align_nn_to_ml()` just truncates or pads with 0.5 — it does NOT match by matchup ID. The NN and ML validation sets may have DIFFERENT matchups (different teams available), so predictions can be misaligned. When NN predicts [A,B,C] but ML expects [A,C,D], the NN prediction for B gets attributed to C's label.

```python
def _align_nn_to_ml(self, nn_preds, nn_labels, ml_labels, target_size):
    if len(nn_preds) == target_size:
        return nn_preds       # <- Assumes same order!
    if len(nn_preds) > target_size:
        return nn_preds[:target_size]  # <- Just truncates!
    padded = np.full(target_size, 0.5)
    padded[:len(nn_preds)] = nn_preds  # <- Just pads!
    return padded
```

**Fix:** Alignment must be done via matchup ID: build an ID-to-prediction lookup from NN output, then map to ML's ID order.

#### FINDING O3 — HIGH: Meta-Learner Brier Is Overfit (Evaluated on Training Data)
**Location:** `step_validate()`, line ~688  
**Issue:** The meta-learner is trained on ALL OOF predictions, then evaluated on the SAME data. The reported "meta-learner Brier = 0.1649" is on training data, not a true OOF estimate. The real Brier on unseen data is likely worse.

**Fix:** Use nested temporal CV for meta-learner evaluation:
- For each meta-learner fold, hold out one season's OOF predictions
- Train meta-learner on remaining OOF predictions  
- Predict held-out fold  
- Report average across meta-folds

#### FINDING O4 — MEDIUM: NN Pretraining Disabled in CV
**Location:** `_cv_fold()`, line ~813  
**Issue:** Comment says "v2.3: A06 reverted — NN pretraining in CV caused val_brier=inf". This suggests a bug in pretraining (likely NaN in loss due to clamping or data issues), not that pretraining itself is bad. The full pipeline DOES use pretraining in `step_train_nn()`.

**Fix:** Debug the pretraining NaN issue (likely caused by the `clamp(0.001, 0.999)` followed by `BCELoss` when predictions hit the clamp boundary). Enable pretraining in CV once fixed.

#### FINDING O5 — MEDIUM: PrometheusConfig Defaults Override config.py Weights
**Location:** `PrometheusConfig.__init__()` vs `config.py PrometheusWeights`  
**Issue:** The orchestrator's `PrometheusConfig` defaults (ml=0.35, nn=0.25) differ from config.py's `PrometheusWeights` (ml=0.45, nn=0.10). When `PrometheusOrchestrator()` is called without explicit config, the un-tuned defaults are used.

#### FINDING O6 — LOW: Early Stopping Split is Random, Not Temporal
**Location:** `_cv_fold()`, line ~800  
**Issue:** `train_test_split(X_tr_fold, y_tr_fold, test_size=0.20, random_state=...)` uses random splitting. For proper temporal modeling, the early-stopping validation set should be the most recent seasons in the training fold.

---

### 3. `model_engine.py` (580 lines)

#### FINDING M1 — MEDIUM: No Learned Ensemble Weights
**Location:** `MarchMadnessEnsemble.train()`  
**Issue:** Ensemble weights are fixed [0.30, 0.30, 0.25, 0.15] for XGB/LGBM/CatBoost/LogReg. These were not optimized on validation data.  
**Fix:** Use OOF predictions from each model to learn optimal weights via constrained optimization (minimize Brier subject to weights summing to 1, all non-negative).

#### FINDING M2 — MEDIUM: BetaCalibrator Regularization Too Weak
**Location:** `BetaCalibrator.fit()`, line ~320  
**Issue:** `LogisticRegression(C=1e6, ...)` means virtually zero regularization. On small validation sets (~100 games), this calibrator can overfit drastically.  
**Fix:** Use `C=1.0` or `C=10.0` for meaningful regularization.

#### FINDING M3 — LOW: No Feature Selection
**Location:** `MarchMadnessEnsemble.train()`  
**Issue:** All features are used regardless of importance. With ~40 features on ~1200 samples, some features are likely noise.  
**Fix:** Add Boruta or recursive feature elimination, or at minimum drop features with near-zero importance.

#### FINDING M4 — LOW: No Model Diversity Techniques
**Location:** Model training functions  
**Issue:** All 3 GBDT models get the same data. No subsetting or diverse feature sets to increase ensemble diversity.

---

### 4. `nn_model.py` (965 lines) — TAN Brier = 0.1929

#### FINDING N1 — HIGH: BCELoss != Brier Score — Wrong Optimization Target
**Location:** `TANTrainer.train()`, line ~680  
**Issue:** `criterion = nn.BCELoss()` minimizes binary cross-entropy (log loss). Brier score is `Brier = (1/N) * sum((p_i - y_i)^2)`, which is MSE. These are DIFFERENT objectives:
- BCELoss = `-[y*log(p) + (1-y)*log(1-p)]` — heavily penalizes extreme wrong predictions
- Brier/MSE = `(p-y)^2` — penalizes proportional to squared error

Training with BCELoss produces well-calibrated log-loss predictions, but NOT Brier-optimal predictions.

**Fix:** Replace `nn.BCELoss()` with `nn.MSELoss()` to directly minimize Brier score:
```python
criterion = nn.MSELoss()  # Directly optimizes Brier score
```

Or use a weighted combination:
```python
loss = 0.7 * mse_loss(pred, y) + 0.3 * bce_loss(pred, y)
```

#### FINDING N2 — HIGH: Config Parameters Not Applied (see O1)
**Location:** TANConfig defaults (line ~135)  
**Issue:** As noted in O1, the ablation-tuned config.py values are never used. The TAN runs with:
- d_model=96 (should be 64) — 2.25x more parameters
- dropout=0.12 (should be 0.25) — far less regularization
- ff_dim=192 (should be 128)
- mlp_hidden=160 (should be 96)

This means the TAN is significantly over-parameterized for the dataset size (~2500 tournament games).

#### FINDING N3 — MEDIUM: No Data Augmentation (Symmetry)
**Location:** `MatchupDataset`, training loop  
**Issue:** Each matchup [A vs B, label=1] has a natural symmetric counterpart [B vs A, label=0]. Augmenting with swapped team order doubles the effective training size.  
**Fix:** During `__getitem__`, randomly swap (seq_a, seq_b) with (seq_b, seq_a) and flip label.

#### FINDING N4 — MEDIUM: No Label Smoothing
**Location:** Training loop  
**Issue:** Binary labels (0 or 1) encourage overconfident predictions. Label smoothing (e.g., 0.02 to 0.98 instead of 0 to 1) is a standard regularization technique.  
**Fix:** `labels = labels * 0.96 + 0.02` (smooth toward 0.02/0.98).

#### FINDING N5 — MEDIUM: Temperature Calibration Learned Jointly
**Location:** `TemporalAttentionNetwork.forward()`, line ~346  
**Issue:** The temperature parameter is learned during training alongside the main loss. Post-hoc temperature scaling (learned on held-out data AFTER training) is more effective because it separates calibration from discrimination.  
**Fix:** Freeze temperature during training; calibrate post-hoc on validation set.

#### FINDING N6 — LOW: Padding Mask Detection Is Fragile
**Location:** `_encode_team()`, line ~310  
**Issue:** `pad_mask = (seq.abs().sum(dim=-1) == 0)` — detects padding as all-zero rows. But if a real game happens to have all features near-zero after normalization, it would be incorrectly masked.  
**Fix:** Use a separate binary mask tensor passed alongside the sequence data.

---

### 5. `gnn_model.py` (730 lines)

#### FINDING G1 — MEDIUM: BCEWithLogitsLoss Instead of MSE
**Location:** `GINETrainer._train_impl()`, line ~390  
**Issue:** Same as N1 — using `BCEWithLogitsLoss` (cross-entropy) instead of MSELoss for Brier optimization.  
**Fix:** Use MSELoss on the sigmoid output: `loss = mse(torch.sigmoid(logits), y)`.

#### FINDING G2 — MEDIUM: 4 GINEConv Layers May Over-Smooth
**Location:** `GINEMatchupNetwork.encode_graph()`  
**Issue:** 4 layers of message passing means each node receives information from 4-hop neighbors. In a season graph with ~350 teams and ~5000 edges, this effectively makes all nodes share similar representations (over-smoothing problem).  
**Fix:** Try reducing to 2-3 layers. Monitor node embedding diversity (std across nodes).

#### FINDING G3 — LOW: Missing Edge Feature: Number of Meetings
**Location:** `gnn_data_engine.py`, edge construction  
**Issue:** Conference opponents play each other 2-3 times per season. The graph has multi-edges but no feature indicating the chronological order or total meeting count.

---

### 6. `agent_observer.py` (1204 lines)

#### FINDING A1 — HIGH: ACO Residual Learner Ignores GNN Predictions
**Location:** `_train_residual_learner()`, line ~665  
**Issue:** `base_preds = 0.5 * (ml_preds + nn_preds)`. The GNN predictions are completely ignored when computing the base prediction for residual learning. This means the residual learner hasn't seen GNN signal at all.  
**Fix:** Use `base_preds = (ml_preds + nn_preds + gnn_preds) / 3.0` or better, use the current pipeline weights.

#### FINDING A2 — MEDIUM: ResidualLearner Uses Ridge (Linear)
**Location:** `ResidualLearner.fit()`, line ~368  
**Issue:** `Ridge(alpha=10.0)` is a linear model. The residual pattern is likely non-linear (e.g., corrections needed more for 5v12 matchups than for 1v8). A gradient-boosted tree would capture these interactions.  
**Fix:** Replace with `GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.1)`.

#### FINDING A3 — LOW: ACO Heuristics Can Hurt
**Location:** `_process_single_matchup()`  
**Issue:** When the residual learner isn't fitted, heuristic corrections are applied. These add systematic bias that the meta-learner then learns on. If heuristic corrections are reliably harmful, the ACO's 25% weight degrades the overall prediction.

---

### 7. `nn_data_engine.py` (656 lines)

#### FINDING D1 — HIGH: Temporal Leakage in Opponent Strength
**Location:** `_add_opponent_strength()`, line ~185  
**Issue:** Opponent strength is computed using each team's FINAL season win%, not the cumulative win% up to the game date. This means early-season games incorrectly use end-of-season information.

```python
cumulative = gl.groupby(["Season", "TeamID"]).agg(
    total_wins=("Won", "sum"),      # <- Uses ALL games, not up-to-date
    total_games=("Won", "count"),
).reset_index()
```

**Fix:** Use cumulative rolling win%: `groupby.expanding().mean()` sorted by DayNum.

#### FINDING D2 — MEDIUM: Only 14 Per-Game Features
**Location:** `GAME_FEATURES` constant, line ~50  
**Issue:** Missing valuable per-game features that are available in detailed results:
- 3-point attempt rate (`FGA3 / FGA`)
- Assist rate (`Ast / FGM`)
- Block rate (`Blk / OppFGA`)
- Steal rate (`Stl / OppPoss`)
- Free throw shooting % (`FTM / FTA`)
- Defensive rebound % (`DR / (DR + OppOR)`)
- Personal fouls

Adding these would increase `GAME_FEATURE_DIM` from 14 to ~22.

#### FINDING D3 — LOW: Pretraining Data Deduplication Drops Games
**Location:** `create_nn_pretraining_data()`, line ~540  
**Issue:** `games.drop_duplicates(subset=["Season", "TeamA", "TeamB"], keep="last")` discards all but the final meeting between each pair. For conference opponents who play 2-3 times, this loses 50-67% of the data.

---

### 8. `gnn_data_engine.py` (504 lines)

#### FINDING GD1 — MEDIUM: Iterrows for Building Detailed Index
**Location:** `build_season_graphs()`, line ~260  
**Issue:** `for _, dr in detailed.iterrows():` is extremely slow for large DataFrames. The detailed results file can have 100K+ rows.  
**Fix:** Use vectorized indexing: `detailed.set_index(["Season", "DayNum", "WTeamID", "LTeamID"])`.

#### FINDING GD2 — MEDIUM: No Conference Tournament Games in Graph
**Location:** `build_season_graphs()`  
**Issue:** Only regular season compact results are used. Conference tournament games (`MConferenceTourneyGames.csv`) are NOT included. These games are played just before the NCAA tournament and represent the most recent form.

#### FINDING GD3 — LOW: No Temporal Edge Weighting
**Location:** Edge construction  
**Issue:** A game on DayNum 10 (November) has the same graph importance as a game on DayNum 132 (Selection Sunday). Late-season games are far more indicative of tournament readiness.

---

### 9. Cross-Cutting Issues

#### FINDING X1 — HIGH: No Tournament Round Structure Features
**Location:** Not implemented  
**Issue:** `MNCAATourneySeedRoundSlots.csv` maps seeds to expected rounds. Missing features:
- Expected round for each seed (1st, 2nd, S16, E8, F4)
- Historical win rate per round  
- Matchup-level: `(SeedA_expected_round + SeedB_expected_round) / 2` as a "game importance" feature

#### FINDING X2 — MEDIUM: No Women's Massey Ordinals / Rankings
**Location:** `feature_engine.py`, `data_loader.py`  
**Issue:** Ranking features are computed ONLY for men (`if gender == "M"`). Women's tournament predictions lack this powerful feature set entirely. The Kaggle data doesn't include women's Massey ordinals, but conference tournament results and Elo/Glicko could be strengthened for women.

#### FINDING X3 — MEDIUM: No Bayesian Seed Prior Matchup Feature
**Location:** Not implemented  
**Issue:** The most predictive single feature in March Madness is the Bayesian seed matchup prior: P(SeedA beats SeedB | historical data with prior). This should be a MATCHUP-LEVEL feature (not per-team) added alongside the Diff_ features in `create_training_data()`.

---

## Prioritized Action Plan

### Tier 1: Critical Fixes (Expected Delta Brier: -0.02 to -0.04)

| # | Finding | File | Estimated Impact |
|---|---------|------|-----------------|
| 1 | **Fix TANConfig mismatch** (O1/N2) | `prometheus_orchestrator.py` | -0.005 to -0.015 on TAN Brier |
| 2 | **Switch to MSELoss** for TAN/GINE (N1/G1) | `nn_model.py`, `gnn_model.py` | -0.005 to -0.010 |
| 3 | **Fix prediction alignment in CV** (O2) | `prometheus_orchestrator.py` | -0.005 to -0.010 |
| 4 | **Add Pythagorean Win Expectation** (F1) | `feature_engine.py` | -0.003 to -0.008 |
| 5 | **Add per-possession efficiency** (F3) | `feature_engine.py` | -0.003 to -0.008 |
| 6 | **Fix opponent strength leakage** (D1) | `nn_data_engine.py` | -0.002 to -0.005 |

### Tier 2: High-Value Additions (Expected Delta Brier: -0.01 to -0.02)

| # | Finding | File | Estimated Impact |
|---|---------|------|-----------------|
| 7 | **Add close-game win%** (F2) | `feature_engine.py` | -0.002 to -0.005 |
| 8 | **Add steal/block rates** (F4) | `feature_engine.py` | -0.001 to -0.003 |
| 9 | **Add conference tournament features** (F5) | `feature_engine.py` | -0.001 to -0.003 |
| 10 | **Add Bayesian seed matchup prior** (X3) | `feature_engine.py` | -0.002 to -0.005 |
| 11 | **Data augmentation (symmetry swap)** (N3) | `nn_model.py` | -0.002 to -0.005 |
| 12 | **Fix ACO base_preds to include GNN** (A1) | `agent_observer.py` | -0.001 to -0.003 |
| 13 | **Add more NN per-game features** (D2) | `nn_data_engine.py` | -0.001 to -0.003 |

### Tier 3: Refinements (Expected Delta Brier: -0.005 to -0.01)

| # | Finding | File | Estimated Impact |
|---|---------|------|-----------------|
| 14 | **Add consistency features** (F6) | `feature_engine.py` | -0.001 to -0.002 |
| 15 | **Game scoring trend (slope)** (F8) | `feature_engine.py` | -0.001 to -0.002 |
| 16 | **Nested CV for meta-learner** (O3) | `prometheus_orchestrator.py` | Honest evaluation |
| 17 | **Temporal early stopping split** (O6) | `prometheus_orchestrator.py` | -0.001 |
| 18 | **Label smoothing** (N4) | `nn_model.py` | -0.001 to -0.002 |
| 19 | **Post-hoc temperature calibration** (N5) | `nn_model.py` | -0.001 to -0.002 |
| 20 | **Learned ensemble weights** (M1) | `model_engine.py` | -0.001 to -0.003 |
| 21 | **Reduce GNN to 2-3 layers** (G2) | `gnn_model.py` | -0.001 to -0.002 |
| 22 | **Upgrade ResidualLearner to GBT** (A2) | `agent_observer.py` | -0.001 |
| 23 | **Conference tourney games in graph** (GD2) | `gnn_data_engine.py` | -0.001 |
| 24 | **BetaCalibrator regularization** (M2) | `model_engine.py` | -0.001 |

---

## Realistic Brier Score Projection

| Scenario | Estimated Brier |
|----------|:-:|
| Current (no changes) | 0.1649 |
| Tier 1 fixes only | ~0.14-0.145 |
| Tier 1 + Tier 2 | ~0.12-0.135 |
| All tiers | ~0.11-0.125 |
| + Hyperparameter tuning + external data | ~0.10-0.11 |

**Note:** Reaching 0.01-0.05 Brier would require near-perfect prediction accuracy (95-99% correct), which is not achievable for NCAA tournament games where upsets are frequent (~25% of games are upsets). A Brier score of 0.10-0.12 would be **elite** and competitive on the Kaggle leaderboard. The theoretical floor for this problem is approximately 0.06-0.08 given inherent game uncertainty.

---

## Quick Wins (Can Implement in <30 Minutes Each)

1. **Fix TANConfig** — Update 4 default values in `nn_model.py` to match `config.py`
2. **Switch to MSELoss** — Change 1 line in `nn_model.py` and `gnn_model.py`
3. **Add Pythagorean expectation** — Add 1 line to `compute_basic_season_stats()`
4. **Add per-possession efficiency** — Add 3 lines to `compute_detailed_stats()`
5. **Add steal/block rates** — Add 2 lines to `compute_detailed_stats()` + include in feature_cols
6. **Fix ACO base_preds** — Change 1 line in `agent_observer.py`
