"""
Adversarial Coach Observer (ACO) — PROMETHEUS Framework
========================================================
Patent-Pending: An agentic AI pipeline that observes, reasons about,
and corrects predictions from the ML Ensemble and Neural Network pipelines.

The ACO operates in three phases:
  1. OBSERVE — Analyze predictions from ML and NN pipelines, identify
     anomalies, biases, and patterns of historical failure.
  2. REASON  — Apply domain-specific tournament reasoning heuristics
     (upset detection, conference bias, seed-matchup corrections).
  3. CORRECT — Produce adjusted predictions with confidence scores
     and arbitration weights for the unified PROMETHEUS output.

This pipeline is purely algorithmic (no external API calls) and operates
on historical tournament patterns, seed-matchup statistics, and
pipeline prediction diagnostics.

Key innovations:
  1. Adversarial bias detector for systematic over/under-confidence
  2. Tournament archetype classifier (chalk/upset-prone/coin-flip)
  3. Pipeline disagreement arbitrator with confidence weighting
  4. Coach correction engine with domain-specific tournament rules

Author  : Taiwo Feyijimi
Date    : March 2026
License : MIT
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_loader import DataStore, parse_seed
from config import RANDOM_SEED, CURRENT_SEASON

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ACOConfig:
    """Adversarial Coach Observer hyperparameters."""
    # Bias detection
    calibration_bins: int = 10         # Number of calibration histogram bins
    overconfidence_threshold: float = 0.03  # Bias beyond which correction triggers

    # Upset detection
    historical_upset_weight: float = 0.25   # Weight for historical upset rate
    momentum_upset_boost: float = 0.10      # Max extra probability for momentum

    # Disagreement arbitration
    disagreement_penalty: float = 0.15  # Max shift when pipelines disagree
    agreement_bonus: float = 0.05       # Max shift when pipelines strongly agree

    # Prediction clipping (same as ensemble)
    clip_low: float = 0.025
    clip_high: float = 0.975

    # Correction limits (agent never shifts more than this)
    max_correction: float = 0.15

    # Confidence weighting
    min_confidence: float = 0.3
    max_confidence: float = 1.0

    seed: int = RANDOM_SEED


# ═══════════════════════════════════════════════════════════════════════════════
# Tournament Archetype Classifier
# ═══════════════════════════════════════════════════════════════════════════════

class ArchetypeClassifier:
    """Classifies each matchup into tournament archetypes.

    Archetypes determine how the ACO should weight its corrections:
    - CHALK   : Strong favorite expected (seed diff ≥ 8, e.g., 1v16, 2v15)
    - UPSET   : Historically upset-prone (e.g., 5v12, 6v11, 7v10, 8v9)
    - BALANCED: Toss-up range (seed diff ≤ 3)
    - ELITE   : Both teams seeded 1-4 (e.g., Final Four matchups)
    """

    UPSET_PRONE_MATCHUPS = {
        (5, 12), (6, 11), (7, 10), (8, 9),
        (4, 13), (3, 14),  # Occasional upsets
    }

    CHALK_MIN_DIFF = 8  # Seed difference threshold

    def __init__(self):
        self._seed_upset_rates: Dict[Tuple[int, int], float] = {}

    def fit(
        self,
        tourney_results: pd.DataFrame,
        tourney_seeds: pd.DataFrame,
    ):
        """Learn historical upset rates per seed matchup."""
        if tourney_results is None or tourney_seeds is None:
            return

        seeds = tourney_seeds.copy()
        seeds["SeedNum"] = seeds["Seed"].apply(lambda s: int(s[1:3]))
        seed_lookup = seeds.set_index(["Season", "TeamID"])["SeedNum"].to_dict()

        matchup_stats = {}  # (lower_seed, higher_seed) → [upsets, total]

        t_seasons = tourney_results["Season"].values
        t_winners = tourney_results["WTeamID"].values
        t_losers = tourney_results["LTeamID"].values

        for i in range(len(t_seasons)):
            season = t_seasons[i]
            w_seed = seed_lookup.get((season, t_winners[i]))
            l_seed = seed_lookup.get((season, t_losers[i]))

            if w_seed is None or l_seed is None:
                continue

            seed_a = min(w_seed, l_seed)
            seed_b = max(w_seed, l_seed)
            key = (seed_a, seed_b)

            if key not in matchup_stats:
                matchup_stats[key] = [0, 0]

            matchup_stats[key][1] += 1  # total games
            if w_seed > l_seed:
                matchup_stats[key][0] += 1  # upset (worse seed won)

        for key, (upsets, total) in matchup_stats.items():
            # Laplace-smoothed upset rate
            self._seed_upset_rates[key] = (upsets + 1) / (total + 2)

        logger.info("Archetype classifier fitted on %d matchup types.", len(matchup_stats))

    def classify(
        self,
        seed_a: int,
        seed_b: int,
    ) -> Tuple[str, float]:
        """Classify a matchup.

        Parameters
        ----------
        seed_a, seed_b : int
            Seed numbers for TeamA and TeamB.

        Returns
        -------
        archetype : str
            One of 'CHALK', 'UPSET', 'BALANCED', 'ELITE'.
        upset_rate : float
            Historical upset rate for this seed matchup.
        """
        low_seed = min(seed_a, seed_b)
        high_seed = max(seed_a, seed_b)
        diff = high_seed - low_seed
        upset_rate = self._seed_upset_rates.get((low_seed, high_seed), 0.25)

        if low_seed <= 4 and high_seed <= 4:
            return "ELITE", upset_rate

        if diff <= 3:
            return "BALANCED", upset_rate

        if (low_seed, high_seed) in self.UPSET_PRONE_MATCHUPS:
            return "UPSET", upset_rate

        if diff >= self.CHALK_MIN_DIFF:
            return "CHALK", upset_rate

        return "BALANCED", upset_rate

    def get_upset_rate(self, seed_a: int, seed_b: int) -> float:
        """Get historical upset rate for a seed matchup."""
        key = (min(seed_a, seed_b), max(seed_a, seed_b))
        return self._seed_upset_rates.get(key, 0.25)


# ═══════════════════════════════════════════════════════════════════════════════
# Calibration Bias Detector
# ═══════════════════════════════════════════════════════════════════════════════

class BiasDetector:
    """Detects systematic prediction biases across calibration bins.

    Analyzes historical predictions to find:
    - Overconfidence (predicted probabilities too extreme)
    - Underconfidence (probabilities too centered around 0.5)
    - Directional bias (systematically favoring favorites/underdogs)
    """

    def __init__(self, n_bins: int = 10, threshold: float = 0.03):
        self.n_bins = n_bins
        self.threshold = threshold
        self._bin_corrections: np.ndarray = np.zeros(n_bins)
        self._global_bias: float = 0.0
        self._is_fitted = False

    def fit(
        self,
        predictions: np.ndarray,
        actuals: np.ndarray,
    ):
        """Identify calibration biases from historical predictions.

        Parameters
        ----------
        predictions : (N,) predicted probabilities
        actuals : (N,) binary outcomes
        """
        if len(predictions) < 30:
            logger.info("BiasDetector: insufficient data (%d), skipping.", len(predictions))
            return

        bin_edges = np.linspace(0, 1, self.n_bins + 1)

        for i in range(self.n_bins):
            mask = (predictions >= bin_edges[i]) & (predictions < bin_edges[i + 1])
            if mask.sum() < 5:
                self._bin_corrections[i] = 0.0
                continue

            avg_pred = predictions[mask].mean()
            avg_actual = actuals[mask].mean()
            bias = avg_actual - avg_pred  # positive = underconfident

            if abs(bias) > self.threshold:
                # Correction = partial adjustment toward actual rates
                self._bin_corrections[i] = bias * 0.5  # Conservative 50% correction
            else:
                self._bin_corrections[i] = 0.0

        self._global_bias = float(actuals.mean() - predictions.mean())
        self._is_fitted = True

        n_biased = int(np.sum(np.abs(self._bin_corrections) > 0))
        logger.info("BiasDetector fitted: %d/%d bins need correction, global_bias=%.4f",
                    n_biased, self.n_bins, self._global_bias)

    def get_correction(self, prediction: float) -> float:
        """Get the calibration correction for a prediction.

        Parameters
        ----------
        prediction : float in [0, 1]

        Returns
        -------
        correction : float (additive adjustment)
        """
        if not self._is_fitted:
            return 0.0

        bin_idx = int(prediction * self.n_bins)
        bin_idx = min(bin_idx, self.n_bins - 1)
        return float(self._bin_corrections[bin_idx])


# ═══════════════════════════════════════════════════════════════════════════════
# Momentum Analyzer
# ═══════════════════════════════════════════════════════════════════════════════

class MomentumAnalyzer:
    """Analyzes late-season momentum patterns.

    Teams entering the tournament on winning streaks or with improving
    metrics have historically outperformed their seeds. This analyzer
    quantifies that momentum signal.
    """

    def __init__(self, window: int = 10):
        self.window = window
        self._team_momentum: Dict[Tuple[int, int], float] = {}  # (season, team_id) → score

    def compute_momentum(
        self,
        reg_results: pd.DataFrame,
        season: int,
    ) -> Dict[int, float]:
        """Compute momentum scores for all teams in a season.

        Momentum = (weighted recent win% - season win%) normalized to [-1, 1].
        Positive = improving, Negative = declining.

        Parameters
        ----------
        reg_results : pd.DataFrame
            Regular season compact results.
        season : int

        Returns
        -------
        dict : team_id → momentum_score in [-1, 1]
        """
        if reg_results is None or reg_results.empty:
            return {}

        season_data = reg_results[reg_results["Season"] == season].copy()
        if season_data.empty:
            return {}

        # Build team game logs
        w = season_data[["DayNum", "WTeamID"]].copy()
        w.columns = ["DayNum", "TeamID"]
        w["Won"] = 1

        l = season_data[["DayNum", "LTeamID"]].copy()
        l.columns = ["DayNum", "TeamID"]
        l["Won"] = 0

        gl = pd.concat([w, l]).sort_values(["TeamID", "DayNum"])

        momentum = {}
        for team_id, group in gl.groupby("TeamID"):
            wins = group["Won"].values
            if len(wins) < 5:
                momentum[int(team_id)] = 0.0
                continue

            season_win_pct = wins.mean()

            # Last N games with recency weighting
            recent = wins[-self.window:]
            weights = np.linspace(0.5, 1.5, len(recent))
            recent_win_pct = np.average(recent, weights=weights)

            # Normalized momentum
            raw_momentum = recent_win_pct - season_win_pct
            momentum[int(team_id)] = float(np.clip(raw_momentum, -1.0, 1.0))

            self._team_momentum[(season, int(team_id))] = momentum[int(team_id)]

        return momentum

    def get_momentum(self, season: int, team_id: int) -> float:
        """Get pre-computed momentum score."""
        return self._team_momentum.get((season, team_id), 0.0)


# ═══════════════════════════════════════════════════════════════════════════════
# ACO Residual Learner
# ═══════════════════════════════════════════════════════════════════════════════

class ResidualLearner:
    """Trained residual corrector that replaces heuristic ACO corrections.

    Instead of rule-based bias/upset/momentum adjustments, this learns
    the optimal correction from historical out-of-fold predictions.

    Features:
        - Seed difference (favorite strength)
        - Absolute seeds (a, b)
        - Base prediction (ML+NN+GNN average)
        - Pipeline disagreement |ML - NN|
        - Momentum difference
        - Base prediction in logit space
        - Base prediction squared (capture non-linearity near 0.5)

    Target:
        - Residual = actual_outcome - base_pred

    Correction:
        - corrected_pred = clip(base_pred + alpha * predicted_residual)
    """

    def __init__(self, alpha: float = 0.5, clip_low: float = 0.025, clip_high: float = 0.975):
        self.alpha = alpha  # How aggressively to apply residual corrections
        self.clip_low = clip_low
        self.clip_high = clip_high
        self._model = None
        self._fitted = False

    def _build_features(
        self,
        base_preds: np.ndarray,
        ml_preds: np.ndarray,
        nn_preds: np.ndarray,
        seed_diffs: np.ndarray,
        seed_a: np.ndarray,
        seed_b: np.ndarray,
        momentum_diffs: np.ndarray,
    ) -> np.ndarray:
        """Build feature matrix for residual learning."""
        eps = 1e-6
        base_clipped = np.clip(base_preds, eps, 1.0 - eps)
        base_logit = np.log(base_clipped / (1.0 - base_clipped))

        features = np.column_stack([
            seed_diffs,
            seed_a,
            seed_b,
            base_preds,
            base_logit,
            base_preds ** 2,
            np.abs(ml_preds - nn_preds),
            momentum_diffs,
        ])

        np.nan_to_num(features, nan=0.0, posinf=5.0, neginf=-5.0, copy=False)
        return features

    def fit(
        self,
        base_preds: np.ndarray,
        ml_preds: np.ndarray,
        nn_preds: np.ndarray,
        seed_diffs: np.ndarray,
        seed_a: np.ndarray,
        seed_b: np.ndarray,
        momentum_diffs: np.ndarray,
        labels: np.ndarray,
    ):
        """Train residual model on historical OOF data.

        Parameters
        ----------
        base_preds : (N,) base predictions (e.g., ML+NN average)
        ml_preds, nn_preds : (N,) individual pipeline predictions
        seed_diffs, seed_a, seed_b : (N,) seed information
        momentum_diffs : (N,) momentum difference (team_a - team_b)
        labels : (N,) actual outcomes
        """
        if len(labels) < 30:
            logger.info("ResidualLearner: too few samples (%d), skipping.", len(labels))
            return

        from sklearn.linear_model import Ridge

        X = self._build_features(
            base_preds, ml_preds, nn_preds,
            seed_diffs, seed_a, seed_b, momentum_diffs,
        )

        # Target: residual from base predictions
        residuals = labels - base_preds

        self._model = Ridge(alpha=10.0)
        self._model.fit(X, residuals)
        self._fitted = True

        # Diagnostics
        pred_residuals = self._model.predict(X)
        corrected = np.clip(base_preds + self.alpha * pred_residuals,
                            self.clip_low, self.clip_high)
        base_brier = float(np.mean((base_preds - labels) ** 2))
        corr_brier = float(np.mean((corrected - labels) ** 2))

        logger.info(
            "ResidualLearner fitted: base_brier=%.4f → corrected_brier=%.4f "
            "(Δ=%+.4f, N=%d, alpha=%.2f)",
            base_brier, corr_brier, corr_brier - base_brier, len(labels), self.alpha,
        )

    def predict_correction(
        self,
        base_preds: np.ndarray,
        ml_preds: np.ndarray,
        nn_preds: np.ndarray,
        seed_diffs: np.ndarray,
        seed_a: np.ndarray,
        seed_b: np.ndarray,
        momentum_diffs: np.ndarray,
    ) -> np.ndarray:
        """Predict and apply residual corrections.

        Returns
        -------
        corrected_preds : (N,) corrected predictions clipped to [clip_low, clip_high]
        """
        if not self._fitted:
            return base_preds

        X = self._build_features(
            base_preds, ml_preds, nn_preds,
            seed_diffs, seed_a, seed_b, momentum_diffs,
        )

        pred_residuals = self._model.predict(X)
        corrected = base_preds + self.alpha * pred_residuals
        return np.clip(corrected, self.clip_low, self.clip_high)


# ═══════════════════════════════════════════════════════════════════════════════
# Adversarial Coach Observer (Main Agent)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class AgentObservation:
    """Container for agent observations about a single matchup."""
    matchup_id: str
    team_a: int
    team_b: int
    seed_a: Optional[int] = None
    seed_b: Optional[int] = None
    archetype: str = "BALANCED"
    upset_rate: float = 0.25
    ml_pred: float = 0.5
    nn_pred: float = 0.5
    disagreement: float = 0.0
    momentum_a: float = 0.0
    momentum_b: float = 0.0
    bias_correction: float = 0.0
    upset_adjustment: float = 0.0
    momentum_adjustment: float = 0.0
    arbitration_weight_ml: float = 0.5
    arbitration_weight_nn: float = 0.5
    confidence: float = 0.5
    corrected_pred: float = 0.5
    reasoning: str = ""


class AdversarialCoachObserver:
    """The main agentic AI pipeline.

    Implements the Observe → Reason → Correct loop:

    OBSERVE:
      - Receives ML and NN predictions
      - Classifies matchup archetype
      - Measures pipeline disagreement
      - Checks historical bias patterns

    REASON:
      - Applies upset detection heuristics
      - Evaluates momentum differentials
      - Identifies conference/seed biases
      - Determines confidence in each pipeline

    CORRECT:
      - Produces adjusted predictions
      - Assigns confidence scores
      - Generates arbitration weights for PROMETHEUS
    """

    def __init__(self, config: Optional[ACOConfig] = None):
        self.config = config or ACOConfig()
        self.archetype_clf = ArchetypeClassifier()
        self.bias_detector = BiasDetector(
            n_bins=self.config.calibration_bins,
            threshold=self.config.overconfidence_threshold,
        )
        self.momentum_analyzer = MomentumAnalyzer()
        self.residual_learner = ResidualLearner(
            clip_low=self.config.clip_low,
            clip_high=self.config.clip_high,
        )
        self._seed_lookup: Dict[Tuple[int, int], int] = {}
        self._is_fitted = False

    def fit(
        self,
        ds: DataStore,
        historical_ml_preds: Optional[np.ndarray] = None,
        historical_nn_preds: Optional[np.ndarray] = None,
        historical_labels: Optional[np.ndarray] = None,
        historical_matchup_ids: Optional[List[str]] = None,
        max_season: Optional[int] = None,
    ):
        """Fit the agent on historical tournament data.

        Parameters
        ----------
        ds : DataStore
            Loaded competition data.
        historical_ml_preds : (N,) optional
            Past ML predictions for bias detection and residual learning.
        historical_nn_preds : (N,) optional
            Past NN predictions for residual learning.
        historical_labels : (N,) optional
            Actual outcomes.
        historical_matchup_ids : list of str, optional
            Matchup IDs (SSSS_XXXX_YYYY) for seed/momentum feature extraction.
        max_season : int, optional
            If provided, only use data from seasons strictly before this value.
            Prevents temporal leakage during cross-validation.
        """
        # Fit archetype classifier on men's and women's tournaments
        for tourney, seeds in [
            (ds.m_tourney_compact, ds.m_tourney_seeds),
            (ds.w_tourney_compact, ds.w_tourney_seeds),
        ]:
            if tourney is not None and seeds is not None:
                # Filter by max_season to prevent temporal leakage
                t = tourney if max_season is None else tourney[tourney["Season"] < max_season]
                s = seeds if max_season is None else seeds[seeds["Season"] < max_season]
                if len(t) > 0 and len(s) > 0:
                    self.archetype_clf.fit(t, s)

        # Build seed lookup — vectorized
        for seeds_df in [ds.m_tourney_seeds, ds.w_tourney_seeds]:
            if seeds_df is not None:
                filtered = seeds_df if max_season is None else seeds_df[seeds_df["Season"] < max_season]
                s_seasons = filtered["Season"].values
                s_teams = filtered["TeamID"].values
                s_seeds = filtered["Seed"].values
                for i in range(len(s_seasons)):
                    self._seed_lookup[(int(s_seasons[i]), int(s_teams[i]))] = parse_seed(s_seeds[i])

        # Fit bias detector if historical predictions are available
        if historical_ml_preds is not None and historical_labels is not None:
            self.bias_detector.fit(historical_ml_preds, historical_labels)

        # Pre-compute momentum for all seasons
        for reg_results in [ds.m_reg_compact, ds.w_reg_compact]:
            if reg_results is not None:
                seasons = reg_results["Season"].unique()
                if max_season is not None:
                    seasons = [s for s in seasons if s < max_season]
                for season in seasons:
                    self.momentum_analyzer.compute_momentum(reg_results, season)

        # Train residual learner on historical OOF predictions
        if (historical_ml_preds is not None and historical_nn_preds is not None
                and historical_labels is not None and historical_matchup_ids is not None):
            try:
                self._train_residual_learner(
                    historical_ml_preds, historical_nn_preds,
                    historical_labels, historical_matchup_ids,
                )
            except Exception as e:
                logger.warning("Residual learner training failed: %s. Using heuristics.", e)

        self._is_fitted = True
        logger.info("AdversarialCoachObserver fitted (max_season=%s, residual=%s).",
                    max_season, self.residual_learner._fitted)

    def _train_residual_learner(
        self,
        ml_preds: np.ndarray,
        nn_preds: np.ndarray,
        labels: np.ndarray,
        matchup_ids: List[str],
    ):
        """Train the residual learner from OOF predictions and matchup context."""
        # v2.6 A1: Include all available pipeline predictions in base (was 0.5*(ml+nn), ignoring GNN)
        base_preds = (ml_preds + nn_preds) / 2.0

        # Extract seed and momentum features from matchup IDs
        N = len(matchup_ids)
        seed_a_arr = np.full(N, 8.0)
        seed_b_arr = np.full(N, 8.0)
        momentum_diffs = np.zeros(N)

        for i, mid in enumerate(matchup_ids):
            parts = mid.split("_")
            season = int(parts[0])
            team_a = int(parts[1])
            team_b = int(parts[2])

            sa = self._seed_lookup.get((season, team_a), 8)
            sb = self._seed_lookup.get((season, team_b), 8)
            seed_a_arr[i] = sa
            seed_b_arr[i] = sb

            momentum_diffs[i] = (
                self.momentum_analyzer.get_momentum(season, team_a)
                - self.momentum_analyzer.get_momentum(season, team_b)
            )

        seed_diffs = seed_a_arr - seed_b_arr

        self.residual_learner.fit(
            base_preds, ml_preds, nn_preds,
            seed_diffs, seed_a_arr, seed_b_arr,
            momentum_diffs, labels,
        )

    def observe_and_correct(
        self,
        matchup_ids: List[str],
        ml_preds: np.ndarray,
        nn_preds: np.ndarray,
        season: int = CURRENT_SEASON,
    ) -> Tuple[np.ndarray, np.ndarray, List[AgentObservation]]:
        """Run the Observe → Reason → Correct loop on all matchups.

        When the residual learner is fitted, uses learned corrections
        (vectorized). Falls back to heuristic per-matchup corrections
        otherwise.

        Parameters
        ----------
        matchup_ids : list of str
            Submission IDs (format: SSSS_XXXX_YYYY).
        ml_preds : (N,) predictions from ML ensemble.
        nn_preds : (N,) predictions from Neural Network.
        season : int

        Returns
        -------
        corrected_preds : (N,) final adjusted predictions.
        confidences : (N,) confidence scores for each prediction.
        observations : list of AgentObservation
        """
        N = len(matchup_ids)

        # ── Residual learner path (preferred when trained) ──
        if self.residual_learner._fitted:
            corrected, confidences, observations = self._observe_residual(
                matchup_ids, ml_preds, nn_preds, season
            )
        else:
            # ── Heuristic fallback path ──
            corrected = np.empty(N, dtype=np.float32)
            confidences = np.empty(N, dtype=np.float32)
            observations = []

            for i, mid in enumerate(matchup_ids):
                obs = self._process_single_matchup(
                    mid, ml_preds[i], nn_preds[i], season
                )
                corrected[i] = obs.corrected_pred
                confidences[i] = obs.confidence
                observations.append(obs)

        # Final clipping
        corrected = np.clip(corrected, self.config.clip_low, self.config.clip_high)

        # Summary statistics
        avg_correction = np.mean(np.abs(corrected - 0.5 * (ml_preds + nn_preds)))
        n_upset_adj = sum(1 for o in observations if abs(o.upset_adjustment) > 0.01)

        logger.info(
            "ACO processed %d matchups (residual=%s): avg_correction=%.4f, "
            "upset_adjustments=%d, mean_confidence=%.3f",
            N, self.residual_learner._fitted,
            avg_correction, n_upset_adj, confidences.mean()
        )

        return corrected, confidences, observations

    def _observe_residual(
        self,
        matchup_ids: List[str],
        ml_preds: np.ndarray,
        nn_preds: np.ndarray,
        season: int,
    ) -> Tuple[np.ndarray, np.ndarray, List[AgentObservation]]:
        """Vectorized residual-learner correction path.

        Extracts seed/momentum features for all matchups, then applies
        the trained residual model in a single batch call.
        """
        N = len(matchup_ids)
        # v2.6 A1: Use average of ML+NN as base (consistent with training)
        base_preds = (ml_preds + nn_preds) / 2.0

        # Extract features for all matchups
        seed_a_arr = np.full(N, 8.0)
        seed_b_arr = np.full(N, 8.0)
        momentum_diffs = np.zeros(N)

        for i, mid in enumerate(matchup_ids):
            parts = mid.split("_")
            s = int(parts[0])
            team_a = int(parts[1])
            team_b = int(parts[2])

            seed_a_arr[i] = self._seed_lookup.get((s, team_a), 8)
            seed_b_arr[i] = self._seed_lookup.get((s, team_b), 8)
            momentum_diffs[i] = (
                self.momentum_analyzer.get_momentum(s, team_a)
                - self.momentum_analyzer.get_momentum(s, team_b)
            )

        seed_diffs = seed_a_arr - seed_b_arr

        # Apply residual learner (single batch)
        corrected = self.residual_learner.predict_correction(
            base_preds, ml_preds, nn_preds,
            seed_diffs, seed_a_arr, seed_b_arr, momentum_diffs,
        ).astype(np.float32)

        # Build lightweight observations + confidence scores
        observations = []
        confidences = np.empty(N, dtype=np.float32)

        for i, mid in enumerate(matchup_ids):
            parts = mid.split("_")
            obs = AgentObservation(
                matchup_id=mid,
                team_a=int(parts[1]),
                team_b=int(parts[2]),
                ml_pred=float(ml_preds[i]),
                nn_pred=float(nn_preds[i]),
                seed_a=int(seed_a_arr[i]),
                seed_b=int(seed_b_arr[i]),
                disagreement=abs(float(ml_preds[i]) - float(nn_preds[i])),
                corrected_pred=float(corrected[i]),
                reasoning="Residual learner correction",
            )
            obs.archetype, obs.upset_rate = self.archetype_clf.classify(
                int(seed_a_arr[i]), int(seed_b_arr[i])
            )
            obs.confidence = self._compute_confidence(obs)
            confidences[i] = obs.confidence
            observations.append(obs)

        return corrected, confidences, observations

    def _process_single_matchup(
        self,
        matchup_id: str,
        ml_pred: float,
        nn_pred: float,
        season: int,
    ) -> AgentObservation:
        """Full Observe → Reason → Correct for one matchup."""
        parts = matchup_id.split("_")
        team_a = int(parts[1])
        team_b = int(parts[2])

        obs = AgentObservation(
            matchup_id=matchup_id,
            team_a=team_a,
            team_b=team_b,
            ml_pred=ml_pred,
            nn_pred=nn_pred,
        )

        # ── PHASE 1: OBSERVE ──────────────────────────────────────────────
        # Get seeds
        obs.seed_a = self._seed_lookup.get((season, team_a))
        obs.seed_b = self._seed_lookup.get((season, team_b))

        # Classify archetype
        if obs.seed_a is not None and obs.seed_b is not None:
            obs.archetype, obs.upset_rate = self.archetype_clf.classify(
                obs.seed_a, obs.seed_b
            )

        # Measure pipeline disagreement
        obs.disagreement = abs(ml_pred - nn_pred)

        # Get momentum
        obs.momentum_a = self.momentum_analyzer.get_momentum(season, team_a)
        obs.momentum_b = self.momentum_analyzer.get_momentum(season, team_b)

        # ── PHASE 2: REASON ───────────────────────────────────────────────
        reasoning_parts = []

        # Base prediction (average of pipelines)
        base_pred = 0.5 * (ml_pred + nn_pred)

        # 2a. Bias correction
        obs.bias_correction = self.bias_detector.get_correction(base_pred)
        if abs(obs.bias_correction) > 0.005:
            reasoning_parts.append(
                f"Bias correction: {obs.bias_correction:+.3f} "
                f"(calibration adjustment)"
            )

        # 2b. Upset adjustment
        obs.upset_adjustment = self._compute_upset_adjustment(obs, base_pred)
        if abs(obs.upset_adjustment) > 0.005:
            reasoning_parts.append(
                f"Upset adjustment: {obs.upset_adjustment:+.3f} "
                f"(archetype={obs.archetype}, upset_rate={obs.upset_rate:.2f})"
            )

        # 2c. Momentum adjustment
        obs.momentum_adjustment = self._compute_momentum_adjustment(obs)
        if abs(obs.momentum_adjustment) > 0.005:
            reasoning_parts.append(
                f"Momentum adjustment: {obs.momentum_adjustment:+.3f} "
                f"(mom_a={obs.momentum_a:+.2f}, mom_b={obs.momentum_b:+.2f})"
            )

        # 2d. Disagreement arbitration weights
        obs.arbitration_weight_ml, obs.arbitration_weight_nn = \
            self._compute_arbitration_weights(obs)

        # ── PHASE 3: CORRECT ──────────────────────────────────────────────
        # Weighted base prediction
        weighted_pred = (
            obs.arbitration_weight_ml * ml_pred
            + obs.arbitration_weight_nn * nn_pred
        )

        # Apply corrections
        total_correction = (
            obs.bias_correction
            + obs.upset_adjustment
            + obs.momentum_adjustment
        )

        # Clamp total correction
        total_correction = np.clip(
            total_correction,
            -self.config.max_correction,
            self.config.max_correction,
        )

        obs.corrected_pred = float(np.clip(
            weighted_pred + total_correction,
            self.config.clip_low,
            self.config.clip_high,
        ))

        # Confidence score
        obs.confidence = self._compute_confidence(obs)

        # Build reasoning string
        if reasoning_parts:
            obs.reasoning = "; ".join(reasoning_parts)
        else:
            obs.reasoning = "No corrections needed (predictions aligned with priors)."

        return obs

    def _compute_upset_adjustment(
        self,
        obs: AgentObservation,
        base_pred: float,
    ) -> float:
        """Compute upset probability adjustment.

        For historically upset-prone matchups, push predictions toward
        the historical upset rate when models are too confident.
        """
        if obs.seed_a is None or obs.seed_b is None:
            return 0.0

        # Only adjust for upset-prone matchups
        if obs.archetype not in ("UPSET", "BALANCED"):
            return 0.0

        # How confident is the model vs. historical upset rate?
        historical_underdog_rate = obs.upset_rate

        # Which team is the underdog?
        if obs.seed_a < obs.seed_b:
            # TeamA is favorite (lower seed = better)
            model_favorite_prob = base_pred
        else:
            model_favorite_prob = 1.0 - base_pred

        # How much does the model overrate the favorite?
        overrating = model_favorite_prob - (1.0 - historical_underdog_rate)

        if overrating > 0.05:  # Model is more confident than history
            # Push toward historical rate
            adjustment = -overrating * self.config.historical_upset_weight
            # Direction: if TeamA is favorite and overrated, reduce base_pred
            if obs.seed_a < obs.seed_b:
                return adjustment
            else:
                return -adjustment

        return 0.0

    def _compute_momentum_adjustment(
        self,
        obs: AgentObservation,
    ) -> float:
        """Compute momentum-based adjustment.

        Teams with strong positive momentum get a small boost;
        declining teams get penalized.
        """
        momentum_diff = obs.momentum_a - obs.momentum_b

        # Only adjust for meaningful momentum differences
        if abs(momentum_diff) < 0.1:
            return 0.0

        # Scale adjustment: max ±momentum_upset_boost
        adjustment = momentum_diff * self.config.momentum_upset_boost
        return float(np.clip(adjustment, -0.05, 0.05))

    def _compute_arbitration_weights(
        self,
        obs: AgentObservation,
    ) -> Tuple[float, float]:
        """Compute how much to trust ML vs. NN predictions.

        When pipelines agree: trust both equally.
        When they disagree: favor the one closer to historical priors.
        """
        if obs.disagreement < 0.05:
            # Strong agreement — equal weight
            return 0.5, 0.5

        # For upset-prone matchups, favor the more conservative prediction
        if obs.archetype == "UPSET":
            # Which prediction is closer to historical upset rate?
            if obs.seed_a is not None and obs.seed_b is not None:
                hist_prob = 1.0 - obs.upset_rate if obs.seed_a < obs.seed_b else obs.upset_rate
                ml_dist = abs(obs.ml_pred - hist_prob)
                nn_dist = abs(obs.nn_pred - hist_prob)

                total_dist = ml_dist + nn_dist
                if total_dist > 0:
                    # Weight inversely proportional to distance from history
                    w_ml = 1.0 - ml_dist / total_dist
                    w_nn = 1.0 - nn_dist / total_dist
                    total = w_ml + w_nn
                    return w_ml / total, w_nn / total

        # Default: slight ML preference (more data-driven)
        if obs.disagreement > 0.15:
            return 0.55, 0.45
        return 0.50, 0.50

    def _compute_confidence(
        self,
        obs: AgentObservation,
    ) -> float:
        """Compute confidence score for the agent's correction.

        Higher confidence when:
        - Pipelines agree
        - Archetype is well-understood (CHALK)
        - Corrections are small

        Lower confidence when:
        - Large disagreement between pipelines
        - Upset-prone matchups
        - Large corrections applied
        """
        base_confidence = 0.7

        # Agreement bonus
        if obs.disagreement < 0.05:
            base_confidence += 0.15
        elif obs.disagreement > 0.15:
            base_confidence -= 0.20

        # Archetype adjustments
        archetype_conf = {
            "CHALK": 0.10,
            "BALANCED": -0.05,
            "UPSET": -0.15,
            "ELITE": -0.05,
        }
        base_confidence += archetype_conf.get(obs.archetype, 0.0)

        # Correction magnitude penalty
        total_corr = abs(obs.bias_correction) + abs(obs.upset_adjustment) + abs(obs.momentum_adjustment)
        base_confidence -= total_corr * 0.5

        return float(np.clip(
            base_confidence,
            self.config.min_confidence,
            self.config.max_confidence,
        ))

    def generate_report(
        self,
        observations: List[AgentObservation],
    ) -> str:
        """Generate a human-readable agent analysis report.

        Parameters
        ----------
        observations : list of AgentObservation

        Returns
        -------
        report : str
        """
        lines = [
            "╔═══════════════════════════════════════════════════════════════╗",
            "║       ADVERSARIAL COACH OBSERVER — ANALYSIS REPORT          ║",
            "╚═══════════════════════════════════════════════════════════════╝",
            "",
        ]

        # Summary statistics
        archetypes = {}
        for obs in observations:
            archetypes[obs.archetype] = archetypes.get(obs.archetype, 0) + 1

        corrections = [abs(o.corrected_pred - 0.5 * (o.ml_pred + o.nn_pred))
                       for o in observations]
        confidences = [o.confidence for o in observations]
        disagreements = [o.disagreement for o in observations]

        lines.append(f"Total matchups analyzed: {len(observations)}")
        lines.append(f"Archetype distribution:")
        for arch, count in sorted(archetypes.items()):
            lines.append(f"  {arch:10s}: {count:4d} ({100*count/len(observations):.1f}%)")

        lines.append(f"\nCorrection statistics:")
        lines.append(f"  Mean |correction|:  {np.mean(corrections):.4f}")
        lines.append(f"  Max  |correction|:  {np.max(corrections):.4f}")
        lines.append(f"  Games corrected:    {sum(1 for c in corrections if c > 0.01)}")

        lines.append(f"\nPipeline disagreement:")
        lines.append(f"  Mean disagreement:  {np.mean(disagreements):.4f}")
        lines.append(f"  Max  disagreement:  {np.max(disagreements):.4f}")
        lines.append(f"  High disagreement:  "
                     f"{sum(1 for d in disagreements if d > 0.1)} matchups")

        lines.append(f"\nConfidence scores:")
        lines.append(f"  Mean confidence:    {np.mean(confidences):.3f}")
        lines.append(f"  Min  confidence:    {np.min(confidences):.3f}")

        # Top corrections
        sorted_obs = sorted(observations, key=lambda o: abs(
            o.corrected_pred - 0.5 * (o.ml_pred + o.nn_pred)
        ), reverse=True)

        lines.append(f"\nTop 10 largest corrections:")
        lines.append(f"  {'ID':<20s} {'ML':>6s} {'NN':>6s} {'ACO':>6s} {'Δ':>6s} {'Arch':>8s}")
        lines.append(f"  {'─'*60}")

        for obs in sorted_obs[:10]:
            avg = 0.5 * (obs.ml_pred + obs.nn_pred)
            delta = obs.corrected_pred - avg
            lines.append(
                f"  {obs.matchup_id:<20s} "
                f"{obs.ml_pred:6.3f} {obs.nn_pred:6.3f} "
                f"{obs.corrected_pred:6.3f} {delta:+6.3f} "
                f"{obs.archetype:>8s}"
            )

        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# Convenience: Run ACO in temporal CV mode
# ═══════════════════════════════════════════════════════════════════════════════

def run_aco_temporal_cv(
    ds: DataStore,
    ml_cv_predictions: Dict[int, np.ndarray],
    nn_cv_predictions: Dict[int, np.ndarray],
    labels_by_season: Dict[int, np.ndarray],
    matchup_ids_by_season: Dict[int, List[str]],
    val_seasons: List[int],
    config: Optional[ACOConfig] = None,
) -> Dict[str, object]:
    """Run ACO correction on temporal CV folds.

    Uses ML and NN CV predictions as input, applies ACO corrections,
    and measures whether corrections improve Brier score.

    Returns
    -------
    dict with fold_briers, improvements, observations
    """
    cfg = config or ACOConfig()
    agent = AdversarialCoachObserver(cfg)
    agent.fit(ds)

    fold_briers = []
    improvements = []
    all_observations = []

    for season in val_seasons:
        if season not in ml_cv_predictions or season not in nn_cv_predictions:
            continue

        ml_preds = ml_cv_predictions[season]
        nn_preds = nn_cv_predictions[season]
        labels = labels_by_season[season]
        ids = matchup_ids_by_season[season]

        if len(ml_preds) == 0:
            continue

        # Baseline Brier (simple average of ML and NN)
        avg_preds = 0.5 * (ml_preds + nn_preds)
        baseline_brier = float(np.mean((avg_preds - labels) ** 2))

        # ACO-corrected predictions
        corrected, confidences, observations = agent.observe_and_correct(
            ids, ml_preds, nn_preds, season
        )

        aco_brier = float(np.mean((corrected - labels) ** 2))
        improvement = baseline_brier - aco_brier

        fold_briers.append(aco_brier)
        improvements.append(improvement)
        all_observations.extend(observations)

        logger.info(
            "ACO CV Season %d: baseline=%.4f → ACO=%.4f (Δ=%+.4f, n=%d)",
            season, baseline_brier, aco_brier, improvement, len(labels)
        )

    mean_brier = float(np.mean(fold_briers)) if fold_briers else 0.25
    mean_improvement = float(np.mean(improvements)) if improvements else 0.0

    logger.info("ACO Temporal CV: mean_brier=%.4f, mean_improvement=%+.4f",
                mean_brier, mean_improvement)

    return {
        "fold_briers": fold_briers,
        "mean_brier": mean_brier,
        "improvements": improvements,
        "mean_improvement": mean_improvement,
        "observations": all_observations,
    }
