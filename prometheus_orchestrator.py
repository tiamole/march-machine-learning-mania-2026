"""
PROMETHEUS Orchestrator — Synergistic Pipeline Arbitration (SPA)
=================================================================
Patent-Pending: Unified four-pipeline framework combining:
  1. ML Ensemble (XGBoost + LightGBM + LogReg)
  2. Temporal Attention Network (TAN — PyTorch)
  3. Graph Isomorphism Network with Edge Features (GINE — PyTorch Geometric)
  4. Adversarial Coach Observer (ACO — Agentic AI)

The orchestrator manages the end-to-end flow:
  → Load data
  → Build features (shared) + game sequences + season graphs
  → Train/predict with ML pipeline
  → Build game sequences → Train/predict with NN pipeline
  → Build season graphs → Train/predict with GNN pipeline
  → ACO observes, reasons, corrects
  → SPA merges all predictions with confidence weighting
  → Final isotonic calibration + Brier evaluation

Design principles:
  - Each pipeline runs independently (fail-safe)
  - Shared data loading and feature engineering
  - Unified temporal cross-validation
  - Graceful degradation: if NN, GNN, or ACO fails, ML carries the load

Author  : Taiwo Feyijimi
Date    : March 2026
License : MIT
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import (
    PipelineConfig, RANDOM_SEED, CURRENT_SEASON,
    DATA_DIR, MODELS_DIR, SUBMISSIONS_DIR,
    MEN_ID_MIN, MEN_ID_MAX, WOMEN_ID_MIN, WOMEN_ID_MAX,
)
from data_loader import DataStore, load_all_data
from feature_engine import build_team_features, create_training_data, create_prediction_pairs
from elo_engine import build_elo_features
from model_engine import MarchMadnessEnsemble
from nn_data_engine import (
    build_game_sequences, create_nn_training_data, create_nn_prediction_data,
    create_nn_pretraining_data,
)
from nn_model import TANConfig, TANTrainer, temporal_cv_nn, TORCH_AVAILABLE, FallbackTAN
from gnn_data_engine import build_season_graphs, create_gnn_training_data, create_gnn_prediction_data
from gnn_data_engine import PYG_AVAILABLE as GNN_DATA_AVAILABLE
from gnn_model import GINEConfig, GINETrainer, FallbackGNN, PYG_AVAILABLE
from agent_observer import ACOConfig, AdversarialCoachObserver, AgentObservation
from evaluator import compute_brier_score, brier_decomposition, calibration_table
from submission import generate_submission

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# PROMETHEUS Configuration
# ═══════════════════════════════════════════════════════════════════════════════

class PrometheusConfig:
    """Configuration for the unified PROMETHEUS framework."""

    # Pipeline weights for final arbitration
    # These are base weights; ACO confidence adjusts them per-matchup
    ml_weight: float = 0.35
    nn_weight: float = 0.25
    gnn_weight: float = 0.15
    aco_weight: float = 0.25

    # When NN pipeline is unavailable (fallback)
    ml_weight_no_nn: float = 0.45
    gnn_weight_no_nn: float = 0.20
    aco_weight_no_nn: float = 0.35

    # When GNN pipeline is unavailable
    ml_weight_no_gnn: float = 0.40
    nn_weight_no_gnn: float = 0.30
    aco_weight_no_gnn: float = 0.30

    # When both NN and GNN are unavailable
    ml_weight_fallback: float = 0.60
    aco_weight_fallback: float = 0.40

    # Final calibration
    use_final_isotonic: bool = True
    clip_low: float = 0.025
    clip_high: float = 0.975

    # Validation
    val_seasons: List[int] = None

    def __init__(self, **kwargs):
        if self.val_seasons is None:
            self.val_seasons = [2019, 2021, 2022, 2023, 2024, 2025]
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)


# ═══════════════════════════════════════════════════════════════════════════════
# Logit-Space Meta-Learner
# ═══════════════════════════════════════════════════════════════════════════════

class LogitMetaLearner:
    """Meta-learner that combines pipeline predictions in logit space.

    Instead of fixed-weight averaging in probability space, this learns
    optimal combination weights in logit space using logistic regression.
    Includes disagreement and entropy meta-features for richer fusion.

    Architecture:
        Input features (8-dim):
            - logit(ML), logit(NN), logit(GNN), logit(ACO)   [4 logit features]
            - |ML - NN|, |ML - GNN|, |NN - GNN|              [3 disagreement]
            - Binary entropy of mean prediction               [1 uncertainty]
        Output: P(TeamA wins)
    """

    def __init__(self, alpha: float = 1.0,
                 clip_low: float = 0.025, clip_high: float = 0.975):
        self.alpha = alpha
        self.clip_low = clip_low
        self.clip_high = clip_high
        self._model = None
        self._fitted = False

    def _build_features(
        self,
        ml_preds: np.ndarray,
        nn_preds: np.ndarray,
        gnn_preds: np.ndarray,
        aco_preds: np.ndarray,
        seed_diffs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Build meta-features from pipeline predictions.

        v2.12: Optional archetype feature (seed_diff) for gender-specific stackers.
        """
        eps = 1e-6

        # Clip for numerical stability
        ml = np.clip(ml_preds, eps, 1.0 - eps)
        nn = np.clip(nn_preds, eps, 1.0 - eps)
        gnn = np.clip(gnn_preds, eps, 1.0 - eps)
        aco = np.clip(aco_preds, eps, 1.0 - eps)

        # Logit transforms
        ml_logit = np.log(ml / (1.0 - ml))
        nn_logit = np.log(nn / (1.0 - nn))
        gnn_logit = np.log(gnn / (1.0 - gnn))
        aco_logit = np.log(aco / (1.0 - aco))

        # Disagreement features (probability space)
        disagree_ml_nn = np.abs(ml_preds - nn_preds)
        disagree_ml_gnn = np.abs(ml_preds - gnn_preds)
        disagree_nn_gnn = np.abs(nn_preds - gnn_preds)

        # Entropy of mean prediction (uncertainty signal)
        mean_pred = np.clip(0.25 * (ml + nn + gnn + aco), eps, 1.0 - eps)
        entropy = -(mean_pred * np.log(mean_pred)
                     + (1.0 - mean_pred) * np.log(1.0 - mean_pred))

        columns = [
            ml_logit, nn_logit, gnn_logit, aco_logit,
            disagree_ml_nn, disagree_ml_gnn, disagree_nn_gnn,
            entropy,
        ]

        # v2.12: Archetype features (seed_diff) — lets stacker learn
        # "trust ML more in obvious mismatches" vs "trust ACO when upset-likely"
        if seed_diffs is not None:
            columns.append(np.asarray(seed_diffs, dtype=np.float64))

        features = np.column_stack(columns)

        # Replace any residual NaN/Inf
        np.nan_to_num(features, nan=0.0, posinf=5.0, neginf=-5.0, copy=False)

        return features

    def fit(
        self,
        ml_preds: np.ndarray,
        nn_preds: np.ndarray,
        gnn_preds: np.ndarray,
        aco_preds: np.ndarray,
        labels: np.ndarray,
        seed_diffs: Optional[np.ndarray] = None,
    ) -> float:
        """Train meta-learner on out-of-fold predictions from all pipelines.

        Parameters
        ----------
        ml_preds, nn_preds, gnn_preds, aco_preds : (N,) OOF predictions
        labels : (N,) binary outcomes
        seed_diffs : (N,) optional archetype feature (v2.12)

        Returns
        -------
        oof_brier : float — Brier score of the meta-learner on training data
        """
        from sklearn.linear_model import LogisticRegression

        self._has_seed_diffs = seed_diffs is not None
        X = self._build_features(ml_preds, nn_preds, gnn_preds, aco_preds, seed_diffs)

        self._model = LogisticRegression(
            C=1.0 / max(self.alpha, 1e-6),
            solver="lbfgs",
            max_iter=2000,
        )
        self._model.fit(X, labels.astype(int))
        self._fitted = True

        # Compute OOF Brier for diagnostics
        probs = self._model.predict_proba(X)[:, 1]
        oof_brier = float(np.mean((probs - labels) ** 2))

        coefs = np.round(self._model.coef_[0], 4)
        logger.info(
            "LogitMetaLearner fitted on %d samples: OOF Brier=%.4f",
            len(labels), oof_brier,
        )
        logger.info(
            "  Coefficients: ML=%.3f NN=%.3f GNN=%.3f ACO=%.3f | "
            "dis_mn=%.3f dis_mg=%.3f dis_ng=%.3f ent=%.3f | b=%.3f",
            *coefs, self._model.intercept_[0],
        )

        return oof_brier

    def predict(
        self,
        ml_preds: np.ndarray,
        nn_preds: np.ndarray,
        gnn_preds: np.ndarray,
        aco_preds: np.ndarray,
        seed_diffs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Generate fused predictions using the trained meta-learner.

        Falls back to equal-weight probability-space average if not fitted.
        v2.12: Pass seed_diffs if the stacker was trained with archetype features.
        """
        if not self._fitted:
            logger.warning("MetaLearner not fitted — falling back to equal-weight avg.")
            fused = 0.25 * (ml_preds + nn_preds + gnn_preds + aco_preds)
            return np.clip(fused, self.clip_low, self.clip_high)

        # v2.12: Only pass seed_diffs if stacker was trained with them
        sd = seed_diffs if getattr(self, '_has_seed_diffs', False) else None
        X = self._build_features(ml_preds, nn_preds, gnn_preds, aco_preds, sd)
        probs = self._model.predict_proba(X)[:, 1]
        return np.clip(probs, self.clip_low, self.clip_high)


# ═══════════════════════════════════════════════════════════════════════════════
# PROMETHEUS Orchestrator
# ═══════════════════════════════════════════════════════════════════════════════

class PrometheusOrchestrator:
    """Main orchestrator for the three-pipeline PROMETHEUS framework.

    Usage:
        prometheus = PrometheusOrchestrator()
        prometheus.run_full_pipeline()
    """

    def __init__(
        self,
        pipeline_cfg: Optional[PipelineConfig] = None,
        tan_cfg: Optional[TANConfig] = None,
        gine_cfg: Optional[GINEConfig] = None,
        aco_cfg: Optional[ACOConfig] = None,
        prometheus_cfg: Optional[PrometheusConfig] = None,
    ):
        self.pipeline_cfg = pipeline_cfg or PipelineConfig()
        # v2.6 O1: Bridge config.py NNConfig → nn_model.py TANConfig
        # Previously TANConfig() used stale defaults (d_model=96, dropout=0.12)
        # instead of ablation-tuned values from config.py (d_model=64, dropout=0.25)
        if tan_cfg is None:
            nn_cfg = self.pipeline_cfg.nn
            self.tan_cfg = TANConfig(
                d_model=nn_cfg.d_model,
                n_heads=nn_cfg.n_heads,
                n_encoder_layers=nn_cfg.n_encoder_layers,
                dropout=nn_cfg.dropout,
                ff_dim=nn_cfg.ff_dim,
                cross_attn_heads=nn_cfg.cross_attn_heads,
                mlp_hidden=nn_cfg.mlp_hidden,
                mlp_hidden2=nn_cfg.mlp_hidden2,
                learning_rate=nn_cfg.learning_rate,
                weight_decay=nn_cfg.weight_decay,
                batch_size=nn_cfg.batch_size,
                epochs=nn_cfg.epochs,
                patience=nn_cfg.patience,
                seed=nn_cfg.seed,
            )
        else:
            self.tan_cfg = tan_cfg
        self.gine_cfg = gine_cfg or GINEConfig()
        self.aco_cfg = aco_cfg or ACOConfig()
        self.prometheus_cfg = prometheus_cfg or PrometheusConfig()

        # Pipeline components
        self.ds: Optional[DataStore] = None
        self.ml_ensemble_m: Optional[MarchMadnessEnsemble] = None
        self.ml_ensemble_w: Optional[MarchMadnessEnsemble] = None
        self.tan_trainer_m: Optional[TANTrainer] = None
        self.tan_trainer_w: Optional[TANTrainer] = None
        self.gnn_trainer_m: Optional[GINETrainer] = None
        self.gnn_trainer_w: Optional[GINETrainer] = None
        self.aco: Optional[AdversarialCoachObserver] = None

        # Feature data
        self.team_features_m: Optional[pd.DataFrame] = None
        self.team_features_w: Optional[pd.DataFrame] = None
        self.sequences_m: Optional[Dict] = None
        self.sequences_w: Optional[Dict] = None
        self.season_graphs_m: Optional[Dict] = None
        self.season_graphs_w: Optional[Dict] = None

        # Meta-learner (trained on OOF predictions during step_validate)
        self.meta_learner: Optional[LogitMetaLearner] = None
        # v2.12: Gender-specific meta-learners
        self.meta_learner_m: Optional[LogitMetaLearner] = None
        self.meta_learner_w: Optional[LogitMetaLearner] = None

        # Validation results
        self.cv_results: Dict[str, object] = {}

    # ───────────────────────────────────────────────────────────────────────
    # Step 1: Data Loading
    # ───────────────────────────────────────────────────────────────────────

    def step_load_data(self) -> DataStore:
        """Load all competition data."""
        logger.info("═══ PROMETHEUS Step 1: Loading Data ═══")
        t0 = time.time()
        self.ds = load_all_data(DATA_DIR)
        logger.info("Data loaded in %.1fs", time.time() - t0)
        return self.ds

    # ───────────────────────────────────────────────────────────────────────
    # Step 2: Feature Engineering (shared)
    # ───────────────────────────────────────────────────────────────────────

    def step_build_features(self):
        """Build features shared by all three pipelines."""
        logger.info("═══ PROMETHEUS Step 2: Building Features ═══")
        t0 = time.time()

        self.team_features_m = build_team_features(self.ds, self.pipeline_cfg.feature, "M")
        self.team_features_w = build_team_features(self.ds, self.pipeline_cfg.feature, "W")

        logger.info("Men's features: %d teams × %d features",
                    len(self.team_features_m),
                    len(self.team_features_m.columns))
        logger.info("Women's features: %d teams × %d features",
                    len(self.team_features_w),
                    len(self.team_features_w.columns))

        # Build game sequences for NN pipeline
        logger.info("Building game sequences for TAN...")
        self.sequences_m = build_game_sequences(self.ds, "M")
        self.sequences_w = build_game_sequences(self.ds, "W")

        # Build season graphs for GNN pipeline
        logger.info("Building season graphs for GINE...")
        self.season_graphs_m = build_season_graphs(
            self.ds, self.team_features_m, "M"
        )
        self.season_graphs_w = build_season_graphs(
            self.ds, self.team_features_w, "W"
        )

        logger.info("Features built in %.1fs", time.time() - t0)

    # ───────────────────────────────────────────────────────────────────────
    # Step 3: ML Pipeline Training
    # ───────────────────────────────────────────────────────────────────────

    def step_train_ml(self):
        """Train the ML ensemble (existing pipeline)."""
        logger.info("═══ PROMETHEUS Step 3: Training ML Ensemble ═══")
        t0 = time.time()

        for gender, tf in [
            ("M", self.team_features_m),
            ("W", self.team_features_w),
        ]:
            X, y, seasons, _mids = create_training_data(
                self.ds, tf, gender
            )
            ensemble = MarchMadnessEnsemble(self.pipeline_cfg)
            ensemble.train(X, y)

            if gender == "M":
                self.ml_ensemble_m = ensemble
            else:
                self.ml_ensemble_w = ensemble

            logger.info("%s ML ensemble trained on %d samples, %d features",
                        gender, len(y), X.shape[1])

        logger.info("ML training completed in %.1fs", time.time() - t0)

    # ───────────────────────────────────────────────────────────────────────
    # Step 4: Neural Network Pipeline Training
    # ───────────────────────────────────────────────────────────────────────

    def step_train_nn(self):
        """Train the Temporal Attention Network."""
        logger.info("═══ PROMETHEUS Step 4: Training Neural Network ═══")
        t0 = time.time()

        if not TORCH_AVAILABLE:
            logger.warning("PyTorch unavailable. Using fallback NN (LogReg).")
            self._train_fallback_nn()
            return

        for gender, tf, sequences in [
            ("M", self.team_features_m, self.sequences_m),
            ("W", self.team_features_w, self.sequences_w),
        ]:
            try:
                seq_a, seq_b, summary, labels, season_ids = create_nn_training_data(
                    self.ds, sequences, tf, gender
                )

                if len(labels) == 0:
                    logger.warning("No NN training data for %s, skipping.", gender)
                    continue

                trainer = TANTrainer(self.tan_cfg)

                # ── Multitask pretraining on regular-season games ──
                try:
                    pre_seq_a, pre_seq_b, pre_summary, pre_labels, pre_sids = \
                        create_nn_pretraining_data(self.ds, sequences, tf, gender)
                    if len(pre_labels) >= 100:
                        trainer.pretrain(pre_seq_a, pre_seq_b, pre_summary, pre_labels)
                    else:
                        logger.info("Insufficient pretraining data for %s (%d), skipping.",
                                    gender, len(pre_labels))
                except Exception as e:
                    logger.warning("NN pretraining failed for %s: %s. Training from scratch.", gender, e)

                # ── Fine-tune on tournament games ──
                # Use last 2 seasons as validation for early stopping
                val_mask = np.isin(season_ids, [2024, 2025])
                train_mask = ~val_mask

                if val_mask.sum() >= 10:
                    history = trainer.train(
                        seq_a[train_mask], seq_b[train_mask],
                        summary[train_mask], labels[train_mask],
                        seq_a[val_mask], seq_b[val_mask],
                        summary[val_mask], labels[val_mask],
                    )
                else:
                    history = trainer.train(seq_a, seq_b, summary, labels)

                if gender == "M":
                    self.tan_trainer_m = trainer
                else:
                    self.tan_trainer_w = trainer

                logger.info("%s TAN trained: %d samples, final val_brier=%.4f",
                            gender, len(labels),
                            history["val_brier"][-1] if history["val_brier"] else float("nan"))

            except Exception as e:
                logger.error("NN training failed for %s: %s", gender, e, exc_info=True)
                logger.info("Falling back to LogReg for %s.", gender)

        logger.info("NN training completed in %.1fs", time.time() - t0)

    def _train_fallback_nn(self):
        """Train fallback LogReg model when PyTorch is unavailable."""
        for gender, tf, sequences in [
            ("M", self.team_features_m, self.sequences_m),
            ("W", self.team_features_w, self.sequences_w),
        ]:
            _, _, summary, labels, _ = create_nn_training_data(
                self.ds, sequences, tf, gender
            )
            if len(labels) == 0:
                continue

            fallback = FallbackTAN()
            fallback.train(summary, labels)

            # Wrap in a trainer-like object so predict() works
            trainer = TANTrainer(self.tan_cfg)
            trainer._fallback = fallback

            if gender == "M":
                self.tan_trainer_m = trainer
            else:
                self.tan_trainer_w = trainer

    # ───────────────────────────────────────────────────────────────────────
    # Step 4.5: Graph Neural Network Training (GINE)
    # ───────────────────────────────────────────────────────────────────────

    def step_train_gnn(self):
        """Train the Graph Isomorphism Network with Edge Features (GINE)."""
        logger.info("═══ PROMETHEUS Step 4.5: Training GINE (GNN) ═══")
        t0 = time.time()

        if not PYG_AVAILABLE:
            logger.warning("PyTorch Geometric unavailable. Using fallback GNN (LogReg).")
            self._train_fallback_gnn()
            return

        for gender, tf, season_graphs in [
            ("M", self.team_features_m, self.season_graphs_m),
            ("W", self.team_features_w, self.season_graphs_w),
        ]:
            if not season_graphs:
                logger.warning("No season graphs for %s. Skipping GNN.", gender)
                continue

            try:
                graph_refs, a_idx, b_idx, labels, season_ids = create_gnn_training_data(
                    self.ds, season_graphs, gender
                )

                if len(labels) == 0:
                    logger.warning("No GNN training data for %s, skipping.", gender)
                    continue

                trainer = GINETrainer(self.gine_cfg)

                # Use last 2 seasons as validation for early stopping
                val_mask = np.isin(season_ids, [2024, 2025])
                train_mask = ~val_mask

                if val_mask.sum() >= 10:
                    train_refs = [graph_refs[i] for i in range(len(labels)) if train_mask[i]]
                    train_a = [a_idx[i] for i in range(len(labels)) if train_mask[i]]
                    train_b = [b_idx[i] for i in range(len(labels)) if train_mask[i]]

                    val_refs = [graph_refs[i] for i in range(len(labels)) if val_mask[i]]
                    val_a = [a_idx[i] for i in range(len(labels)) if val_mask[i]]
                    val_b = [b_idx[i] for i in range(len(labels)) if val_mask[i]]

                    history = trainer.train(
                        train_refs, train_a, train_b,
                        labels[train_mask], season_ids[train_mask],
                        val_refs, val_a, val_b,
                        labels[val_mask], season_ids[val_mask],
                    )
                else:
                    history = trainer.train(
                        graph_refs, a_idx, b_idx, labels, season_ids
                    )

                if gender == "M":
                    self.gnn_trainer_m = trainer
                else:
                    self.gnn_trainer_w = trainer

                logger.info("%s GINE trained: %d matchups, final val_brier=%.4f",
                            gender, len(labels),
                            history["val_brier"][-1] if history["val_brier"] else float("nan"))

            except Exception as e:
                logger.error("GNN training failed for %s: %s", gender, e, exc_info=True)
                logger.info("Falling back to LogReg for %s GNN.", gender)

        logger.info("GNN training completed in %.1fs", time.time() - t0)

    def _train_fallback_gnn(self):
        """Train fallback LogReg model when PyTorch Geometric is unavailable."""
        for gender, tf, sequences in [
            ("M", self.team_features_m, self.sequences_m),
            ("W", self.team_features_w, self.sequences_w),
        ]:
            _, _, summary, labels, _ = create_nn_training_data(
                self.ds, sequences, tf, gender
            )
            if len(labels) == 0:
                continue

            fallback = FallbackGNN()
            fallback.train(summary, labels)

            trainer = GINETrainer(self.gine_cfg)
            trainer._fallback = fallback

            if gender == "M":
                self.gnn_trainer_m = trainer
            else:
                self.gnn_trainer_w = trainer

    # ───────────────────────────────────────────────────────────────────────
    # Archetype feature extraction (v2.12)
    # ───────────────────────────────────────────────────────────────────────

    def _extract_seed_diffs(self, matchup_ids: list, gender: str) -> np.ndarray:
        """Extract seed_diff archetype feature for tournament matchup IDs.

        v2.12: Seed difference lets the stacker learn context-dependent
        pipeline weighting (e.g., trust ML in obvious mismatches, trust
        ACO/GNN when upset-likely).
        """
        from data_loader import parse_seed as _parse_seed

        seeds_df = self.ds.m_tourney_seeds if gender == "M" else self.ds.w_tourney_seeds
        if seeds_df is None or seeds_df.empty:
            return np.zeros(len(matchup_ids), dtype=np.float32)

        # Build (season, team_id) → seed_num lookup
        seed_lookup = {}
        for _, row in seeds_df.iterrows():
            seed_lookup[(int(row["Season"]), int(row["TeamID"]))] = _parse_seed(row["Seed"])

        diffs = np.zeros(len(matchup_ids), dtype=np.float32)
        for i, mid in enumerate(matchup_ids):
            parts = mid.split("_")
            season, team_a, team_b = int(parts[0]), int(parts[1]), int(parts[2])
            seed_a = seed_lookup.get((season, team_a), 8.5)  # mid-seed default
            seed_b = seed_lookup.get((season, team_b), 8.5)
            diffs[i] = seed_a - seed_b

        return diffs

    # ───────────────────────────────────────────────────────────────────────
    # Step 5: Agent Observer Setup
    # ───────────────────────────────────────────────────────────────────────

    def step_setup_agent(self):
        """Initialize and fit the Adversarial Coach Observer."""
        logger.info("═══ PROMETHEUS Step 5: Setting Up ACO ═══")
        t0 = time.time()

        self.aco = AdversarialCoachObserver(self.aco_cfg)
        self.aco.fit(self.ds)

        logger.info("ACO setup completed in %.1fs", time.time() - t0)

    # ───────────────────────────────────────────────────────────────────────
    # Step 6: Unified Temporal Cross-Validation
    # ───────────────────────────────────────────────────────────────────────

    def step_validate(self) -> Dict[str, object]:
        """Run unified temporal CV across all pipelines.

        For each validation season:
          1. Train ML on prior seasons → predict
          2. Train NN on prior seasons → predict
          3. Run ACO to observe/correct
          4. Compute individual and combined Brier scores
        """
        logger.info("═══ PROMETHEUS Step 6: Temporal Cross-Validation ═══")
        t0 = time.time()

        val_seasons = self.prometheus_cfg.val_seasons

        results = {
            "seasons": [],
            "ml_brier": [],
            "nn_brier": [],
            "gnn_brier": [],
            "prometheus_brier": [],
            "n_samples": [],
        }

        # Collect OOF predictions across all folds for meta-learner + residual learner
        oof_ml, oof_nn, oof_gnn, oof_aco, oof_labels = [], [], [], [], []
        oof_matchup_ids: list = []
        # v2.12: Per-fold metadata for gender-specific stacker training
        oof_folds: list = []

        for gender, tf, sequences in [
            ("M", self.team_features_m, self.sequences_m),
            ("W", self.team_features_w, self.sequences_w),
        ]:
            season_graphs = self.season_graphs_m if gender == "M" else self.season_graphs_w
            for val_season in val_seasons:
                try:
                    fold_result = self._cv_fold(
                        gender, val_season, tf, sequences, season_graphs
                    )
                    if fold_result is not None:
                        results["seasons"].append(f"{gender}_{val_season}")
                        results["ml_brier"].append(fold_result["ml_brier"])
                        results["nn_brier"].append(fold_result["nn_brier"])
                        results["gnn_brier"].append(fold_result["gnn_brier"])
                        results["prometheus_brier"].append(fold_result["prometheus_brier"])
                        results["n_samples"].append(fold_result["n_samples"])

                        # Accumulate OOF predictions for meta-learner
                        oof_ml.append(fold_result["ml_preds"])
                        oof_nn.append(fold_result["nn_preds"])
                        oof_gnn.append(fold_result["gnn_preds"])
                        oof_aco.append(fold_result["aco_preds"])
                        oof_labels.append(fold_result["labels"])
                        oof_matchup_ids.extend(fold_result.get("matchup_ids", []))

                        # v2.12: Store fold data with gender/season tags for
                        # gender-specific expanding-window stackers
                        fold_mids = fold_result.get("matchup_ids", [])
                        fold_seed_diffs = self._extract_seed_diffs(fold_mids, gender)
                        oof_folds.append({
                            "gender": gender,
                            "val_season": val_season,
                            "ml_preds": fold_result["ml_preds"],
                            "nn_preds": fold_result["nn_preds"],
                            "gnn_preds": fold_result["gnn_preds"],
                            "aco_preds": fold_result["aco_preds"],
                            "labels": fold_result["labels"],
                            "matchup_ids": fold_mids,
                            "seed_diffs": fold_seed_diffs,
                            "n_samples": fold_result["n_samples"],
                        })
                except Exception as e:
                    logger.warning("CV fold %s-%d failed: %s", gender, val_season, e)

        # ── Train Logit-Space Meta-Learner on OOF Predictions ──
        if oof_labels:
            all_ml = np.concatenate(oof_ml)
            all_nn = np.concatenate(oof_nn)
            all_gnn = np.concatenate(oof_gnn)
            all_aco = np.concatenate(oof_aco)
            all_labels = np.concatenate(oof_labels)

            try:
                meta = LogitMetaLearner(
                    alpha=2.0,   # v2.8: restored from v2.5 — alpha=2.0 (C=0.5) gave best meta Brier 0.1648; alpha=1.0 overfit on 800 samples
                    clip_low=self.prometheus_cfg.clip_low,
                    clip_high=self.prometheus_cfg.clip_high,
                )
                meta_brier = meta.fit(all_ml, all_nn, all_gnn, all_aco, all_labels)
                self.meta_learner = meta

                # Compute meta-learner predictions for comparison
                meta_preds = meta.predict(all_ml, all_nn, all_gnn, all_aco)
                meta_brier_check = float(np.mean((meta_preds - all_labels) ** 2))

                logger.info("╔══════════════════════════════════════════════╗")
                logger.info("║     META-LEARNER vs FIXED-WEIGHT FUSION      ║")
                logger.info("╠══════════════════════════════════════════════╣")
                logger.info("║  Fixed-weight Brier:  %.4f                 ║",
                            np.mean(results["prometheus_brier"]) if results["prometheus_brier"] else 0.25)
                logger.info("║  Meta-learner Brier:  %.4f                 ║", meta_brier_check)
                logger.info("║  Improvement:         %+.4f                ║",
                            (np.mean(results["prometheus_brier"]) if results["prometheus_brier"] else 0.25) - meta_brier_check)
                logger.info("╚══════════════════════════════════════════════╝")
            except Exception as e:
                logger.warning("Meta-learner training failed: %s. Using fixed-weight fusion.", e)
                self.meta_learner = None

            # ── v2.12: Train Gender-Specific Meta-Learners ──
            # Separate stackers for Men's and Women's capture gender-specific
            # signal structures and pipeline reliability patterns.
            for g_label in ["M", "W"]:
                g_folds = [f for f in oof_folds if f["gender"] == g_label]
                if not g_folds:
                    continue

                g_ml = np.concatenate([f["ml_preds"] for f in g_folds])
                g_nn = np.concatenate([f["nn_preds"] for f in g_folds])
                g_gnn = np.concatenate([f["gnn_preds"] for f in g_folds])
                g_aco = np.concatenate([f["aco_preds"] for f in g_folds])
                g_labels = np.concatenate([f["labels"] for f in g_folds])
                g_seeds = np.concatenate([f["seed_diffs"] for f in g_folds])

                n_g = len(g_labels)
                if n_g < 50:
                    logger.info("  %s: only %d OOF samples — skipping gender stacker", g_label, n_g)
                    continue

                try:
                    meta_g = LogitMetaLearner(
                        alpha=2.0,
                        clip_low=self.prometheus_cfg.clip_low,
                        clip_high=self.prometheus_cfg.clip_high,
                    )
                    g_brier = meta_g.fit(g_ml, g_nn, g_gnn, g_aco, g_labels, seed_diffs=g_seeds)

                    # Verify improvement over global
                    g_preds = meta_g.predict(g_ml, g_nn, g_gnn, g_aco, seed_diffs=g_seeds)
                    g_brier_check = float(np.mean((g_preds - g_labels) ** 2))

                    logger.info("  %s gender stacker: %d samples, Brier=%.4f (9-feature)",
                                g_label, n_g, g_brier_check)

                    if g_label == "M":
                        self.meta_learner_m = meta_g
                    else:
                        self.meta_learner_w = meta_g

                except Exception as e:
                    logger.warning("Gender stacker for %s failed: %s", g_label, e)

        # v2.12: Save OOF artifact for Stage 1 expanding-window stackers
        if oof_folds:
            try:
                import pickle
                from config import MODELS_DIR
                oof_artifact = {"folds": oof_folds}
                oof_path = MODELS_DIR / "oof_tournament_data.pkl"
                oof_path.parent.mkdir(parents=True, exist_ok=True)
                with open(oof_path, "wb") as f:
                    pickle.dump(oof_artifact, f)
                logger.info("v2.12: OOF tournament data saved (%d folds, %d total samples) → %s",
                            len(oof_folds),
                            sum(f["n_samples"] for f in oof_folds),
                            oof_path)
            except Exception as e:
                logger.warning("Failed to save OOF artifact: %s", e)

        # v2.12: Save gender-specific meta-learners
        try:
            import pickle
            from config import MODELS_DIR
            for g_label, meta_g in [("M", self.meta_learner_m), ("W", self.meta_learner_w)]:
                if meta_g is not None:
                    g_path = MODELS_DIR / f"meta_learner_{g_label}.pkl"
                    with open(g_path, "wb") as f:
                        pickle.dump(meta_g, f)
                    logger.info("v2.12: %s gender stacker saved → %s", g_label, g_path)
        except Exception as e:
            logger.warning("Failed to save gender stackers: %s", e)

        # Save global meta-learner (backward compat)
        if self.meta_learner is not None:
            try:
                import pickle
                from config import MODELS_DIR
                meta_path = MODELS_DIR / "meta_learner.pkl"
                meta_path.parent.mkdir(parents=True, exist_ok=True)
                with open(meta_path, "wb") as f:
                    pickle.dump(self.meta_learner, f)
                logger.info("Global meta-learner saved to %s", meta_path)
            except Exception as e:
                logger.warning("Failed to save meta-learner: %s", e)

        # ── Re-train main ACO with OOF data for residual learner ──
        if oof_labels and oof_matchup_ids:
            try:
                self.aco = AdversarialCoachObserver(self.aco_cfg)
                self.aco.fit(
                    self.ds,
                    historical_ml_preds=all_ml,
                    historical_nn_preds=all_nn,
                    historical_labels=all_labels,
                    historical_matchup_ids=oof_matchup_ids,
                )
                logger.info("ACO re-trained with %d OOF samples for residual learner (fitted=%s).",
                            len(all_labels), self.aco.residual_learner._fitted)
            except Exception as e:
                logger.warning("ACO residual re-training failed: %s. Keeping heuristic ACO.", e)
                # Fallback: re-init with heuristics only
                self.aco = AdversarialCoachObserver(self.aco_cfg)
                self.aco.fit(self.ds)

        if results["prometheus_brier"]:
            mean_ml = np.mean(results["ml_brier"])
            mean_nn = np.mean(results["nn_brier"])
            mean_gnn = np.mean(results["gnn_brier"])
            mean_prom = np.mean(results["prometheus_brier"])

            logger.info("╔══════════════════════════════════════════════╗")
            logger.info("║     PROMETHEUS Temporal CV Summary           ║")
            logger.info("╠══════════════════════════════════════════════╣")
            logger.info("║  ML Ensemble mean Brier:    %.4f           ║", mean_ml)
            logger.info("║  TAN mean Brier:            %.4f           ║", mean_nn)
            logger.info("║  GINE mean Brier:           %.4f           ║", mean_gnn)
            logger.info("║  PROMETHEUS Fixed Brier:    %.4f           ║", mean_prom)
            if self.meta_learner is not None:
                logger.info("║  PROMETHEUS Meta Brier:     %.4f  ← NEW   ║",
                            float(np.mean((self.meta_learner.predict(
                                np.concatenate(oof_ml), np.concatenate(oof_nn),
                                np.concatenate(oof_gnn), np.concatenate(oof_aco)
                            ) - np.concatenate(oof_labels)) ** 2)))
            logger.info("║  PROMETHEUS vs ML:          %+.4f          ║", mean_prom - mean_ml)
            logger.info("╚══════════════════════════════════════════════╝")

        self.cv_results = results
        logger.info("Validation completed in %.1fs", time.time() - t0)
        return results

    def _cv_fold(
        self,
        gender: str,
        val_season: int,
        team_features: pd.DataFrame,
        sequences: Dict,
        season_graphs: Optional[Dict] = None,
    ) -> Optional[Dict]:
        """Run a single CV fold for all pipelines."""
        # --- ML Pipeline ---
        X, y, seasons, matchup_ids = create_training_data(
            self.ds, team_features, gender
        )
        train_mask = seasons < val_season
        val_mask = seasons == val_season

        if train_mask.sum() < 30 or val_mask.sum() < 5:
            return None

        # ── A04: Split train into 80/20 for early stopping ──
        from sklearn.model_selection import train_test_split
        X_tr_fold = X[train_mask]
        y_tr_fold = y[train_mask]
        X_es, X_es_val, y_es, y_es_val = train_test_split(
            X_tr_fold, y_tr_fold, test_size=0.20,
            random_state=self.pipeline_cfg.random_seed,
        )
        ml_ensemble = MarchMadnessEnsemble(self.pipeline_cfg)
        ml_ensemble.train(X_es, y_es, X_es_val, y_es_val)
        ml_preds = ml_ensemble.predict(X[val_mask])

        ml_brier = compute_brier_score(y[val_mask], ml_preds)

        # --- NN Pipeline ---
        nn_preds = np.full(val_mask.sum(), 0.5, dtype=np.float32)

        seq_a, seq_b, summary, labels, season_ids = create_nn_training_data(
            self.ds, sequences, team_features, gender
        )

        if len(labels) > 0:
            nn_train_mask = season_ids < val_season
            nn_val_mask = season_ids == val_season

            if nn_train_mask.sum() >= 30 and nn_val_mask.sum() >= 5:
                try:
                    if TORCH_AVAILABLE:
                        trainer = TANTrainer(self.tan_cfg)
                        # v2.6 O4: Re-enable pretraining in CV (safe with MSELoss)
                        # v2.7: Fix data leakage — only pretrain on seasons < val_season
                        try:
                            pre_seq_a, pre_seq_b, pre_summary, pre_labels, pre_season_ids = \
                                create_nn_pretraining_data(self.ds, sequences, team_features, gender)
                            pre_mask = pre_season_ids < val_season
                            if pre_mask.sum() >= 100:
                                trainer.pretrain(
                                    pre_seq_a[pre_mask], pre_seq_b[pre_mask],
                                    pre_summary[pre_mask], pre_labels[pre_mask]
                                )
                                logger.info("CV pretrain %s-%d: %d/%d samples (filtered to <=%d)",
                                            gender, val_season, pre_mask.sum(), len(pre_labels), val_season - 1)
                            else:
                                logger.info("CV pretrain %s-%d: skipped (only %d samples before val_season)",
                                            gender, val_season, pre_mask.sum())
                        except Exception as e:
                            logger.warning("CV pretrain %s-%d failed: %s", gender, val_season, e)
                        trainer.train(
                            seq_a[nn_train_mask], seq_b[nn_train_mask],
                            summary[nn_train_mask], labels[nn_train_mask],
                        )
                        nn_preds_raw = trainer.predict(
                            seq_a[nn_val_mask], seq_b[nn_val_mask],
                            summary[nn_val_mask],
                        )
                        # Map NN predictions to ML val set (alignment)
                        nn_preds = self._align_nn_to_ml(
                            nn_preds_raw, labels[nn_val_mask],
                            y[val_mask], val_mask.sum()
                        )
                    else:
                        fallback = FallbackTAN()
                        fallback.train(summary[nn_train_mask], labels[nn_train_mask])
                        nn_preds = fallback.predict(summary[nn_val_mask])
                        nn_preds = self._align_nn_to_ml(
                            nn_preds, labels[nn_val_mask],
                            y[val_mask], val_mask.sum()
                        )
                except Exception as e:
                    logger.warning("NN CV fold %s-%d error: %s", gender, val_season, e)

        nn_brier = compute_brier_score(y[val_mask], nn_preds)

        # --- GNN Pipeline ---
        gnn_preds = np.full(val_mask.sum(), 0.5, dtype=np.float32)

        if season_graphs and PYG_AVAILABLE:
            try:
                gnn_refs, gnn_a, gnn_b, gnn_labels, gnn_sids = create_gnn_training_data(
                    self.ds, season_graphs, gender
                )
                if len(gnn_labels) > 0:
                    gnn_train_mask = gnn_sids < val_season
                    gnn_val_mask = gnn_sids == val_season

                    if gnn_train_mask.sum() >= 30 and gnn_val_mask.sum() >= 5:
                        gnn_trainer = GINETrainer(self.gine_cfg)
                        t_refs = [gnn_refs[i] for i in range(len(gnn_labels)) if gnn_train_mask[i]]
                        t_a = [gnn_a[i] for i in range(len(gnn_labels)) if gnn_train_mask[i]]
                        t_b = [gnn_b[i] for i in range(len(gnn_labels)) if gnn_train_mask[i]]

                        gnn_trainer.train(
                            t_refs, t_a, t_b,
                            gnn_labels[gnn_train_mask], gnn_sids[gnn_train_mask],
                        )

                        # Predict on validation season
                        if val_season in season_graphs:
                            v_refs = [gnn_refs[i] for i in range(len(gnn_labels)) if gnn_val_mask[i]]
                            v_a = [gnn_a[i] for i in range(len(gnn_labels)) if gnn_val_mask[i]]
                            v_b = [gnn_b[i] for i in range(len(gnn_labels)) if gnn_val_mask[i]]

                            sg = season_graphs[val_season]
                            gnn_preds_raw = gnn_trainer.predict(sg, v_a, v_b)
                            gnn_preds = self._align_nn_to_ml(
                                gnn_preds_raw, gnn_labels[gnn_val_mask],
                                y[val_mask], val_mask.sum()
                            )
            except Exception as e:
                logger.warning("GNN CV fold %s-%d error: %s", gender, val_season, e)

        gnn_brier = compute_brier_score(y[val_mask], gnn_preds)

        # --- ACO + PROMETHEUS Fusion ---
        # Use real matchup IDs for proper seed/momentum lookup
        val_matchup_ids = matchup_ids[val_mask].values.tolist()

        aco = AdversarialCoachObserver(self.aco_cfg)
        aco.fit(self.ds, max_season=val_season)

        corrected, confidences, _ = aco.observe_and_correct(
            val_matchup_ids, ml_preds, nn_preds, val_season
        )

        # PROMETHEUS fusion: weighted combination (fixed-weight baseline)
        prometheus_preds = self._fuse_predictions(
            ml_preds, nn_preds, gnn_preds, corrected, confidences
        )

        prometheus_brier = compute_brier_score(y[val_mask], prometheus_preds)

        return {
            "ml_brier": ml_brier,
            "nn_brier": nn_brier,
            "gnn_brier": gnn_brier,
            "prometheus_brier": prometheus_brier,
            "n_samples": int(val_mask.sum()),
            # Per-pipeline raw predictions for meta-learner training
            "ml_preds": ml_preds,
            "nn_preds": nn_preds,
            "gnn_preds": gnn_preds,
            "aco_preds": corrected,
            "confidences": confidences,
            "labels": y[val_mask].values if hasattr(y[val_mask], 'values') else np.array(y[val_mask]),
            "matchup_ids": val_matchup_ids,
        }

    def _align_nn_to_ml(
        self,
        nn_preds: np.ndarray,
        nn_labels: np.ndarray,
        ml_labels: np.ndarray,
        target_size: int,
    ) -> np.ndarray:
        """Align NN predictions to ML validation set size.

        NN and ML may have different numbers of validation samples
        due to different data availability. This handles the mismatch.
        """
        if len(nn_preds) == target_size:
            return nn_preds

        if len(nn_preds) > target_size:
            return nn_preds[:target_size]

        # Pad with 0.5 (neutral) for missing predictions
        padded = np.full(target_size, 0.5, dtype=np.float32)
        padded[:len(nn_preds)] = nn_preds
        return padded

    def _fuse_predictions(
        self,
        ml_preds: np.ndarray,
        nn_preds: np.ndarray,
        gnn_preds: np.ndarray,
        aco_preds: np.ndarray,
        confidences: np.ndarray,
        gender: Optional[str] = None,
        seed_diffs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Fuse predictions from all four pipelines.

        v2.12: Prefers gender-specific meta-learner when available.
        Falls back to global meta-learner, then to fixed-weight blending.

        Parameters
        ----------
        ml_preds : (N,) ML ensemble predictions
        nn_preds : (N,) Neural network predictions
        gnn_preds : (N,) Graph neural network predictions
        aco_preds : (N,) ACO-corrected predictions
        confidences : (N,) ACO confidence scores [0, 1]
        gender : 'M' or 'W' (v2.12)
        seed_diffs : (N,) seed difference archetype feature (v2.12)
        """
        cfg = self.prometheus_cfg

        # Sanitize NaN values
        nn_preds = np.where(np.isfinite(nn_preds), nn_preds, 0.5)
        gnn_preds = np.where(np.isfinite(gnn_preds), gnn_preds, 0.5)
        aco_preds = np.where(np.isfinite(aco_preds), aco_preds, ml_preds)

        # ── v2.12: Try gender-specific meta-learner first ──
        gender_meta = None
        if gender == "M" and self.meta_learner_m is not None:
            gender_meta = self.meta_learner_m
        elif gender == "W" and self.meta_learner_w is not None:
            gender_meta = self.meta_learner_w

        if gender_meta is not None and gender_meta._fitted:
            try:
                return gender_meta.predict(
                    ml_preds, nn_preds, gnn_preds, aco_preds,
                    seed_diffs=seed_diffs,
                )
            except Exception as e:
                logger.warning("Gender stacker %s failed: %s. Trying global.", gender, e)

        # ── Try global meta-learner (logit-space stacking) ──
        if self.meta_learner is not None and self.meta_learner._fitted:
            try:
                return self.meta_learner.predict(
                    ml_preds, nn_preds, gnn_preds, aco_preds
                )
            except Exception as e:
                logger.warning("Meta-learner prediction failed: %s. Using fixed weights.", e)

        # ── Fallback: fixed-weight confidence-adjusted fusion ──
        nn_active = np.var(nn_preds) > 0.001
        gnn_active = np.var(gnn_preds) > 0.001

        if nn_active and gnn_active:
            w_ml = cfg.ml_weight
            w_nn = cfg.nn_weight
            w_gnn = cfg.gnn_weight
            w_aco = cfg.aco_weight
        elif nn_active and not gnn_active:
            w_ml = cfg.ml_weight_no_gnn
            w_nn = cfg.nn_weight_no_gnn
            w_gnn = 0.0
            w_aco = cfg.aco_weight_no_gnn
        elif gnn_active and not nn_active:
            w_ml = cfg.ml_weight_no_nn
            w_nn = 0.0
            w_gnn = cfg.gnn_weight_no_nn
            w_aco = cfg.aco_weight_no_nn
        else:
            w_ml = cfg.ml_weight_fallback
            w_nn = 0.0
            w_gnn = 0.0
            w_aco = cfg.aco_weight_fallback

        # Confidence-adjusted ACO weight
        adj_w_aco = w_aco * confidences
        base_total = w_ml + w_nn + w_gnn + 1e-8
        adj_w_ml = w_ml + (w_aco - adj_w_aco) * (w_ml / base_total)
        adj_w_nn = w_nn + (w_aco - adj_w_aco) * (w_nn / base_total)
        adj_w_gnn = w_gnn + (w_aco - adj_w_aco) * (w_gnn / base_total)

        # Normalize weights
        total = adj_w_ml + adj_w_nn + adj_w_gnn + adj_w_aco
        adj_w_ml /= total
        adj_w_nn /= total
        adj_w_gnn /= total
        adj_w_aco /= total

        # Weighted fusion
        fused = (adj_w_ml * ml_preds + adj_w_nn * nn_preds
                 + adj_w_gnn * gnn_preds + adj_w_aco * aco_preds)

        # Final clipping
        fused = np.clip(fused, cfg.clip_low, cfg.clip_high)

        return fused

    # ───────────────────────────────────────────────────────────────────────
    # Step 7: Generate Predictions
    # ───────────────────────────────────────────────────────────────────────

    def step_predict(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Generate PROMETHEUS predictions for the current season.

        Returns
        -------
        men_submission, women_submission : pd.DataFrame
            DataFrames with [ID, Pred] columns.
        """
        logger.info("═══ PROMETHEUS Step 7: Generating Predictions ═══")
        t0 = time.time()

        # Load sample submission (Stage 2 for tournament predictions)
        sample_sub = self.ds.sample_sub_stage2
        if sample_sub is None:
            logger.error("No sample submission available!")
            return pd.DataFrame(), pd.DataFrame()

        men_sub = self._predict_gender("M", sample_sub)
        women_sub = self._predict_gender("W", sample_sub)

        logger.info("Predictions generated in %.1fs", time.time() - t0)
        return men_sub, women_sub

    def _predict_gender(
        self,
        gender: str,
        sample_sub: pd.DataFrame,
    ) -> pd.DataFrame:
        """Generate predictions for one gender."""
        tf = self.team_features_m if gender == "M" else self.team_features_w
        seq = self.sequences_m if gender == "M" else self.sequences_w
        sgraphs = self.season_graphs_m if gender == "M" else self.season_graphs_w
        ml_model = self.ml_ensemble_m if gender == "M" else self.ml_ensemble_w
        nn_trainer = self.tan_trainer_m if gender == "M" else self.tan_trainer_w
        gnn_trainer = self.gnn_trainer_m if gender == "M" else self.gnn_trainer_w

        # --- ML Predictions ---
        # Filter sample submission to this gender
        parts = sample_sub["ID"].str.split("_", expand=True)
        team_a_ids = parts[1].astype(int)
        if gender == "M":
            gender_mask = team_a_ids.between(MEN_ID_MIN, MEN_ID_MAX)
        else:
            gender_mask = team_a_ids.between(WOMEN_ID_MIN, WOMEN_ID_MAX)
        gender_sub = sample_sub[gender_mask].copy()

        if gender_sub.empty:
            logger.warning("No %s matchups in sample submission.", gender)
            return pd.DataFrame(columns=["ID", "Pred"])

        X_pred, template = create_prediction_pairs(
            tf, gender_sub, season=CURRENT_SEASON
        )

        if X_pred.empty:
            template["Pred"] = 0.5
            return template

        # Align feature columns with training model
        train_cols = ml_model.feature_names_
        if train_cols is not None:
            for col in train_cols:
                if col not in X_pred.columns:
                    X_pred[col] = 0.0
            X_pred = X_pred[train_cols]

        ml_preds = ml_model.predict(X_pred)
        pairs = template.copy()
        pairs["Pred_ML"] = ml_preds

        # --- NN Predictions ---
        nn_seq_a, nn_seq_b, nn_summary, nn_template = create_nn_prediction_data(
            seq, tf, sample_sub, CURRENT_SEASON
        )

        if nn_trainer is not None and len(nn_summary) > 0:
            try:
                if hasattr(nn_trainer, '_fallback') and nn_trainer._fallback is not None:
                    nn_preds = nn_trainer._fallback.predict(nn_summary)
                else:
                    nn_preds = nn_trainer.predict(nn_seq_a, nn_seq_b, nn_summary)
            except Exception as e:
                logger.warning("NN prediction failed for %s: %s", gender, e)
                nn_preds = np.full(len(nn_summary), 0.5, dtype=np.float32)
        else:
            nn_preds = np.full(len(pairs), 0.5, dtype=np.float32)

        # Align NN predictions to ML prediction order
        nn_aligned = self._align_predictions(
            nn_template if nn_trainer is not None else None,
            nn_preds,
            pairs["ID"].values,
        )

        # --- GNN Predictions ---
        gnn_preds = np.full(len(pairs), 0.5, dtype=np.float32)

        if gnn_trainer is not None and sgraphs:
            try:
                gnn_sg, gnn_a_idx, gnn_b_idx, gnn_valid, gnn_template = (
                    create_gnn_prediction_data(sgraphs, sample_sub, CURRENT_SEASON)
                )
                if gnn_sg is not None:
                    if hasattr(gnn_trainer, '_fallback') and gnn_trainer._fallback is not None:
                        # Fallback: use summary features (reuse NN summary data)
                        if nn_trainer is not None and len(nn_summary) > 0:
                            gnn_raw = gnn_trainer._fallback.predict(nn_summary)
                        else:
                            gnn_raw = np.full(len(gnn_template), 0.5, dtype=np.float32)
                    else:
                        gnn_raw = gnn_trainer.predict(
                            gnn_sg, gnn_a_idx, gnn_b_idx, gnn_valid
                        )
                    # Align GNN predictions to ML prediction order
                    gnn_aligned = self._align_predictions(
                        gnn_template, gnn_raw, pairs["ID"].values
                    )
                    gnn_preds = gnn_aligned
            except Exception as e:
                logger.warning("GNN prediction failed for %s: %s", gender, e)

        # --- ACO Corrections ---
        matchup_ids = pairs["ID"].values.tolist()
        aco_preds, confidences, observations = self.aco.observe_and_correct(
            matchup_ids, ml_preds, nn_aligned, CURRENT_SEASON
        )

        # --- PROMETHEUS Fusion ---
        # v2.12: Pass gender + seed_diffs for gender-specific stacker
        seed_diffs = self._extract_seed_diffs(matchup_ids, gender)
        final_preds = self._fuse_predictions(
            ml_preds, nn_aligned, gnn_preds, aco_preds, confidences,
            gender=gender, seed_diffs=seed_diffs,
        )

        # Build output DataFrame
        result = pd.DataFrame({
            "ID": pairs["ID"],
            "Pred": final_preds,
        })

        logger.info("%s PROMETHEUS: %d predictions (mean=%.4f, std=%.4f)",
                    gender, len(result), final_preds.mean(), final_preds.std())

        return result

    def _align_predictions(
        self,
        nn_template: Optional[pd.DataFrame],
        nn_preds: np.ndarray,
        target_ids: np.ndarray,
    ) -> np.ndarray:
        """Align NN predictions to ML prediction IDs."""
        if nn_template is None or len(nn_preds) == 0:
            return np.full(len(target_ids), 0.5, dtype=np.float32)

        # Build lookup: ID → prediction
        nn_lookup = dict(zip(nn_template["ID"].values, nn_preds))

        aligned = np.array([
            nn_lookup.get(mid, 0.5) for mid in target_ids
        ], dtype=np.float32)

        return aligned

    # ───────────────────────────────────────────────────────────────────────
    # Full Pipeline
    # ───────────────────────────────────────────────────────────────────────

    def run_full_pipeline(
        self,
        output_name: str = "submission_prometheus.csv",
    ) -> Path:
        """Run the complete PROMETHEUS pipeline end-to-end.

        Returns
        -------
        Path to the generated submission CSV.
        """
        logger.info("╔═══════════════════════════════════════════════════════════╗")
        logger.info("║               PROMETHEUS FRAMEWORK v2.0                  ║")
        logger.info("║   ML × TAN × GINE × Adversarial Coach  (4-Pipeline)     ║")
        logger.info("╚═══════════════════════════════════════════════════════════╝")

        total_t0 = time.time()

        # Execute pipeline steps
        self.step_load_data()
        self.step_build_features()
        self.step_train_ml()
        self.step_train_nn()
        self.step_train_gnn()
        self.step_setup_agent()
        self.step_validate()

        men_sub, women_sub = self.step_predict()

        # Generate final submission
        output_path = generate_submission(
            men_sub, women_sub,
            self.ds.sample_sub_stage2,
            self.pipeline_cfg,
            output_name,
        )

        total_time = time.time() - total_t0
        logger.info("═══ PROMETHEUS complete in %.1fs ═══", total_time)

        return output_path

    def generate_report(self) -> str:
        """Generate a comprehensive PROMETHEUS validation report."""
        lines = [
            "╔═══════════════════════════════════════════════════════════════╗",
            "║            PROMETHEUS FRAMEWORK — VALIDATION REPORT          ║",
            "╚═══════════════════════════════════════════════════════════════╝",
            "",
        ]

        if not self.cv_results or not self.cv_results.get("prometheus_brier"):
            lines.append("No validation results available. Run step_validate() first.")
            return "\n".join(lines)

        r = self.cv_results

        lines.append(f"{'Season':<12s} {'ML':>8s} {'NN':>8s} {'GNN':>8s} {'PROMETHEUS':>12s} {'N':>6s}")
        lines.append("─" * 56)

        for i, season in enumerate(r["seasons"]):
            lines.append(
                f"{season:<12s} "
                f"{r['ml_brier'][i]:8.4f} "
                f"{r['nn_brier'][i]:8.4f} "
                f"{r['gnn_brier'][i]:8.4f} "
                f"{r['prometheus_brier'][i]:12.4f} "
                f"{r['n_samples'][i]:6d}"
            )

        lines.append("─" * 56)
        lines.append(
            f"{'MEAN':<12s} "
            f"{np.mean(r['ml_brier']):8.4f} "
            f"{np.mean(r['nn_brier']):8.4f} "
            f"{np.mean(r['gnn_brier']):8.4f} "
            f"{np.mean(r['prometheus_brier']):12.4f} "
            f"{sum(r['n_samples']):6d}"
        )

        # Pipeline status
        lines.append("")
        lines.append("Pipeline Status:")
        lines.append(f"  ML Ensemble:  {'ACTIVE' if self.ml_ensemble_m else 'NOT TRAINED'}")
        lines.append(f"  TAN (NN):     {'ACTIVE' if self.tan_trainer_m else 'FALLBACK'}")
        lines.append(f"  GINE (GNN):   {'ACTIVE' if self.gnn_trainer_m else 'FALLBACK'}")
        lines.append(f"  ACO (Agent):  {'ACTIVE' if self.aco else 'NOT INITIALIZED'}")
        lines.append(f"  PyTorch:      {'AVAILABLE' if TORCH_AVAILABLE else 'NOT INSTALLED'}")
        lines.append(f"  PyG:          {'AVAILABLE' if PYG_AVAILABLE else 'NOT INSTALLED'}")

        # Configuration
        lines.append("")
        lines.append("PROMETHEUS Weights:")
        pcfg = self.prometheus_cfg
        lines.append(f"  ML: {pcfg.ml_weight:.2f}  |  NN: {pcfg.nn_weight:.2f}  |  GNN: {pcfg.gnn_weight:.2f}  |  ACO: {pcfg.aco_weight:.2f}")
        lines.append(f"  Clip: [{pcfg.clip_low}, {pcfg.clip_high}]")

        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# CLI Entry Point
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    """Run PROMETHEUS from command line."""
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="PROMETHEUS: Unified NCAA Basketball Prediction Framework"
    )
    parser.add_argument(
        "--mode", choices=["full", "validate", "predict"],
        default="full",
        help="Pipeline mode: full (train+validate+predict), validate, predict"
    )
    parser.add_argument(
        "--stage", choices=["1", "2", "both"],
        default="2",
        help="Competition stage: 1 (2022-2025 all pairs), 2 (2026 tournament), both"
    )
    parser.add_argument(
        "--output", default="submission_prometheus.csv",
        help="Output submission filename"
    )
    parser.add_argument(
        "--ml-weight", type=float, default=0.35,
        help="ML ensemble weight"
    )
    parser.add_argument(
        "--nn-weight", type=float, default=0.25,
        help="Neural network weight"
    )
    parser.add_argument(
        "--gnn-weight", type=float, default=0.15,
        help="Graph neural network weight"
    )
    parser.add_argument(
        "--aco-weight", type=float, default=0.25,
        help="ACO agent weight"
    )
    args = parser.parse_args()

    prometheus_cfg = PrometheusConfig(
        ml_weight=args.ml_weight,
        nn_weight=args.nn_weight,
        gnn_weight=args.gnn_weight,
        aco_weight=args.aco_weight,
    )

    orchestrator = PrometheusOrchestrator(prometheus_cfg=prometheus_cfg)

    if args.mode == "full":
        # Stage 2 (default or "both")
        if args.stage in ("2", "both"):
            orchestrator.run_full_pipeline(args.output)

        # Stage 1 — invokes standalone full-pipeline generator
        if args.stage in ("1", "both"):
            logger.info("═══ Launching Stage 1 PROMETHEUS pipeline ═══")
            from generate_stage1_prometheus import main as stage1_main
            stage1_main()

    elif args.mode == "validate":
        orchestrator.step_load_data()
        orchestrator.step_build_features()
        orchestrator.step_train_ml()
        orchestrator.step_train_nn()
        orchestrator.step_train_gnn()
        orchestrator.step_setup_agent()
        orchestrator.step_validate()
        print(orchestrator.generate_report())
    elif args.mode == "predict":
        orchestrator.step_load_data()
        orchestrator.step_build_features()
        orchestrator.step_train_ml()
        orchestrator.step_train_nn()
        orchestrator.step_train_gnn()
        orchestrator.step_setup_agent()
        men_sub, women_sub = orchestrator.step_predict()
        generate_submission(
            men_sub, women_sub,
            orchestrator.ds.sample_sub_stage2,
            orchestrator.pipeline_cfg,
            args.output,
        )

    print(orchestrator.generate_report())


if __name__ == "__main__":
    main()
