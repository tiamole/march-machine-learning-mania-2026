"""
Central Configuration — March Machine Learning Mania 2026
=========================================================
All hyperparameters, file paths, and pipeline settings in one place.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Optional

# ═══════════════════════════════════════════════════════════════════════════════
# Paths
# ═══════════════════════════════════════════════════════════════════════════════
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
MODELS_DIR = OUTPUT_DIR / "models"
SUBMISSIONS_DIR = OUTPUT_DIR / "submissions"

for d in [DATA_DIR, OUTPUT_DIR, MODELS_DIR, SUBMISSIONS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
# Global Constants
# ═══════════════════════════════════════════════════════════════════════════════
RANDOM_SEED = 42
CURRENT_SEASON = 2026

# Men's TeamID range: 1000-1999;  Women's TeamID range: 3000-3999
MEN_ID_MIN = 1000
MEN_ID_MAX = 1999
WOMEN_ID_MIN = 3000
WOMEN_ID_MAX = 3999

# Seasons with detailed box-score data available
MEN_DETAILED_START = 2003
WOMEN_DETAILED_START = 2010

# ═══════════════════════════════════════════════════════════════════════════════
# Feature Engineering Settings
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class FeatureConfig:
    """Settings for the feature engineering pipeline."""
    # Minimum games played to compute reliable stats
    min_games: int = 5
    # Rolling window for momentum features (last N games)
    momentum_window: int = 10
    # Whether to use Massey ordinals (men only)
    use_massey_ordinals: bool = True
    # Top N ranking systems to average
    top_ranking_systems: int = 15
    # Ranking systems to prioritize (well-known, consistent)
    priority_systems: List[str] = field(default_factory=lambda: [
        "POM",  # Pomeroy (KenPom)
        "SAG",  # Sagarin
        "MOR",  # Sonny Moore
        "DOL",  # Dolphin
        "COL",  # Colley
        "RPI",  # Rating Percentage Index
        "AP",   # Associated Press
        "USA",  # USA Today
        "WOL",  # Jeff Wolfe
        "RTH",  # Rothman
        "WLK",  # Walke
        "DOK",  # Dokter Entropy
        "MAS",  # Massey
        "TRK",  # TeamRankings
        "SEL",  # Sagarin (ELO)
    ])


# ═══════════════════════════════════════════════════════════════════════════════
# Model Hyperparameters
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class XGBConfig:
    """XGBoost hyperparameters (tuned for small NCAA tournament datasets)."""
    n_estimators: int = 1600       # v2.5 A19: doubled from 800 (more headroom for lower LR + early stopping)
    max_depth: int = 5
    learning_rate: float = 0.01    # v2.5 A19: halved from 0.02 (finer-grained boosting)
    subsample: float = 0.75
    colsample_bytree: float = 0.65
    min_child_weight: int = 10
    gamma: float = 0.20
    reg_alpha: float = 0.20
    reg_lambda: float = 2.0
    objective: str = "binary:logistic"
    eval_metric: str = "logloss"
    seed: int = RANDOM_SEED


@dataclass
class LGBMConfig:
    """LightGBM hyperparameters (tuned for small NCAA tournament datasets)."""
    n_estimators: int = 1600       # v2.5 A19: doubled from 800 (more headroom for lower LR + early stopping)
    max_depth: int = 5
    num_leaves: int = 20
    learning_rate: float = 0.01    # v2.5 A19: halved from 0.02 (finer-grained boosting)
    subsample: float = 0.75
    colsample_bytree: float = 0.65
    min_child_samples: int = 30
    reg_alpha: float = 0.20
    reg_lambda: float = 2.0
    min_gain_to_split: float = 0.03
    objective: str = "binary"
    metric: str = "binary_logloss"
    seed: int = RANDOM_SEED
    verbose: int = -1


@dataclass
class LogRegConfig:
    """Logistic Regression hyperparameters."""
    C: float = 0.5
    max_iter: int = 2000
    solver: str = "lbfgs"
    random_state: int = RANDOM_SEED


@dataclass
class CatBoostConfig:
    """CatBoost hyperparameters (ordered boosting reduces overfitting on small data)."""
    iterations: int = 1600          # v2.5 A19: doubled from 800 (more headroom for lower LR + early stopping)
    depth: int = 5
    learning_rate: float = 0.012    # v2.5 A19: halved from 0.025 (finer-grained boosting)
    l2_leaf_reg: float = 5.0
    subsample: float = 0.75
    colsample_bylevel: float = 0.65
    random_strength: float = 2.0
    min_data_in_leaf: int = 15
    border_count: int = 128
    loss_function: str = "Logloss"
    eval_metric: str = "Logloss"
    bootstrap_type: str = "Bernoulli"
    random_seed: int = RANDOM_SEED
    verbose: int = 0


@dataclass
class ElasticNetConfig:
    """ElasticNet (L1+L2) Logistic Regression — automatic feature pruning.

    Combines L1 sparsity (feature selection) with L2 ridge shrinkage.
    On 55 features with ~2,600 samples, L1 zeros out noisy features
    that pure L2 LogReg keeps. Requires solver='saga'.
    """
    C: float = 0.5
    l1_ratio: float = 0.5          # 0=pure L2, 1=pure L1, 0.5=balanced
    max_iter: int = 3000
    random_state: int = RANDOM_SEED


@dataclass
class RandomForestConfig:
    """Random Forest — bagging diversifier (decorrelated trees).

    Unlike GBDTs (sequential correction), RF builds independent trees
    on bootstrap samples with random feature subsets. Naturally
    well-calibrated and provides a "wisdom of crowds" effect.
    Shallow + heavily regularized for 2,600 samples.
    """
    n_estimators: int = 500
    max_depth: int = 8
    min_samples_leaf: int = 10
    max_features: str = "sqrt"
    random_state: int = RANDOM_SEED


@dataclass
class ExtraTreesConfig:
    """ExtraTrees — extremely randomized bagging.

    Even more randomized than RF: splits are chosen completely at random
    (not optimized). This extreme randomization provides stronger
    regularization and lower variance, especially on small datasets.
    Often pairs well with RF in ensembles due to complementary biases.
    """
    n_estimators: int = 500
    max_depth: int = 8
    min_samples_leaf: int = 10
    max_features: str = "sqrt"
    random_state: int = RANDOM_SEED


@dataclass
class BayesianRidgeConfig:
    """Bayesian Ridge Regression — uncertainty-aware linear model.

    Places priors on regression coefficients and noise, estimating
    posterior distributions via evidence maximization. Naturally
    shrinks coefficients for noisy features (vital for Women's
    tournament where parity is lower). Prevents overconfidence.
    """
    alpha_1: float = 1e-6
    alpha_2: float = 1e-6
    lambda_1: float = 1e-6
    lambda_2: float = 1e-6
    max_iter: int = 300


# ═══════════════════════════════════════════════════════════════════════════════
# Ensemble & Calibration Settings
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class EnsembleConfig:
    """Ensemble and calibration settings."""
    # v2.16: 10-model ensemble weights
    # [XGB, LGBM, CatBoost, LogReg, ElasticNet, RF, ExtraTrees, Elo/BT, BayesianRidge, SeedBaseline]
    model_weights: List[float] = field(default_factory=lambda: [
        0.15, 0.15, 0.15,   # GBDT trio (0.45 total)
        0.05, 0.05,          # Linear duo: LogReg L2, ElasticNet L1+L2 (0.10)
        0.10, 0.10,          # Bagging duo: RF, ExtraTrees (0.20)
        0.10,                # Elo/Bradley-Terry (0.10)
        0.08,                # Bayesian Ridge (0.08)
        0.07,                # Seed Baseline (0.07)
    ])
    # Use only difference features for training (avoids overfitting on raw A/B)
    diff_features_only: bool = True
    # Prediction clipping range (prevents catastrophic Brier loss on upsets)
    clip_low: float = 0.025
    clip_high: float = 0.975
    # Whether to apply isotonic calibration
    use_isotonic_calibration: bool = True


@dataclass
class GenderEnsembleConfig:
    """v2.18: Gender-specific ensemble model selection and calibration.

    Per-model Brier ablation (v2.17 job 43431822) showed:
      - Men: ensemble (0.2041) WORSE than 7/10 individual models.
             Top models: RF(0.1911), ET(0.1932), Seed(0.1933), XGB(0.1975).
             Root cause: BetaCalibrator warps Men's predictions (M 2023:
             raw 0.2137 → post-cal 0.2506, +0.0369 damage).
      - Women: ensemble (0.1441) BETTER than ALL individual models.
               Diversity helps; Beta calibration is net positive.

    Strategy:
      - Men: 5-model RF/bagging-heavy, temperature scaling (can't warp)
      - Women: 6-model broad diversity, Beta calibration (net positive)
    """
    # ── Men's ensemble: bagging-heavy, temperature scaling ──
    men_models: List[str] = field(default_factory=lambda: [
        "random_forest", "extratrees", "catboost", "xgb", "seed_baseline",
    ])
    men_weights: List[float] = field(default_factory=lambda: [
        0.30, 0.25, 0.20, 0.15, 0.10,
    ])
    men_calibration: str = "temperature"  # "temperature" | "beta" | "none"

    # ── Women's ensemble: broad diversity, Beta calibration ──
    women_models: List[str] = field(default_factory=lambda: [
        "random_forest", "catboost", "elasticnet", "extratrees",
        "seed_baseline", "bayesian_ridge",
    ])
    women_weights: List[float] = field(default_factory=lambda: [
        0.22, 0.20, 0.18, 0.18, 0.14, 0.08,
    ])
    women_calibration: str = "beta"  # "temperature" | "beta" | "none"


# ═══════════════════════════════════════════════════════════════════════════════
# Validation Settings
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class ValidationConfig:
    """Temporal cross-validation settings."""
    # Validation seasons (train on all prior, validate on each)
    # Note: 2020 excluded — no tournament held due to COVID-19
    val_seasons: List[int] = field(default_factory=lambda: [
        2019, 2021, 2022, 2023, 2024, 2025
    ])
    # Minimum training seasons before first validation fold
    min_train_seasons: int = 10


# ═══════════════════════════════════════════════════════════════════════════════
# Neural Network Settings (PROMETHEUS — Temporal Attention Network)
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class NNConfig:
    """Temporal Attention Network hyperparameters."""
    d_model: int = 64             # v2.4 A13: shrunk from 96 (reduce overfitting on ~2500 samples)
    n_heads: int = 4
    n_encoder_layers: int = 3
    dropout: float = 0.25         # v2.4 A14: increased from 0.15 (stronger regularization)
    ff_dim: int = 128             # v2.4 A13: shrunk from 192 (proportional to d_model)
    cross_attn_heads: int = 4
    mlp_hidden: int = 96          # v2.4 A13: shrunk from 160
    mlp_hidden2: int = 48         # v2.4 A13: shrunk from 80
    learning_rate: float = 4e-4   # v2.4: reduced from 6e-4 (slower for smaller model)
    weight_decay: float = 3e-4
    batch_size: int = 64
    epochs: int = 60              # v2.4: reduced from 80 (prevent overfitting)
    patience: int = 12            # v2.4: reduced from 18 (faster early stopping)
    seed: int = RANDOM_SEED


# ═══════════════════════════════════════════════════════════════════════════════
# Graph Neural Network Settings (PROMETHEUS — GINE)
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class GNNConfig:
    """GINE (Graph Isomorphism Network with Edge Features) hyperparameters."""
    node_hidden_dim: int = 128
    n_layers: int = 4
    dropout: float = 0.15          # v2.2: reverted from 0.20 (A05 — v2.0 was 0.15)
    train_eps: bool = True
    mlp_hidden: int = 128
    mlp_hidden2: int = 64
    learning_rate: float = 5e-4    # v2.2: reverted from 3e-4 (A05 — v2.0 was 5e-4)
    weight_decay: float = 4e-4
    epochs: int = 100              # v2.2: reverted from 120 (A05 — v2.0 was 100)
    patience: int = 20             # v2.2: reverted from 25 (A05 — v2.0 was 20)
    seed: int = RANDOM_SEED


# ═══════════════════════════════════════════════════════════════════════════════
# Agentic AI Settings (PROMETHEUS — Adversarial Coach Observer)
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class AgentConfig:
    """Adversarial Coach Observer hyperparameters."""
    calibration_bins: int = 10
    overconfidence_threshold: float = 0.03
    historical_upset_weight: float = 0.25
    momentum_upset_boost: float = 0.10
    disagreement_penalty: float = 0.15
    max_correction: float = 0.15
    min_confidence: float = 0.3
    max_confidence: float = 1.0


# ═══════════════════════════════════════════════════════════════════════════════
# PROMETHEUS Fusion Settings
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class PrometheusWeights:
    """Pipeline weights for PROMETHEUS unified framework."""
    ml_weight: float = 0.45       # v2.3 A09: increased from 0.35 (ML is strongest pipeline)
    nn_weight: float = 0.10       # v2.3 A09: decreased from 0.25 (NN has negative meta coeff)
    gnn_weight: float = 0.20      # v2.3 A09: increased from 0.15
    aco_weight: float = 0.25      # unchanged
    # Fallback weights when NN/GNN pipelines are unavailable
    ml_weight_no_nn: float = 0.55
    gnn_weight_no_nn: float = 0.20
    aco_weight_no_nn: float = 0.25
    ml_weight_no_gnn: float = 0.40
    nn_weight_no_gnn: float = 0.30
    aco_weight_no_gnn: float = 0.30
    ml_weight_fallback: float = 0.60
    aco_weight_fallback: float = 0.40


# ═══════════════════════════════════════════════════════════════════════════════
# Master Pipeline Config
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class PipelineConfig:
    """Top-level pipeline configuration."""
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    xgb: XGBConfig = field(default_factory=XGBConfig)
    lgbm: LGBMConfig = field(default_factory=LGBMConfig)
    catboost: CatBoostConfig = field(default_factory=CatBoostConfig)
    logreg: LogRegConfig = field(default_factory=LogRegConfig)
    elasticnet: ElasticNetConfig = field(default_factory=ElasticNetConfig)
    random_forest: RandomForestConfig = field(default_factory=RandomForestConfig)
    extratrees: ExtraTreesConfig = field(default_factory=ExtraTreesConfig)
    bayesian_ridge: BayesianRidgeConfig = field(default_factory=BayesianRidgeConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    gender_ensemble: GenderEnsembleConfig = field(default_factory=GenderEnsembleConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    nn: NNConfig = field(default_factory=NNConfig)
    gnn: GNNConfig = field(default_factory=GNNConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    prometheus: PrometheusWeights = field(default_factory=PrometheusWeights)
    random_seed: int = RANDOM_SEED
    current_season: int = CURRENT_SEASON
    train_separate_gender_models: bool = True

    def __post_init__(self):
        """Set global random seeds for reproducibility."""
        import numpy as np
        import random
        random.seed(self.random_seed)
        np.random.seed(self.random_seed)
        try:
            import torch
            torch.manual_seed(self.random_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.random_seed)
        except ImportError:
            pass
