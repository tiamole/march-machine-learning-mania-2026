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
    """XGBoost hyperparameters."""
    n_estimators: int = 300
    max_depth: int = 5
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: int = 5
    gamma: float = 0.1
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0
    objective: str = "binary:logistic"
    eval_metric: str = "logloss"
    seed: int = RANDOM_SEED


@dataclass
class LGBMConfig:
    """LightGBM hyperparameters."""
    n_estimators: int = 300
    max_depth: int = 5
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_samples: int = 20
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0
    objective: str = "binary"
    metric: str = "binary_logloss"
    seed: int = RANDOM_SEED
    verbose: int = -1


@dataclass
class LogRegConfig:
    """Logistic Regression hyperparameters."""
    C: float = 1.0
    max_iter: int = 2000
    solver: str = "lbfgs"
    penalty: str = "l2"
    random_state: int = RANDOM_SEED


# ═══════════════════════════════════════════════════════════════════════════════
# Ensemble & Calibration Settings
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class EnsembleConfig:
    """Ensemble and calibration settings."""
    # Initial model weights [XGB, LGBM, LogReg]
    model_weights: List[float] = field(default_factory=lambda: [0.40, 0.40, 0.20])
    # Prediction clipping range (prevents catastrophic Brier loss on upsets)
    clip_low: float = 0.025
    clip_high: float = 0.975
    # Whether to apply isotonic calibration
    use_isotonic_calibration: bool = True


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
# Master Pipeline Config
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class PipelineConfig:
    """Top-level pipeline configuration."""
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    xgb: XGBConfig = field(default_factory=XGBConfig)
    lgbm: LGBMConfig = field(default_factory=LGBMConfig)
    logreg: LogRegConfig = field(default_factory=LogRegConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    random_seed: int = RANDOM_SEED
    current_season: int = CURRENT_SEASON
    train_separate_gender_models: bool = True

    def __post_init__(self):
        """Set global random seeds for reproducibility."""
        import numpy as np
        import random
        random.seed(self.random_seed)
        np.random.seed(self.random_seed)
