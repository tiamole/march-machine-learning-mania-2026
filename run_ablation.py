#!/usr/bin/env python3
"""
PROMETHEUS Ablation Runner — Systematic Experiment Framework
=============================================================
Runs a single ablation experiment with config overrides, structured logging,
and machine-parseable results output.

Usage
-----
    # Run a specific ablation by ID
    python run_ablation.py --ablation A08

    # Run with explicit config overrides (JSON)
    python run_ablation.py --ablation A28 --overrides '{"clip_low": 0.05, "clip_high": 0.95}'

    # Run baseline (no changes) for reproducibility check
    python run_ablation.py --ablation A02

    # List all available ablations
    python run_ablation.py --list

    # Dry-run: print config diff without executing
    python run_ablation.py --ablation A08 --dry-run

Author  : Taiwo Feyijimi
Date    : March 2026
"""

import argparse
import json
import logging
import os
import sys
import time
from copy import deepcopy
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# ── Pipeline imports ────────────────────────────────────────────────────────
from config import (
    PipelineConfig, DATA_DIR, OUTPUT_DIR, MODELS_DIR,
    RANDOM_SEED, CURRENT_SEASON,
    XGBConfig, LGBMConfig, CatBoostConfig, LogRegConfig,
    ElasticNetConfig, RandomForestConfig, ExtraTreesConfig,
    BayesianRidgeConfig, EnsembleConfig, GenderEnsembleConfig,
    NNConfig, GNNConfig, AgentConfig, PrometheusWeights,
    ValidationConfig, FeatureConfig,
)

# ── Logging ────────────────────────────────────────────────────────────────
LOG_FMT = "%(asctime)s [%(levelname)-8s] %(name)-25s │ %(message)s"
LOG_DATE = "%Y-%m-%d %H:%M:%S"

logger = logging.getLogger("ablation")

# ── Results directory ──────────────────────────────────────────────────────
ABLATION_DIR = OUTPUT_DIR / "ablations"
ABLATION_DIR.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Experiment Registry
# ═══════════════════════════════════════════════════════════════════════════════

def get_experiment_registry() -> Dict[str, Dict[str, Any]]:
    """Return all ablation experiment definitions.

    Each entry maps ablation_id → {
        "tier": int,
        "layer": str,
        "description": str,
        "hypothesis": str,
        "status": "done" | "pending" | "blocked",
        "overrides": dict of config overrides to apply,
        "disable_pipelines": list of pipelines to disable (e.g., ["nn", "gnn"]),
        "custom_fn": optional callable name for complex ablations,
        "kill_threshold": float (Brier threshold for early kill),
        "done_version": str or None (version where this was implemented),
    }
    """
    return {
        # ═══ TIER 0: Sanity & Correctness ═══════════════════════════════════
        "A00": {
            "tier": 0,
            "layer": "J",
            "description": "Audit ACO residual learner — verify no OOF data leak",
            "hypothesis": "ACO residual is trained on OOF data also used for meta-learner evaluation",
            "status": "done",
            "done_version": "v2.18",
            "done_notes": "ACO residual uses standard 2-level stacking on cleanly-produced expanding-window OOF. "
                          "Residual trains on (all_ml, all_nn, all_labels) from CV folds. Not a leak per se, "
                          "but residual + meta both learn from same OOF → correlated error. Acceptable for low-capacity models.",
            "overrides": {},
        },
        "A01": {
            "tier": 0,
            "layer": "I",
            "description": "Audit BetaCalibrator — verify calibration data source",
            "hypothesis": "BetaCalibrator fitted on same data used for training trees causes over-confidence",
            "status": "done",
            "done_version": "v2.18",
            "done_notes": "Gender-specific calibration: Men=TemperatureScaler (single param, can't warp), "
                          "Women=BetaCalibrator. Both fitted on X_es_val (20% hold-out from TRAIN data in each CV fold), "
                          "NOT on the actual val fold. Clean design.",
            "overrides": {},
        },
        "A02": {
            "tier": 0,
            "layer": "D",
            "description": "Baseline reproducibility — identical config + seed must match",
            "hypothesis": "Two runs with seed=42 should produce identical Brier to 4 decimal places",
            "status": "pending",
            "overrides": {},
            "kill_threshold": None,
        },
        "A03": {
            "tier": 0,
            "layer": "E",
            "description": "ML-only pipeline (no NN, GNN, ACO)",
            "hypothesis": "ML-only provides competitive floor; others add marginal signal",
            "status": "pending",
            "overrides": {
                "prometheus_weights": {"ml_weight": 1.0, "nn_weight": 0.0, "gnn_weight": 0.0, "aco_weight": 0.0},
            },
            "disable_pipelines": ["nn", "gnn", "aco"],
            "kill_threshold": None,
        },

        # ═══ TIER 1: Highest-ROI Score Gains ═══════════════════════════════
        "A04": {
            "tier": 1,
            "layer": "G",
            "description": "Tree early stopping in CV folds (50 rounds)",
            "hypothesis": "Full 800 rounds overtrains on small folds",
            "status": "done",
            "done_version": "v2.5",
            "done_notes": "80/20 train split for ES, 50-round patience. n_estimators doubled to 1600 to "
                          "give headroom. LR halved to 0.01 for finer boosting with ES.",
            "overrides": {},
        },
        "A05": {
            "tier": 1,
            "layer": "G",
            "description": "Revert GNN hyperparameters to v2.0",
            "hypothesis": "v2.1 GNN regressed from v2.0; reverting restores performance",
            "status": "done",
            "done_version": "v2.2",
            "done_notes": "GNN config: lr=5e-4, dropout=0.15, epochs=100, patience=20 (all v2.0 values).",
            "overrides": {},
        },
        "A06": {
            "tier": 1,
            "layer": "G",
            "description": "Enable NN pretraining in CV folds",
            "hypothesis": "Pretraining helps NN converge better on small fold data",
            "status": "done",
            "done_version": "v2.6",
            "done_notes": "Pretrain in CV with temporal filtering (v2.7 fix: only use seasons < val_season). "
                          "Safe with MSELoss. Label smoothing removed in v2.8.",
            "overrides": {},
        },
        "A07": {
            "tier": 1,
            "layer": "J",
            "description": "Meta-learner regularization sweep",
            "hypothesis": "C=1.0 may overfit on 800 OOF samples",
            "status": "done",
            "done_version": "v2.8",
            "done_notes": "alpha=2.0 (C=0.5) gave best meta Brier 0.1648. Used in both global and gender stackers.",
            "overrides": {},
        },
        "A08": {
            "tier": 1,
            "layer": "J",
            "description": "Drop NN from meta-learner entirely",
            "hypothesis": "NN has negative meta coefficient (-0.248) and weight already reduced to 0.10",
            "status": "pending",
            "overrides": {
                "prometheus_weights": {"nn_weight": 0.0, "ml_weight": 0.50, "gnn_weight": 0.25, "aco_weight": 0.25},
            },
            "disable_pipelines": ["nn"],
            "kill_threshold": 0.175,
        },
        "A09": {
            "tier": 1,
            "layer": "J",
            "description": "Optimize PROMETHEUS fusion weights",
            "hypothesis": "Default weights may not be optimal",
            "status": "done",
            "done_version": "v2.3",
            "done_notes": "Weights optimized to ml=0.45, nn=0.10, gnn=0.20, aco=0.25.",
            "overrides": {},
        },
        "A10": {
            "tier": 1,
            "layer": "C",
            "description": "Feature selection — top-K by importance",
            "hypothesis": "Noise features hurt small-data generalization",
            "status": "pending",
            "overrides": {},
            "custom_fn": "ablation_feature_selection",
            "kill_threshold": 0.175,
        },

        # ═══ TIER 2: Architecture & Representation ═════════════════════════
        "A11": {
            "tier": 2,
            "layer": "E",
            "description": "Drop CatBoost from ensemble",
            "hypothesis": "v2.0 3-model had better Stage 2 CV; CatBoost may add noise",
            "status": "pending",
            "overrides": {
                "gender_ensemble": {
                    "men_models": ["random_forest", "extratrees", "xgb", "seed_baseline"],
                    "men_weights": [0.35, 0.30, 0.20, 0.15],
                    "women_models": ["random_forest", "elasticnet", "extratrees", "seed_baseline", "bayesian_ridge"],
                    "women_weights": [0.28, 0.22, 0.22, 0.16, 0.12],
                },
            },
            "kill_threshold": 0.175,
        },
        "A12": {
            "tier": 2,
            "layer": "E",
            "description": "Remove GNN pipeline entirely — 3-pipeline system",
            "hypothesis": "GNN Brier is poor; removing simplifies and may improve",
            "status": "pending",
            "overrides": {
                "prometheus_weights": {"ml_weight": 0.50, "nn_weight": 0.15, "gnn_weight": 0.0, "aco_weight": 0.35},
            },
            "disable_pipelines": ["gnn"],
            "kill_threshold": 0.180,
        },
        "A13": {
            "tier": 2,
            "layer": "F",
            "description": "TAN depth sweep (1, 2, 3, 4 encoder layers)",
            "hypothesis": "3 layers may be too deep for 35-timestep sequences",
            "status": "done",
            "done_version": "v2.4",
            "done_notes": "d_model=64, ff_dim=128, mlp_hidden=96/48 (shrunk from 96/192/160/80). "
                          "dropout=0.25 (increased from 0.15). Epochs=60, patience=12.",
            "overrides": {},
        },
        "A14": {
            "tier": 2,
            "layer": "F",
            "description": "TAN d_model sweep",
            "hypothesis": "d_model=96 may be suboptimal",
            "status": "done",
            "done_version": "v2.4",
            "done_notes": "d_model shrunk to 64 (from 96). Proportional reduction in ff_dim/MLP.",
            "overrides": {},
        },
        "A15": {
            "tier": 2,
            "layer": "F",
            "description": "GINE layer count sweep (2, 3, 4, 5 layers)",
            "hypothesis": "4 layers may over-smooth on small seasonal graphs",
            "status": "pending",
            "overrides": {"gnn": {"n_layers": 3}},  # Default override: try 3 layers
            "kill_threshold": 0.19,
            "variants": {
                "A15a": {"gnn": {"n_layers": 2}},
                "A15b": {"gnn": {"n_layers": 3}},
                "A15c": {"gnn": {"n_layers": 5}},
            },
        },
        "A16": {
            "tier": 2,
            "layer": "F",
            "description": "Fix NN/GNN alignment — only evaluate on matched samples",
            "hypothesis": "Padding with 0.5 biases meta-learner input",
            "status": "pending",
            "overrides": {},
            "custom_fn": "ablation_alignment_fix",
        },
        "A17": {
            "tier": 2,
            "layer": "F",
            "description": "Meta-learner model: try Ridge/ElasticNet/XGB",
            "hypothesis": "LogReg(C=0.5) may not be optimal meta-learner",
            "status": "pending",
            "overrides": {},
            "custom_fn": "ablation_meta_model",
            "variants": {
                "A17a": {"meta_model": "ridge", "meta_alpha": 1.0},
                "A17b": {"meta_model": "ridge", "meta_alpha": 5.0},
                "A17c": {"meta_model": "ridge", "meta_alpha": 10.0},
                "A17d": {"meta_model": "elasticnet", "meta_alpha": 2.0, "meta_l1_ratio": 0.3},
            },
        },
        "A18": {
            "tier": 2,
            "layer": "F",
            "description": "Graph construction: undirected vs. directed",
            "hypothesis": "Undirected may capture rivalry symmetry",
            "status": "pending",
            "overrides": {},
            "custom_fn": "ablation_graph_direction",
        },

        # ═══ TIER 3: Training & Regularization Sweeps ══════════════════════
        "A19": {
            "tier": 3,
            "layer": "G",
            "description": "Tree LR + rounds sweep with early stopping",
            "hypothesis": "Jointly optimize LR and n_estimators with ES",
            "status": "done",
            "done_version": "v2.5",
            "done_notes": "LR halved to 0.01 (XGB/LGBM) and 0.012 (CatBoost). "
                          "n_estimators doubled to 1600 with 50-round ES.",
            "overrides": {},
        },
        "A20": {
            "tier": 3,
            "layer": "G",
            "description": "NN optimizer: try OneCycleLR",
            "hypothesis": "Cyclic LR often outperforms ReduceLROnPlateau for transformers",
            "status": "pending",
            "overrides": {"nn": {"scheduler": "onecycle", "learning_rate": 1e-3}},
            "kill_threshold": 0.21,
        },
        "A21": {
            "tier": 3,
            "layer": "G",
            "description": "NN dropout sweep",
            "hypothesis": "0.25 (current v2.4) may not be optimal",
            "status": "pending",
            "variants": {
                "A21a": {"nn": {"dropout": 0.10}},
                "A21b": {"nn": {"dropout": 0.15}},
                "A21c": {"nn": {"dropout": 0.20}},
                "A21d": {"nn": {"dropout": 0.30}},
            },
            "kill_threshold": 0.21,
        },
        "A22": {
            "tier": 3,
            "layer": "G",
            "description": "GNN LR × dropout grid (9 combos)",
            "hypothesis": "Optimal GNN regularization may differ from v2.0 values",
            "status": "pending",
            "variants": {
                "A22a": {"gnn": {"learning_rate": 3e-4, "dropout": 0.10}},
                "A22b": {"gnn": {"learning_rate": 3e-4, "dropout": 0.15}},
                "A22c": {"gnn": {"learning_rate": 3e-4, "dropout": 0.20}},
                "A22d": {"gnn": {"learning_rate": 4e-4, "dropout": 0.10}},
                "A22e": {"gnn": {"learning_rate": 4e-4, "dropout": 0.15}},
                "A22f": {"gnn": {"learning_rate": 4e-4, "dropout": 0.20}},
                "A22g": {"gnn": {"learning_rate": 5e-4, "dropout": 0.10}},
                "A22h": {"gnn": {"learning_rate": 5e-4, "dropout": 0.15}},  # v2.0 baseline
                "A22i": {"gnn": {"learning_rate": 5e-4, "dropout": 0.20}},
            },
        },
        "A23": {
            "tier": 3,
            "layer": "G",
            "description": "Add gradient clipping to NN and GNN (max_norm=1.0)",
            "hypothesis": "Gradient clipping prevents training instability",
            "status": "done",
            "done_version": "v2.7+",
            "done_notes": "NN already clips gradients at 1.0 in train(). GNN may not — check.",
            "overrides": {},
        },
        "A24": {
            "tier": 3,
            "layer": "H",
            "description": "XGB regularization sweep (alpha, lambda, gamma)",
            "hypothesis": "Optimal regularization for XGB under early stopping",
            "status": "pending",
            "variants": {
                "A24a": {"xgb": {"reg_alpha": 0.05, "reg_lambda": 1.0, "gamma": 0.1}},
                "A24b": {"xgb": {"reg_alpha": 0.20, "reg_lambda": 3.0, "gamma": 0.2}},
                "A24c": {"xgb": {"reg_alpha": 0.50, "reg_lambda": 2.0, "gamma": 0.3}},
            },
            "kill_threshold": 0.175,
        },
        "A25": {
            "tier": 3,
            "layer": "H",
            "description": "LGBM num_leaves + min_child_samples sweep",
            "hypothesis": "Leaf-level complexity control jointly optimal",
            "status": "pending",
            "variants": {
                "A25a": {"lgbm": {"num_leaves": 15, "min_child_samples": 20}},
                "A25b": {"lgbm": {"num_leaves": 15, "min_child_samples": 50}},
                "A25c": {"lgbm": {"num_leaves": 31, "min_child_samples": 15}},
                "A25d": {"lgbm": {"num_leaves": 31, "min_child_samples": 30}},
            },
            "kill_threshold": 0.175,
        },
        "A26": {
            "tier": 3,
            "layer": "H",
            "description": "CatBoost l2_leaf_reg sweep",
            "hypothesis": "l2_leaf_reg=5.0 may not be optimal under ES",
            "status": "pending",
            "variants": {
                "A26a": {"catboost": {"l2_leaf_reg": 1.0}},
                "A26b": {"catboost": {"l2_leaf_reg": 3.0}},
                "A26c": {"catboost": {"l2_leaf_reg": 7.0}},
                "A26d": {"catboost": {"l2_leaf_reg": 10.0}},
            },
        },
        "A27": {
            "tier": 3,
            "layer": "H",
            "description": "ACO max_correction sweep",
            "hypothesis": "0.15 may not be optimal correction magnitude",
            "status": "pending",
            "variants": {
                "A27a": {"agent": {"max_correction": 0.05}},
                "A27b": {"agent": {"max_correction": 0.10}},
                "A27c": {"agent": {"max_correction": 0.20}},
            },
        },
        "A28": {
            "tier": 3,
            "layer": "H",
            "description": "Prediction clip bounds sweep",
            "hypothesis": "Optimal clip range balances upset risk vs. prediction confidence",
            "status": "pending",
            "variants": {
                "A28a": {"clip": {"clip_low": 0.01, "clip_high": 0.99}},
                "A28b": {"clip": {"clip_low": 0.02, "clip_high": 0.98}},
                "A28c": {"clip": {"clip_low": 0.03, "clip_high": 0.97}},
                "A28d": {"clip": {"clip_low": 0.05, "clip_high": 0.95}},
            },
        },

        # ═══ TIER 4: Calibration & Ensemble Variations ═════════════════════
        "A29": {
            "tier": 4,
            "layer": "I",
            "description": "Remove calibration entirely (raw ML ensemble)",
            "hypothesis": "Post-hoc calibration may overfit on small data",
            "status": "pending",
            "overrides": {
                "gender_ensemble": {
                    "men_calibration": "none",
                    "women_calibration": "none",
                },
            },
        },
        "A30": {
            "tier": 4,
            "layer": "I",
            "description": "Isotonic calibration instead of Beta/Temperature",
            "hypothesis": "Non-parametric calibration may be more flexible",
            "status": "pending",
            "overrides": {
                "gender_ensemble": {
                    "men_calibration": "isotonic",
                    "women_calibration": "isotonic",
                },
            },
        },
        "A31": {
            "tier": 4,
            "layer": "I",
            "description": "Temperature scaling on meta-learner output",
            "hypothesis": "Post-meta temperature may improve calibration",
            "status": "pending",
            "overrides": {},
            "custom_fn": "ablation_meta_temperature",
        },
        "A32": {
            "tier": 4,
            "layer": "J",
            "description": "ML ensemble weight optimization via OOF",
            "hypothesis": "OOF-optimized weights beat hand-tuned",
            "status": "pending",
            "overrides": {},
            "custom_fn": "ablation_ml_weight_optimization",
        },
        "A33": {
            "tier": 4,
            "layer": "J",
            "description": "Two-level stacking — blend then meta-learn",
            "hypothesis": "Two levels may capture more signal",
            "status": "pending",
            "overrides": {},
            "custom_fn": "ablation_two_level_stacking",
        },

        # ═══ TIER 5: Speed/Memory Compression ══════════════════════════════
        "A37": {
            "tier": 5,
            "layer": "K",
            "description": "ML-only pipeline speed benchmark (P_TIME candidate)",
            "hypothesis": "ML-only in <10 min with Brier ≤ 0.1750",
            "status": "pending",
            "overrides": {
                "prometheus_weights": {"ml_weight": 1.0, "nn_weight": 0.0, "gnn_weight": 0.0, "aco_weight": 0.0},
            },
            "disable_pipelines": ["nn", "gnn", "aco"],
        },

        # ═══ TIER 6: Robustness & Stress Tests ═════════════════════════════
        "A40": {
            "tier": 6,
            "layer": "L",
            "description": "Multi-seed stability test (seeds: 42, 123, 456, 789, 1337)",
            "hypothesis": "Brier std across seeds < 0.002",
            "status": "pending",
            "variants": {
                "A40a": {"seed": 42},
                "A40b": {"seed": 123},
                "A40c": {"seed": 456},
                "A40d": {"seed": 789},
                "A40e": {"seed": 1337},
            },
        },
        "A41": {
            "tier": 6,
            "layer": "L",
            "description": "Temporal era analysis — pre-2015 vs post-2015",
            "hypothesis": "Identify systematic temporal bias in predictions",
            "status": "pending",
            "overrides": {},
            "custom_fn": "ablation_era_analysis",
        },
        "A42": {
            "tier": 6,
            "layer": "L",
            "description": "Upset cohort analysis — stratify by seed differential",
            "hypothesis": "Model struggles most on major upsets (seed diff ≥ 9)",
            "status": "pending",
            "overrides": {},
            "custom_fn": "ablation_upset_cohort",
        },
        "A44": {
            "tier": 6,
            "layer": "B",
            "description": "Train on recent data only (2015+)",
            "hypothesis": "Older data has different patterns; recent-only may help",
            "status": "pending",
            "overrides": {"validation": {"val_seasons": [2019, 2021, 2022, 2023, 2024, 2025]}},
            "custom_fn": "ablation_recent_only",
        },

        # ═══════════════════════════════════════════════════════════════════
        # B-SERIES: ML-Only Focused Improvements (born from A03 > A02)
        # ═══════════════════════════════════════════════════════════════════
        # All B-series experiments disable NN/GNN/ACO and set ml_weight=1.0.
        # Goal: make the ML-only path even cleaner and stronger.

        "B01": {
            "tier": 1,
            "layer": "E",
            "description": "ML-only + drop CatBoost from both genders",
            "hypothesis": "CatBoost adds noise on small NCAA data; 4-model men / 5-model women may be leaner",
            "status": "pending",
            "overrides": {
                "prometheus_weights": {"ml_weight": 1.0, "nn_weight": 0.0, "gnn_weight": 0.0, "aco_weight": 0.0},
                "gender_ensemble": {
                    "men_models": ["random_forest", "extratrees", "xgb", "seed_baseline"],
                    "men_weights": [0.35, 0.30, 0.20, 0.15],
                    "women_models": ["random_forest", "elasticnet", "extratrees", "seed_baseline", "bayesian_ridge"],
                    "women_weights": [0.28, 0.22, 0.22, 0.16, 0.12],
                },
            },
            "disable_pipelines": ["nn", "gnn", "aco"],
            "kill_threshold": 0.170,
        },
        "B02": {
            "tier": 1,
            "layer": "I",
            "description": "ML-only + no calibration (raw weighted ensemble)",
            "hypothesis": "Post-hoc calibration overfits on ~800 OOF samples; raw probs may generalize better",
            "status": "pending",
            "overrides": {
                "prometheus_weights": {"ml_weight": 1.0, "nn_weight": 0.0, "gnn_weight": 0.0, "aco_weight": 0.0},
                "gender_ensemble": {
                    "men_calibration": "none",
                    "women_calibration": "none",
                },
            },
            "disable_pipelines": ["nn", "gnn", "aco"],
            "kill_threshold": 0.170,
        },
        "B03": {
            "tier": 1,
            "layer": "I",
            "description": "ML-only + swap calibration (Men=Beta, Women=Temperature)",
            "hypothesis": "Current Men=Temp/Women=Beta assignment may be suboptimal; swap to test",
            "status": "pending",
            "overrides": {
                "prometheus_weights": {"ml_weight": 1.0, "nn_weight": 0.0, "gnn_weight": 0.0, "aco_weight": 0.0},
                "gender_ensemble": {
                    "men_calibration": "beta",
                    "women_calibration": "temperature",
                },
            },
            "disable_pipelines": ["nn", "gnn", "aco"],
            "kill_threshold": 0.170,
        },
        "B04": {
            "tier": 1,
            "layer": "H",
            "description": "ML-only + clip bounds sweep",
            "hypothesis": "Under ML-only, optimal clip range may differ from full pipeline",
            "status": "pending",
            "overrides": {
                "prometheus_weights": {"ml_weight": 1.0, "nn_weight": 0.0, "gnn_weight": 0.0, "aco_weight": 0.0},
            },
            "disable_pipelines": ["nn", "gnn", "aco"],
            "variants": {
                "B04a": {
                    "prometheus_weights": {"ml_weight": 1.0, "nn_weight": 0.0, "gnn_weight": 0.0, "aco_weight": 0.0},
                    "clip": {"clip_low": 0.02, "clip_high": 0.98},
                },
                "B04b": {
                    "prometheus_weights": {"ml_weight": 1.0, "nn_weight": 0.0, "gnn_weight": 0.0, "aco_weight": 0.0},
                    "clip": {"clip_low": 0.03, "clip_high": 0.97},
                },
                "B04c": {
                    "prometheus_weights": {"ml_weight": 1.0, "nn_weight": 0.0, "gnn_weight": 0.0, "aco_weight": 0.0},
                    "clip": {"clip_low": 0.05, "clip_high": 0.95},
                },
                "B04d": {
                    "prometheus_weights": {"ml_weight": 1.0, "nn_weight": 0.0, "gnn_weight": 0.0, "aco_weight": 0.0},
                    "clip": {"clip_low": 0.01, "clip_high": 0.99},
                },
            },
        },
        "B05": {
            "tier": 1,
            "layer": "E",
            "description": "ML-only lean ensemble (tree-only: XGB+LGBM+RF+ET+Seed, no linear models)",
            "hypothesis": "Linear models (ElasticNet, BayesianRidge, LogReg) may add correlated noise",
            "status": "pending",
            "overrides": {
                "prometheus_weights": {"ml_weight": 1.0, "nn_weight": 0.0, "gnn_weight": 0.0, "aco_weight": 0.0},
                "gender_ensemble": {
                    "men_models": ["random_forest", "extratrees", "xgb", "seed_baseline"],
                    "men_weights": [0.35, 0.30, 0.20, 0.15],
                    "women_models": ["random_forest", "extratrees", "xgb", "seed_baseline"],
                    "women_weights": [0.35, 0.30, 0.20, 0.15],
                },
            },
            "disable_pipelines": ["nn", "gnn", "aco"],
            "kill_threshold": 0.170,
        },
        "B06": {
            "tier": 1,
            "layer": "E",
            "description": "ML-only + drop CatBoost + no calibration (cleanest possible)",
            "hypothesis": "Combining the two simplifications may compound improvement",
            "status": "pending",
            "overrides": {
                "prometheus_weights": {"ml_weight": 1.0, "nn_weight": 0.0, "gnn_weight": 0.0, "aco_weight": 0.0},
                "gender_ensemble": {
                    "men_models": ["random_forest", "extratrees", "xgb", "seed_baseline"],
                    "men_weights": [0.35, 0.30, 0.20, 0.15],
                    "men_calibration": "none",
                    "women_models": ["random_forest", "elasticnet", "extratrees", "seed_baseline", "bayesian_ridge"],
                    "women_weights": [0.28, 0.22, 0.22, 0.16, 0.12],
                    "women_calibration": "none",
                },
            },
            "disable_pipelines": ["nn", "gnn", "aco"],
            "kill_threshold": 0.170,
        },
        "B07": {
            "tier": 2,
            "layer": "I",
            "description": "ML-only + Temperature scaling both genders",
            "hypothesis": "Uniform calibration method may reduce variance vs mixed Temp/Beta",
            "status": "pending",
            "overrides": {
                "prometheus_weights": {"ml_weight": 1.0, "nn_weight": 0.0, "gnn_weight": 0.0, "aco_weight": 0.0},
                "gender_ensemble": {
                    "men_calibration": "temperature",
                    "women_calibration": "temperature",
                },
            },
            "disable_pipelines": ["nn", "gnn", "aco"],
        },
        "B08": {
            "tier": 2,
            "layer": "I",
            "description": "ML-only + Beta calibration both genders",
            "hypothesis": "Beta calibration handles asymmetric distributions better than temperature",
            "status": "pending",
            "overrides": {
                "prometheus_weights": {"ml_weight": 1.0, "nn_weight": 0.0, "gnn_weight": 0.0, "aco_weight": 0.0},
                "gender_ensemble": {
                    "men_calibration": "beta",
                    "women_calibration": "beta",
                },
            },
            "disable_pipelines": ["nn", "gnn", "aco"],
        },
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Config Override Engine
# ═══════════════════════════════════════════════════════════════════════════════

def apply_config_overrides(pipeline_cfg: PipelineConfig, overrides: Dict[str, Any]) -> PipelineConfig:
    """Apply ablation overrides to a PipelineConfig instance.

    Supports nested overrides like:
        {"xgb": {"learning_rate": 0.03}, "nn": {"dropout": 0.20}}

    Maps override keys to config dataclass attributes on PipelineConfig.
    """
    cfg = pipeline_cfg  # modify in place since it's already a deep copy

    # ── Map override keys to config objects ──
    # Attribute names match PipelineConfig field names exactly
    config_map = {
        "xgb":              cfg.xgb,
        "lgbm":             cfg.lgbm,
        "catboost":         cfg.catboost,
        "logreg":           cfg.logreg,
        "elasticnet":       cfg.elasticnet,
        "random_forest":    cfg.random_forest,
        "extratrees":       cfg.extratrees,
        "bayesian_ridge":   cfg.bayesian_ridge,
        "ensemble":         cfg.ensemble,
        "gender_ensemble":  cfg.gender_ensemble,
        "nn":               cfg.nn,
        "gnn":              cfg.gnn,
        "agent":            cfg.agent,
        "prometheus_weights": cfg.prometheus,
        "feature":          cfg.feature,
        "validation":       cfg.validation,
    }

    for key, value in overrides.items():
        if key == "seed":
            cfg.random_seed = value
            # Propagate seed to all sub-configs
            for attr_name in dir(cfg):
                attr = getattr(cfg, attr_name)
                if hasattr(attr, 'seed'):
                    attr.seed = value
                if hasattr(attr, 'random_seed'):
                    attr.random_seed = value
                if hasattr(attr, 'random_state'):
                    attr.random_state = value
        elif key == "clip":
            if isinstance(value, dict):
                if "clip_low" in value:
                    cfg.ensemble.clip_low = value["clip_low"]
                if "clip_high" in value:
                    cfg.ensemble.clip_high = value["clip_high"]
        elif key in config_map:
            target = config_map[key]
            if isinstance(value, dict):
                for param, val in value.items():
                    if hasattr(target, param):
                        old_val = getattr(target, param)
                        setattr(target, param, val)
                        logger.info("  Override: %s.%s = %s → %s", key, param, old_val, val)
                    else:
                        logger.warning("  Unknown param: %s.%s (skipped)", key, param)
            else:
                logger.warning("  Override for '%s' must be a dict, got %s", key, type(value).__name__)
        else:
            logger.warning("  Unknown config key: '%s' (skipped)", key)

    return cfg


def build_pipeline_config(overrides: Dict[str, Any], seed: Optional[int] = None) -> PipelineConfig:
    """Create a PipelineConfig with ablation overrides applied."""
    cfg = PipelineConfig()  # Fresh default config

    if seed is not None:
        overrides = {**overrides, "seed": seed}

    if overrides:
        apply_config_overrides(cfg, overrides)

    return cfg


# ═══════════════════════════════════════════════════════════════════════════════
# Ablation Execution
# ═══════════════════════════════════════════════════════════════════════════════

def run_ablation(
    ablation_id: str,
    overrides: Dict[str, Any],
    disable_pipelines: Optional[List[str]] = None,
    seed: Optional[int] = None,
    prometheus_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute a single ablation experiment and return structured results.

    Returns
    -------
    dict with keys:
        ablation_id, seed, overrides, pipeline_config_snapshot,
        per_fold_results (list of dicts), aggregate_metrics (dict),
        meta_learner_coefficients (dict), runtime_seconds, timestamp
    """
    from prometheus_orchestrator import PrometheusOrchestrator, PrometheusConfig
    from gnn_model import GINEConfig
    from agent_observer import ACOConfig

    t0 = time.time()

    # ── Build config with overrides ──
    pipeline_cfg = build_pipeline_config(overrides, seed=seed)

    # ── Build PrometheusConfig with pipeline weight overrides ──
    prom_kwargs = {}
    if prometheus_overrides:
        prom_kwargs.update(prometheus_overrides)
    elif "prometheus_weights" in overrides:
        pw = overrides["prometheus_weights"]
        prom_kwargs.update({
            "ml_weight": pw.get("ml_weight", 0.45),
            "nn_weight": pw.get("nn_weight", 0.10),
            "gnn_weight": pw.get("gnn_weight", 0.20),
            "aco_weight": pw.get("aco_weight", 0.25),
        })

    if "clip" in overrides:
        prom_kwargs["clip_low"] = overrides["clip"].get("clip_low", 0.025)
        prom_kwargs["clip_high"] = overrides["clip"].get("clip_high", 0.975)

    prometheus_cfg = PrometheusConfig(**prom_kwargs)

    # ── Bridge GNN/ACO overrides to module-level config objects ──
    # The orchestrator uses GINEConfig() and ACOConfig() from their respective
    # modules, not from PipelineConfig. We must pass overrides explicitly.
    gine_cfg = None
    if "gnn" in overrides and isinstance(overrides["gnn"], dict):
        gine_cfg = GINEConfig(**overrides["gnn"])

    aco_cfg = None
    if "agent" in overrides and isinstance(overrides["agent"], dict):
        aco_cfg = ACOConfig()
        for k, v in overrides["agent"].items():
            if hasattr(aco_cfg, k):
                setattr(aco_cfg, k, v)

    # ── Create orchestrator ──
    orchestrator = PrometheusOrchestrator(
        pipeline_cfg=pipeline_cfg,
        prometheus_cfg=prometheus_cfg,
        gine_cfg=gine_cfg,
        aco_cfg=aco_cfg,
    )

    # ── Run pipeline steps ──
    logger.info("Loading data...")
    orchestrator.step_load_data()

    logger.info("Building features...")
    orchestrator.step_build_features()

    disable = set(disable_pipelines or [])

    logger.info("Training ML ensemble...")
    orchestrator.step_train_ml()

    if "nn" not in disable:
        logger.info("Training NN (TAN)...")
        orchestrator.step_train_nn()
    else:
        logger.info("NN pipeline DISABLED for this ablation")

    if "gnn" not in disable:
        logger.info("Training GNN (GINE)...")
        orchestrator.step_train_gnn()
    else:
        logger.info("GNN pipeline DISABLED for this ablation")

    if "aco" not in disable:
        logger.info("Setting up ACO...")
        orchestrator.step_setup_agent()
    else:
        logger.info("ACO pipeline DISABLED for this ablation")

    logger.info("Running temporal CV validation...")
    cv_results = orchestrator.step_validate()

    runtime = time.time() - t0

    # ── Collect results ──
    results = {
        "ablation_id": ablation_id,
        "seed": seed or RANDOM_SEED,
        "overrides": overrides,
        "disabled_pipelines": list(disable),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runtime_seconds": round(runtime, 1),
    }

    # Per-fold results
    if cv_results and cv_results.get("seasons"):
        n_folds = len(cv_results["seasons"])
        results["per_fold"] = []
        for i in range(n_folds):
            results["per_fold"].append({
                "fold": cv_results["seasons"][i],
                "ml_brier": round(cv_results["ml_brier"][i], 6),
                "nn_brier": round(cv_results["nn_brier"][i], 6),
                "gnn_brier": round(cv_results["gnn_brier"][i], 6),
                "prometheus_brier": round(cv_results["prometheus_brier"][i], 6),
                "n_samples": cv_results["n_samples"][i],
            })

    # Aggregate metrics
    if cv_results and cv_results.get("prometheus_brier"):
        ml_briers = cv_results["ml_brier"]
        nn_briers = cv_results["nn_brier"]
        gnn_briers = cv_results["gnn_brier"]
        prom_briers = cv_results["prometheus_brier"]

        # Split by gender
        m_folds = [i for i, s in enumerate(cv_results["seasons"]) if s.startswith("M_")]
        w_folds = [i for i, s in enumerate(cv_results["seasons"]) if s.startswith("W_")]

        # Stage 1 folds (2022-2025 only)
        s1_folds = [i for i, s in enumerate(cv_results["seasons"])
                     if any(str(y) in s for y in [2022, 2023, 2024, 2025])]

        results["aggregate"] = {
            "meta_brier_12fold": round(float(np.mean(prom_briers)), 6),
            "meta_brier_12fold_std": round(float(np.std(prom_briers)), 6),
            "ml_brier_12fold": round(float(np.mean(ml_briers)), 6),
            "nn_brier_12fold": round(float(np.mean(nn_briers)), 6),
            "gnn_brier_12fold": round(float(np.mean(gnn_briers)), 6),
            "prometheus_brier_12fold": round(float(np.mean(prom_briers)), 6),
            "men_brier": round(float(np.mean([prom_briers[i] for i in m_folds])), 6) if m_folds else None,
            "women_brier": round(float(np.mean([prom_briers[i] for i in w_folds])), 6) if w_folds else None,
            "stage1_mean_brier": round(float(np.mean([prom_briers[i] for i in s1_folds])), 6) if s1_folds else None,
        }

    # Meta-learner coefficients
    if hasattr(orchestrator, 'meta_learner') and orchestrator.meta_learner is not None:
        meta = orchestrator.meta_learner
        if hasattr(meta, 'model') and meta.model is not None:
            try:
                coefs = meta.model.coef_[0].tolist()
                intercept = float(meta.model.intercept_[0])
                feature_names = ["logit_ml", "logit_nn", "logit_gnn", "logit_aco",
                                 "disagree_ml_nn", "disagree_ml_gnn", "disagree_nn_gnn",
                                 "entropy"]
                results["meta_coefficients"] = {
                    name: round(coef, 4) for name, coef in zip(feature_names, coefs)
                }
                results["meta_coefficients"]["intercept"] = round(intercept, 4)
            except Exception:
                pass

    return results


def save_results(results: Dict[str, Any], ablation_id: str, variant: str = ""):
    """Save ablation results to JSON file."""
    suffix = f"_{variant}" if variant else ""
    out_path = ABLATION_DIR / f"{ablation_id}{suffix}_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Results saved → %s", out_path)
    return out_path


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="PROMETHEUS Ablation Runner — Systematic Experiment Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_ablation.py --list                     # List all ablations
  python run_ablation.py --ablation A02             # Run baseline reproducibility
  python run_ablation.py --ablation A08             # Drop NN from pipeline
  python run_ablation.py --ablation A28 --variant A28c  # Specific clip variant
  python run_ablation.py --ablation A40 --variant A40b  # Seed 123 stability
  python run_ablation.py --ablation A15 --all-variants  # Run all GINE layer sweeps
  python run_ablation.py --dry-run --ablation A11   # Print config diff only
        """
    )
    parser.add_argument("--ablation", "-a", type=str, help="Ablation ID (e.g., A08)")
    parser.add_argument("--variant", "-v", type=str, help="Specific variant (e.g., A22a)")
    parser.add_argument("--all-variants", action="store_true", help="Run all variants of the ablation")
    parser.add_argument("--overrides", type=str, help="JSON string of config overrides")
    parser.add_argument("--list", "-l", action="store_true", help="List all ablations and exit")
    parser.add_argument("--list-pending", action="store_true", help="List only pending ablations")
    parser.add_argument("--dry-run", action="store_true", help="Print config diff without executing")
    parser.add_argument("--seed", type=int, help="Override random seed")
    parser.add_argument("--tier", type=int, help="Run all pending ablations in a tier")

    args = parser.parse_args()

    # ── Setup logging ──
    logging.basicConfig(level=logging.INFO, format=LOG_FMT, datefmt=LOG_DATE)
    log_file = ABLATION_DIR / "ablation_runner.log"
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(LOG_FMT, datefmt=LOG_DATE))
    logging.getLogger().addHandler(fh)

    registry = get_experiment_registry()

    # ── List mode ──
    if args.list or args.list_pending:
        print("\n╔══════════════════════════════════════════════════════════════════════╗")
        print("║               PROMETHEUS Ablation Experiment Registry              ║")
        print("╠══════════════════════════════════════════════════════════════════════╣")
        print(f"║  {'ID':<6} {'Tier':<5} {'Layer':<6} {'Status':<8} {'Description':<43} ║")
        print("╠══════════════════════════════════════════════════════════════════════╣")

        for aid, exp in sorted(registry.items()):
            if args.list_pending and exp["status"] != "pending":
                continue
            status_icon = {"done": "✓", "pending": "○", "blocked": "✗"}.get(exp["status"], "?")
            desc = exp["description"][:43]
            print(f"║  {aid:<6} T{exp['tier']:<4} {exp['layer']:<6} {status_icon} {exp['status']:<6} {desc:<43} ║")

        print("╚══════════════════════════════════════════════════════════════════════╝")

        # Summary counts
        done = sum(1 for e in registry.values() if e["status"] == "done")
        pending = sum(1 for e in registry.values() if e["status"] == "pending")
        print(f"\n  Done: {done}  |  Pending: {pending}  |  Total: {len(registry)}")
        return

    # ── Validate ablation ID ──
    if not args.ablation:
        parser.error("--ablation is required (or use --list)")

    ablation_id = args.ablation.upper()
    if ablation_id not in registry:
        print(f"ERROR: Unknown ablation '{ablation_id}'")
        print(f"Available: {', '.join(sorted(registry.keys()))}")
        sys.exit(1)

    experiment = registry[ablation_id]

    # ── Check if already done ──
    if experiment["status"] == "done":
        print(f"\n⚠ Ablation {ablation_id} already implemented in {experiment.get('done_version', '?')}")
        print(f"  Notes: {experiment.get('done_notes', 'N/A')}")
        if not args.dry_run:
            response = input("  Run anyway for verification? [y/N]: ").strip().lower()
            if response != "y":
                return

    # ── Resolve overrides ──
    if args.overrides:
        overrides = json.loads(args.overrides)
    elif args.variant and "variants" in experiment:
        if args.variant not in experiment["variants"]:
            print(f"ERROR: Unknown variant '{args.variant}'")
            print(f"Available: {', '.join(experiment['variants'].keys())}")
            sys.exit(1)
        overrides = experiment["variants"][args.variant]
    else:
        overrides = experiment.get("overrides", {})

    disable = experiment.get("disable_pipelines", [])

    # ── Dry-run mode ──
    if args.dry_run:
        print(f"\n╔═══ DRY RUN: {ablation_id} ═══╗")
        print(f"  Description: {experiment['description']}")
        print(f"  Hypothesis:  {experiment['hypothesis']}")
        print(f"  Tier: {experiment['tier']}  |  Layer: {experiment['layer']}")
        print(f"  Status: {experiment['status']}")
        print(f"  Overrides: {json.dumps(overrides, indent=4)}")
        print(f"  Disabled:  {disable}")
        if "variants" in experiment:
            print(f"  Variants:  {', '.join(experiment['variants'].keys())}")
        if "kill_threshold" in experiment:
            print(f"  Kill threshold: Brier > {experiment.get('kill_threshold')}")
        print("╚" + "═" * 30 + "╝")
        return

    # ── Run experiments ──
    if args.all_variants and "variants" in experiment:
        # Run all variants sequentially
        for var_id, var_overrides in experiment["variants"].items():
            logger.info("=" * 60)
            logger.info("  ABLATION %s — Variant %s", ablation_id, var_id)
            logger.info("  Overrides: %s", var_overrides)
            logger.info("=" * 60)
            results = run_ablation(
                ablation_id=f"{ablation_id}:{var_id}",
                overrides=var_overrides,
                disable_pipelines=disable,
                seed=args.seed,
            )
            save_results(results, ablation_id, variant=var_id)
            # Print key metric
            agg = results.get("aggregate", {})
            print(f"\n  {var_id}: Meta Brier = {agg.get('meta_brier_12fold', 'N/A')}")
    else:
        logger.info("=" * 60)
        logger.info("  ABLATION %s%s", ablation_id,
                     f" (variant: {args.variant})" if args.variant else "")
        logger.info("  %s", experiment["description"])
        logger.info("  Overrides: %s", overrides)
        logger.info("=" * 60)

        results = run_ablation(
            ablation_id=ablation_id,
            overrides=overrides,
            disable_pipelines=disable,
            seed=args.seed,
        )
        variant = args.variant or ""
        out_path = save_results(results, ablation_id, variant=variant)

        # Print summary
        agg = results.get("aggregate", {})
        print("\n╔═══ RESULTS ═══════════════════════════════════════════════╗")
        print(f"  Ablation: {ablation_id}")
        print(f"  Runtime:  {results.get('runtime_seconds', '?')}s")
        print(f"  Meta-Learner Brier (12-fold): {agg.get('meta_brier_12fold', 'N/A')}")
        print(f"  ML Ensemble Brier:            {agg.get('ml_brier_12fold', 'N/A')}")
        print(f"  NN Brier:                     {agg.get('nn_brier_12fold', 'N/A')}")
        print(f"  GNN Brier:                    {agg.get('gnn_brier_12fold', 'N/A')}")
        print(f"  Men Brier:                    {agg.get('men_brier', 'N/A')}")
        print(f"  Women Brier:                  {agg.get('women_brier', 'N/A')}")
        print(f"  Stage 1 Brier:                {agg.get('stage1_mean_brier', 'N/A')}")
        if "meta_coefficients" in results:
            print(f"  Meta coefficients: {results['meta_coefficients']}")
        print(f"\n  Saved → {out_path}")
        print("╚═══════════════════════════════════════════════════════════╝")


if __name__ == "__main__":
    main()
