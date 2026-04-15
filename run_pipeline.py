#!/usr/bin/env python3
"""
March Machine Learning Mania 2026 — Main Pipeline Orchestrator
================================================================
End-to-end workflow: data → features → models → validation → submission.

Usage
-----
    python run_pipeline.py              # full pipeline (train + validate + submit)
    python run_pipeline.py --mode train          # train models only
    python run_pipeline.py --mode validate       # temporal cross-validation
    python run_pipeline.py --mode predict        # generate submission from saved models
    python run_pipeline.py --mode download       # download competition data only

Author  : Taiwo Feyijimi
Date    : March 2026
License : MIT
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ── Pipeline modules ─────────────────────────────────────────────────────────
from config import (
    PipelineConfig, DATA_DIR, OUTPUT_DIR, MODELS_DIR, SUBMISSIONS_DIR,
    CURRENT_SEASON, MEN_ID_MIN, MEN_ID_MAX, WOMEN_ID_MIN, WOMEN_ID_MAX,
)
from data_loader import load_all_data, validate_data_directory, DataStore
from feature_engine import (
    build_team_features, create_training_data, create_prediction_pairs,
)
from model_engine import MarchMadnessEnsemble
from evaluator import (
    temporal_cross_validation, generate_validation_report,
    compute_brier_score, calibration_table,
)
from submission import generate_submission, submission_summary


# ═══════════════════════════════════════════════════════════════════════════════
# Logging Setup
# ═══════════════════════════════════════════════════════════════════════════════
LOG_FMT = "%(asctime)s │ %(levelname)-8s │ %(name)-20s │ %(message)s"
LOG_DATE = "%Y-%m-%d %H:%M:%S"


def setup_logging(verbose: bool = False):
    """Configure root logger for console + file output."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format=LOG_FMT, datefmt=LOG_DATE)

    # Also log to file
    log_file = OUTPUT_DIR / "pipeline.log"
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(LOG_FMT, datefmt=LOG_DATE))
    logging.getLogger().addHandler(fh)


logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Data Download
# ═══════════════════════════════════════════════════════════════════════════════

def download_data():
    """Download competition data using kagglehub or kaggle CLI."""
    logger.info("=" * 60)
    logger.info("  STEP 0 — Download Competition Data")
    logger.info("=" * 60)

    try:
        import kagglehub
        path = kagglehub.competition_download("march-machine-learning-mania-2026")
        logger.info("Data downloaded to: %s", path)
        # Copy files to DATA_DIR if not already there
        src = Path(path)
        if src != DATA_DIR:
            import shutil
            for f in src.glob("*.csv"):
                dest = DATA_DIR / f.name
                if not dest.exists():
                    shutil.copy2(f, dest)
                    logger.info("  Copied: %s", f.name)
        return True
    except ImportError:
        logger.warning("kagglehub not installed. Attempting kaggle CLI...")

    try:
        import subprocess
        result = subprocess.run(
            ["kaggle", "competitions", "download",
             "-c", "march-machine-learning-mania-2026",
             "-p", str(DATA_DIR)],
            capture_output=True, text=True, timeout=300,
        )
        if result.returncode == 0:
            # Unzip if needed
            for zf in DATA_DIR.glob("*.zip"):
                import zipfile
                with zipfile.ZipFile(zf, "r") as z:
                    z.extractall(DATA_DIR)
                zf.unlink()
                logger.info("Extracted: %s", zf.name)
            return True
        else:
            logger.error("kaggle CLI error: %s", result.stderr)
            return False
    except FileNotFoundError:
        logger.error(
            "Neither kagglehub nor kaggle CLI available.\n"
            "Install with: pip install kagglehub\n"
            "Or download manually from:\n"
            "  https://www.kaggle.com/competitions/march-machine-learning-mania-2026/data\n"
            "Place CSV files in: %s", DATA_DIR
        )
        return False


# ═══════════════════════════════════════════════════════════════════════════════
# Pipeline Steps
# ═══════════════════════════════════════════════════════════════════════════════

def step_load_data(cfg: PipelineConfig) -> DataStore:
    """Step 1: Load all competition data."""
    logger.info("=" * 60)
    logger.info("  STEP 1 — Load Competition Data")
    logger.info("=" * 60)

    if not validate_data_directory():
        logger.error(
            "Data directory validation failed. "
            "Run with --mode download first, or place CSVs in %s", DATA_DIR
        )
        sys.exit(1)

    ds = load_all_data()
    logger.info("Data loading complete.")
    return ds


def step_build_features(
    ds: DataStore,
    cfg: PipelineConfig,
) -> dict:
    """Step 2: Engineer features for men's and women's brackets.

    Returns
    -------
    dict with keys 'M' and/or 'W', each containing a team_features DataFrame.
    """
    logger.info("=" * 60)
    logger.info("  STEP 2 — Feature Engineering")
    logger.info("=" * 60)

    features = {}

    # ── Men's features ───────────────────────────────────────────────────────
    logger.info("Building Men's team features...")
    men_features = build_team_features(ds, gender="M", cfg=cfg.feature)
    if men_features is not None and not men_features.empty:
        features["M"] = men_features
        logger.info("  Men's features: %d team-season rows × %d columns",
                     len(men_features), men_features.shape[1])
    else:
        logger.warning("  No Men's features built!")

    # ── Women's features ─────────────────────────────────────────────────────
    logger.info("Building Women's team features...")
    women_features = build_team_features(ds, gender="W", cfg=cfg.feature)
    if women_features is not None and not women_features.empty:
        features["W"] = women_features
        logger.info("  Women's features: %d team-season rows × %d columns",
                     len(women_features), women_features.shape[1])
    else:
        logger.warning("  No Women's features built!")

    return features


def step_train_models(
    ds: DataStore,
    features: dict,
    cfg: PipelineConfig,
) -> dict:
    """Step 3: Train ensemble models for each gender.

    Returns
    -------
    dict with keys 'M' and/or 'W', each containing a trained MarchMadnessEnsemble.
    """
    logger.info("=" * 60)
    logger.info("  STEP 3 — Model Training")
    logger.info("=" * 60)

    models = {}

    for gender in ["M", "W"]:
        if gender not in features:
            logger.warning("Skipping %s model: no features available.",
                           "Men's" if gender == "M" else "Women's")
            continue

        label = "Men's" if gender == "M" else "Women's"
        logger.info("Training %s ensemble...", label)

        team_feats = features[gender]

        # Create training data from historical tournament games
        X_train, y_train, _, _mids = create_training_data(
            ds, team_feats, gender=gender,
            seasons=list(range(2003 if gender == "M" else 2010, CURRENT_SEASON)),
        )

        if X_train.empty:
            logger.warning("No training data for %s. Skipping.", label)
            continue

        logger.info("  Training data: %d samples × %d features",
                     len(X_train), X_train.shape[1])

        # Train the ensemble
        ensemble = MarchMadnessEnsemble(cfg)
        ensemble.train(X_train, y_train)

        # Save model
        model_path = MODELS_DIR / f"ensemble_{gender}.pkl"
        ensemble.save(model_path)
        logger.info("  Saved model to: %s", model_path)

        # Feature importance (top 20)
        importance = ensemble.get_feature_importance()
        if importance is not None and not importance.empty:
            top20 = importance.head(20)
            logger.info("  Top 20 features for %s:", label)
            for feat_name, row in top20.iterrows():
                logger.info("    %-35s  %.4f", feat_name, row["mean_importance"])

            # Save full importance to CSV
            importance.to_csv(OUTPUT_DIR / f"feature_importance_{gender}.csv")

        models[gender] = ensemble

    return models


def step_validate(
    ds: DataStore,
    features: dict,
    cfg: PipelineConfig,
) -> dict:
    """Step 4: Temporal cross-validation for each gender.

    Returns
    -------
    dict with validation results per gender.
    """
    logger.info("=" * 60)
    logger.info("  STEP 4 — Temporal Cross-Validation")
    logger.info("=" * 60)

    results = {}

    for gender in ["M", "W"]:
        if gender not in features:
            continue

        label = "Men's" if gender == "M" else "Women's"
        logger.info("Validating %s model...", label)

        team_feats = features[gender]
        X, y, seasons_series, _mids = create_training_data(
            ds, team_feats, gender=gender,
            seasons=list(range(2003 if gender == "M" else 2010, CURRENT_SEASON)),
        )

        if X.empty:
            logger.warning("No data for %s validation.", label)
            continue

        def train_fn(X_tr, y_tr, c):
            ens = MarchMadnessEnsemble(c)
            ens.train(X_tr, y_tr)
            return ens

        def predict_fn(model, X_val):
            return model.predict(X_val)

        cv_results = temporal_cross_validation(
            X, y, seasons_series,
            train_fn, predict_fn,
            cfg.validation, cfg,
        )

        results[gender] = cv_results

        # Generate and save report
        report = generate_validation_report(cv_results, gender=gender)
        logger.info("\n%s", report)

        report_path = OUTPUT_DIR / f"validation_report_{gender}.txt"
        report_path.write_text(report, encoding="utf-8")
        logger.info("  Saved validation report: %s", report_path)

        # Calibration table
        if len(cv_results["all_preds"]) > 0:
            cal_table = calibration_table(
                cv_results["all_trues"], cv_results["all_preds"]
            )
            cal_path = OUTPUT_DIR / f"calibration_{gender}.csv"
            cal_table.to_csv(cal_path, index=False)
            logger.info("  Saved calibration table: %s", cal_path)

    return results


def step_generate_submission(
    ds: DataStore,
    features: dict,
    models: dict,
    cfg: PipelineConfig,
) -> Path:
    """Step 5: Generate Kaggle submission file.

    Returns
    -------
    Path to the generated submission CSV.
    """
    logger.info("=" * 60)
    logger.info("  STEP 5 — Generate Submission")
    logger.info("=" * 60)

    # Load sample submission (Stage 1 or Stage 2)
    sample_sub = None
    for fname in ["SampleSubmissionStage2.csv", "SampleSubmissionStage1.csv"]:
        fpath = DATA_DIR / fname
        if fpath.exists():
            sample_sub = pd.read_csv(fpath)
            logger.info("Using sample submission: %s (%d rows)", fname, len(sample_sub))
            break

    if sample_sub is None:
        logger.error("No sample submission file found in %s", DATA_DIR)
        return Path()

    men_preds = None
    women_preds = None

    for gender in ["M", "W"]:
        if gender not in features or gender not in models:
            continue

        label = "Men's" if gender == "M" else "Women's"
        logger.info("Generating %s predictions...", label)

        team_feats = features[gender]
        ensemble = models[gender]

        # Filter sample submission to this gender
        parts = sample_sub["ID"].str.split("_", expand=True)
        team_a_ids = parts[1].astype(int)

        if gender == "M":
            gender_mask = team_a_ids.between(MEN_ID_MIN, MEN_ID_MAX)
        else:
            gender_mask = team_a_ids.between(WOMEN_ID_MIN, WOMEN_ID_MAX)

        gender_sub = sample_sub[gender_mask].copy()

        if gender_sub.empty:
            logger.warning("No %s matchups in sample submission.", label)
            continue

        # Create prediction features
        X_pred, template = create_prediction_pairs(
            team_feats, gender_sub, season=CURRENT_SEASON,
        )

        if X_pred.empty:
            logger.warning("No prediction features for %s. Using 0.5.", label)
            template["Pred"] = 0.5
        else:
            # Align feature columns with training
            train_cols = ensemble.feature_names_
            if train_cols is not None:
                # Add missing columns with 0
                for col in train_cols:
                    if col not in X_pred.columns:
                        X_pred[col] = 0.0
                # Reorder and select only training columns
                X_pred = X_pred[train_cols]

            template["Pred"] = ensemble.predict(X_pred)

        logger.info("  %s predictions: %d matchups, mean=%.4f, std=%.4f",
                     label, len(template), template["Pred"].mean(),
                     template["Pred"].std())

        if gender == "M":
            men_preds = template
        else:
            women_preds = template

    # Generate combined submission
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_name = f"submission_{timestamp}.csv"

    sub_path = generate_submission(
        men_preds, women_preds, sample_sub, cfg,
        output_name=output_name,
    )

    if sub_path.exists():
        summary = submission_summary(sub_path)
        logger.info("\n%s", summary)

        # Also save a copy as "latest"
        latest_path = SUBMISSIONS_DIR / "submission_latest.csv"
        import shutil
        shutil.copy2(sub_path, latest_path)
        logger.info("Latest submission: %s", latest_path)

    return sub_path


# ═══════════════════════════════════════════════════════════════════════════════
# Main Orchestrator
# ═══════════════════════════════════════════════════════════════════════════════

def run_pipeline(mode: str = "full", verbose: bool = False):
    """Run the complete March Madness prediction pipeline.

    Parameters
    ----------
    mode : str
        Pipeline mode:
        - 'full'     : train → validate → predict (default)
        - 'train'    : train models only
        - 'validate' : cross-validation only (requires saved models)
        - 'predict'  : generate submission from saved models
        - 'download' : download competition data
    verbose : bool
        Enable debug logging.
    """
    setup_logging(verbose)
    cfg = PipelineConfig()
    t_start = time.time()

    logger.info("╔══════════════════════════════════════════════════════════╗")
    logger.info("║  March Machine Learning Mania 2026 — Pipeline          ║")
    logger.info("║  Mode: %-49s║", mode.upper())
    logger.info("╚══════════════════════════════════════════════════════════╝")
    logger.info("")
    logger.info("Configuration:")
    logger.info("  Season:       %d", cfg.current_season)
    logger.info("  Random Seed:  %d", cfg.random_seed)
    logger.info("  Gender Models: %s", "Separate" if cfg.train_separate_gender_models else "Combined")
    logger.info("  Ensemble:     XGB(%.0f%%) + LGBM(%.0f%%) + CatBoost(%.0f%%) + LogReg(%.0f%%)",
                cfg.ensemble.model_weights[0] * 100,
                cfg.ensemble.model_weights[1] * 100,
                cfg.ensemble.model_weights[2] * 100,
                cfg.ensemble.model_weights[3] * 100)
    logger.info("  Clip Range:   [%.3f, %.3f]", cfg.ensemble.clip_low, cfg.ensemble.clip_high)
    logger.info("")

    # ── Download mode ────────────────────────────────────────────────────────
    if mode == "download":
        download_data()
        return

    # ── Load data ────────────────────────────────────────────────────────────
    ds = step_load_data(cfg)

    # ── Build features ───────────────────────────────────────────────────────
    features = step_build_features(ds, cfg)

    if not features:
        logger.error("No features built! Cannot proceed.")
        sys.exit(1)

    # ── Train ────────────────────────────────────────────────────────────────
    if mode in ("full", "train"):
        models = step_train_models(ds, features, cfg)
    elif mode in ("validate", "predict"):
        # Load saved models
        models = {}
        for gender in ["M", "W"]:
            model_path = MODELS_DIR / f"ensemble_{gender}.pkl"
            if model_path.exists():
                models[gender] = MarchMadnessEnsemble.load(model_path, cfg)
                logger.info("Loaded saved %s model from %s",
                            "Men's" if gender == "M" else "Women's", model_path)
            else:
                logger.warning("No saved model found: %s", model_path)

    # ── Validate ─────────────────────────────────────────────────────────────
    if mode in ("full", "validate"):
        step_validate(ds, features, cfg)

    # ── Predict & Submit ─────────────────────────────────────────────────────
    if mode in ("full", "predict"):
        if models:
            sub_path = step_generate_submission(ds, features, models, cfg)
        else:
            logger.error("No trained models available for prediction.")

    # ── Summary ──────────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    logger.info("")
    logger.info("╔══════════════════════════════════════════════════════════╗")
    logger.info("║  Pipeline Complete                                      ║")
    logger.info("║  Elapsed: %6.1f seconds                                ║", elapsed)
    logger.info("╚══════════════════════════════════════════════════════════╝")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI Entry Point
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="March Machine Learning Mania 2026 — NCAA Tournament Predictor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_pipeline.py                    # Full pipeline
  python run_pipeline.py --mode download    # Download data first
  python run_pipeline.py --mode train       # Train models only
  python run_pipeline.py --mode validate    # Cross-validation only
  python run_pipeline.py --mode predict     # Generate submission
  python run_pipeline.py -v                 # Verbose/debug output
        """,
    )
    parser.add_argument(
        "--mode", "-m",
        choices=["full", "train", "validate", "predict", "download"],
        default="full",
        help="Pipeline mode (default: full)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose/debug logging",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(mode=args.mode, verbose=args.verbose)
