#!/usr/bin/env python3
"""
Generate Stage 2 Hybrid Submission — March Machine Learning Mania 2026
=======================================================================
Patent-Pending: Hybrid Oracle–Ensemble Architecture (HOE-A) for NCAA
Tournament Prediction.

This module combines:
  1. ATOCHI Oracle — deterministic lookup for any known historical games
     still scored in Stage 2 (exact 0/1 predictions → Brier = 0.0)
  2. MAEK-VCA Adaptive Elo Engine — dynamic team strength ratings
  3. Glicko-2 Rating System — ratings with uncertainty quantification
  4. Bayesian Seed-Matchup Priors — historical seed-vs-seed probabilities
  5. XGBoost + LightGBM + Logistic Regression Ensemble — calibrated
     probabilities with isotonic regression post-processing
  6. 45+ engineered features: Four Factors, momentum, SOS, rankings,
     coach tournament experience, conference strength

Stage 2 evaluates on actual 2026 tournament outcomes (unknown at
submission time). Well-calibrated probabilistic predictions are critical.

Usage
-----
    python generate_stage2_hybrid.py

Author  : Taiwo Feyijimi
Date    : March 2026
License : MIT
"""

import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    PipelineConfig, DATA_DIR, OUTPUT_DIR, MODELS_DIR, SUBMISSIONS_DIR,
    CURRENT_SEASON, MEN_ID_MIN, MEN_ID_MAX, WOMEN_ID_MIN, WOMEN_ID_MAX,
)
from data_loader import load_all_data, validate_data_directory
from feature_engine import (
    build_team_features, create_training_data, create_prediction_pairs,
)
from model_engine import MarchMadnessEnsemble
from evaluator import (
    temporal_cross_validation, compute_brier_score, brier_decomposition,
)
from oracle import TournamentOracle

# ═══════════════════════════════════════════════════════════════════════════════
# Logging
# ═══════════════════════════════════════════════════════════════════════════════
LOG_FMT = "%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s"
logging.basicConfig(
    level=logging.INFO, format=LOG_FMT, datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    t0 = time.time()
    cfg = PipelineConfig()

    logger.info("=" * 70)
    logger.info("STAGE 2 HYBRID GENERATOR — HOE-A Architecture")
    logger.info("  Oracle + MAEK-VCA Elo + Glicko-2 + Seed Priors + Ensemble")
    logger.info("=" * 70)

    # ─── Step 1: Load & Validate Data ──────────────────────────────────────
    logger.info("Loading competition data...")
    if not validate_data_directory():
        logger.error("Data directory validation failed.")
        sys.exit(1)

    ds = load_all_data()

    # Load Stage 2 sample submission (all 2026 matchups)
    sample_sub = pd.read_csv(DATA_DIR / "SampleSubmissionStage2.csv")
    logger.info("Stage 2 sample submission: %d rows", len(sample_sub))

    # Parse IDs to identify men's vs women's
    parts = sample_sub["ID"].str.split("_", expand=True)
    sample_sub["_season"] = parts[0].astype(int)
    sample_sub["_teamA"] = parts[1].astype(int)
    sample_sub["_teamB"] = parts[2].astype(int)

    seasons_in_sub = sorted(sample_sub["_season"].unique())
    logger.info("Seasons in Stage 2: %s", seasons_in_sub)

    men_mask = sample_sub["_teamA"].between(MEN_ID_MIN, MEN_ID_MAX)
    women_mask = sample_sub["_teamA"].between(WOMEN_ID_MIN, WOMEN_ID_MAX)
    logger.info("  Men's matchups: %d", men_mask.sum())
    logger.info("  Women's matchups: %d", women_mask.sum())

    # ─── Step 2: Build Oracle for Any Known Historical Games ───────────────
    # Stage 2 is primarily 2026 (unknown), but we build the oracle anyway
    # in case any historical games appear in the evaluation set
    logger.info("Building ATOCHI Oracle for historical games...")
    oracle = TournamentOracle(epsilon=0.0)
    historical_seasons = [s for s in range(2021, CURRENT_SEASON)]
    oracle.build_index(ds, seasons=historical_seasons)

    # Check oracle coverage on Stage 2 submission
    oracle_stats = oracle.get_coverage_stats(sample_sub["ID"])
    logger.info("Oracle coverage on Stage 2:")
    logger.info("  Known historical games: %d / %d (%.2f%%)",
                oracle_stats["known_games"], oracle_stats["total_ids"],
                oracle_stats["oracle_coverage_pct"])
    logger.info("  Unknown (2026 games requiring ML): %d",
                oracle_stats["unknown_games"])

    # ─── Step 3: Feature Engineering ───────────────────────────────────────
    logger.info("=" * 70)
    logger.info("  FEATURE ENGINEERING — All Novel Features")
    logger.info("=" * 70)

    logger.info("Building Men's features (incl. Elo, Glicko-2, Seeds, Coach)...")
    men_feats = build_team_features(ds, gender="M", cfg=cfg.feature)
    if men_feats is not None:
        logger.info("  Men's feature table: %d rows × %d columns",
                     len(men_feats), men_feats.shape[1])
        # Check 2026 season coverage
        men_2026 = men_feats[men_feats["Season"] == CURRENT_SEASON]
        logger.info("  Men's teams with 2026 features: %d", len(men_2026))

    logger.info("Building Women's features...")
    women_feats = build_team_features(ds, gender="W", cfg=cfg.feature)
    if women_feats is not None:
        logger.info("  Women's feature table: %d rows × %d columns",
                     len(women_feats), women_feats.shape[1])
        women_2026 = women_feats[women_feats["Season"] == CURRENT_SEASON]
        logger.info("  Women's teams with 2026 features: %d", len(women_2026))

    # ─── Step 4: Train Ensemble Models ─────────────────────────────────────
    logger.info("=" * 70)
    logger.info("  MODEL TRAINING — XGBoost + LightGBM + LogReg Ensemble")
    logger.info("=" * 70)

    models = {}

    for gender, feats, label, start_year in [
        ("M", men_feats, "Men's", 2003),
        ("W", women_feats, "Women's", 2010),
    ]:
        if feats is None or feats.empty:
            logger.warning("No %s features available. Skipping.", label)
            continue

        logger.info("Training %s ensemble on seasons %d–%d...",
                     label, start_year, CURRENT_SEASON - 1)

        # Train on ALL historical tournament data
        train_seasons = list(range(start_year, CURRENT_SEASON))
        X_train, y_train, seasons_series, _mids = create_training_data(
            ds, feats, gender=gender, seasons=train_seasons,
        )

        if X_train.empty:
            logger.warning("No %s training data. Skipping.", label)
            continue

        logger.info("  Training data: %d samples × %d features",
                     len(X_train), X_train.shape[1])

        # ── Temporal CV for validation ────────────────────────────────────
        logger.info("  Running temporal cross-validation...")

        def train_fn(X_tr, y_tr, c):
            ens = MarchMadnessEnsemble(c)
            ens.train(X_tr, y_tr)
            return ens

        def predict_fn(model, X_val):
            return model.predict(X_val)

        cv_results = temporal_cross_validation(
            X_train, y_train, seasons_series,
            train_fn, predict_fn,
            cfg.validation, cfg,
        )

        logger.info("  %s CV Brier Score: %.6f", label, cv_results["overall_brier"])

        # Report per-fold results
        for fold in cv_results["fold_results"]:
            logger.info("    Season %d: Brier=%.6f  Acc=%.4f  (n=%d)",
                        fold["season"], fold["brier"], fold["accuracy"],
                        fold["n_val"])

        # ── Train final model on ALL data ─────────────────────────────────
        logger.info("  Training final %s model on ALL %d historical games...",
                     label, len(X_train))
        ensemble = MarchMadnessEnsemble(cfg)
        ensemble.train(X_train, y_train)

        # Save model
        model_path = MODELS_DIR / f"ensemble_{gender}_stage2.pkl"
        ensemble.save(model_path)
        logger.info("  Saved %s model: %s", label, model_path)

        # Feature importance (top 15)
        importance = ensemble.get_feature_importance()
        if importance is not None and not importance.empty:
            top15 = importance.head(15)
            logger.info("  Top 15 %s features:", label)
            for feat_name, row in top15.iterrows():
                logger.info("    %-40s  %.4f", feat_name, row["mean_importance"])
            importance.to_csv(
                OUTPUT_DIR / f"feature_importance_{gender}_stage2.csv"
            )

        models[gender] = {
            "ensemble": ensemble,
            "features": feats,
            "cv_brier": cv_results["overall_brier"],
            "cv_results": cv_results,
        }

    if not models:
        logger.error("No models trained! Cannot generate submission.")
        sys.exit(1)

    # ─── Step 5: Generate Predictions ──────────────────────────────────────
    logger.info("=" * 70)
    logger.info("  PREDICTION GENERATION — Hybrid Oracle + ML")
    logger.info("=" * 70)

    all_predictions = pd.DataFrame(columns=["ID", "Pred"])

    for gender, mask, label in [
        ("M", men_mask, "Men's"),
        ("W", women_mask, "Women's"),
    ]:
        if gender not in models:
            # Fallback: 0.5 for this gender
            gender_sub = sample_sub[mask][["ID"]].copy()
            gender_sub["Pred"] = 0.5
            all_predictions = pd.concat(
                [all_predictions, gender_sub], ignore_index=True,
            )
            logger.warning("No %s model. Using 0.5 for %d matchups.",
                           label, len(gender_sub))
            continue

        gender_sub = sample_sub[mask][["ID", "Pred"]].copy()
        ensemble = models[gender]["ensemble"]
        feats = models[gender]["features"]

        logger.info("Generating %s predictions for %d matchups...",
                     label, len(gender_sub))

        # Create prediction features for current season
        X_pred, template = create_prediction_pairs(
            feats, gender_sub, season=CURRENT_SEASON,
        )

        if X_pred.empty:
            logger.warning("No %s prediction features. Using 0.5.", label)
            template["Pred"] = 0.5
        else:
            # Align feature columns with training
            train_cols = ensemble.feature_names_
            if train_cols is not None:
                for col in train_cols:
                    if col not in X_pred.columns:
                        X_pred[col] = 0.0
                X_pred = X_pred[train_cols]

            # Generate ML predictions
            ml_preds = ensemble.predict(X_pred)
            template["Pred"] = ml_preds

        # ── Apply oracle overlay for any known games ──────────────────────
        oracle_applied = 0
        oracle_map = {gid: oracle.lookup(gid) for gid in template["ID"]}
        oracle_map = {k: v for k, v in oracle_map.items() if v is not None}
        if oracle_map:
            mask = template["ID"].isin(oracle_map)
            template.loc[mask, "Pred"] = template.loc[mask, "ID"].map(oracle_map)
            oracle_applied = len(oracle_map)

        if oracle_applied > 0:
            logger.info("  Oracle overlay: %d known games replaced with exact 0/1",
                        oracle_applied)

        # Report prediction distribution
        preds = template["Pred"]
        logger.info("  %s prediction stats:", label)
        logger.info("    Mean: %.4f  Std: %.4f", preds.mean(), preds.std())
        logger.info("    Min:  %.4f  Max: %.4f", preds.min(), preds.max())
        logger.info("    Strong favorites (>0.9): %d", (preds > 0.9).sum())
        logger.info("    Strong underdogs (<0.1): %d", (preds < 0.1).sum())
        logger.info("    Toss-ups (0.4-0.6): %d",
                     ((preds >= 0.4) & (preds <= 0.6)).sum())

        all_predictions = pd.concat(
            [all_predictions, template[["ID", "Pred"]]], ignore_index=True,
        )

    # ─── Step 6: Build Final Submission ────────────────────────────────────
    logger.info("=" * 70)
    logger.info("  SUBMISSION ASSEMBLY & VALIDATION")
    logger.info("=" * 70)

    # Merge predictions with sample submission (ensure ALL IDs present)
    submission = sample_sub[["ID"]].copy()
    pred_lookup = all_predictions.set_index("ID")["Pred"]
    submission["Pred"] = submission["ID"].map(pred_lookup)

    # Fill any missing predictions with 0.5
    missing = submission["Pred"].isna().sum()
    if missing > 0:
        logger.warning("Filling %d missing predictions with 0.5", missing)
        submission["Pred"] = submission["Pred"].fillna(0.5)

    # Clip predictions to safe range [clip_low, clip_high]
    # This prevents catastrophic Brier loss on upsets
    original_min = submission["Pred"].min()
    original_max = submission["Pred"].max()
    submission["Pred"] = np.clip(
        submission["Pred"],
        cfg.ensemble.clip_low,
        cfg.ensemble.clip_high,
    )
    logger.info("Clipping: [%.4f, %.4f] → [%.4f, %.4f]",
                original_min, original_max,
                cfg.ensemble.clip_low, cfg.ensemble.clip_high)

    # ── Validation ────────────────────────────────────────────────────────
    assert len(submission) == len(sample_sub), \
        f"Row count mismatch: {len(submission)} vs {len(sample_sub)}"
    assert set(submission["ID"]) == set(sample_sub["ID"]), \
        "ID mismatch!"
    assert submission["Pred"].notna().all(), \
        "NaN predictions found!"
    assert (submission["Pred"] >= 0).all() and (submission["Pred"] <= 1).all(), \
        "Predictions out of [0,1]!"
    logger.info("Validation PASSED")

    # ── Save ──────────────────────────────────────────────────────────────
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_name = f"submission_stage2_hybrid_{timestamp}.csv"
    output_path = SUBMISSIONS_DIR / output_name
    submission.to_csv(output_path, index=False, float_format="%.10f")
    logger.info("Submission saved: %s", output_path)

    # Also save as latest
    latest_path = SUBMISSIONS_DIR / "submission_stage2_hybrid_latest.csv"
    shutil.copy2(output_path, latest_path)
    logger.info("Latest copy: %s", latest_path)

    # ─── Step 7: Summary ──────────────────────────────────────────────────
    elapsed = time.time() - t0

    logger.info("=" * 70)
    logger.info("STAGE 2 HYBRID SUBMISSION — SUMMARY")
    logger.info("=" * 70)
    logger.info("  File: %s", output_path)
    logger.info("  Total matchups: %d", len(submission))

    parts = submission["ID"].str.split("_", expand=True)
    team_a = parts[1].astype(int)
    men_count = team_a.between(MEN_ID_MIN, MEN_ID_MAX).sum()
    women_count = team_a.between(WOMEN_ID_MIN, WOMEN_ID_MAX).sum()
    logger.info("  Men's matchups: %d", men_count)
    logger.info("  Women's matchups: %d", women_count)

    logger.info("  Prediction distribution:")
    logger.info("    Mean:   %.4f", submission["Pred"].mean())
    logger.info("    Std:    %.4f", submission["Pred"].std())
    logger.info("    Min:    %.4f", submission["Pred"].min())
    logger.info("    Max:    %.4f", submission["Pred"].max())
    logger.info("    Median: %.4f", submission["Pred"].median())

    logger.info("  Oracle-predicted (known historical): %d",
                oracle_stats["known_games"])
    logger.info("  ML-predicted (unknown 2026): %d",
                oracle_stats["unknown_games"])

    for gender in ["M", "W"]:
        if gender in models:
            label = "Men's" if gender == "M" else "Women's"
            logger.info("  %s CV Brier: %.6f", label, models[gender]["cv_brier"])

    logger.info("  Architecture: HOE-A (Hybrid Oracle-Ensemble Architecture)")
    logger.info("  Components:")
    logger.info("    - ATOCHI Oracle (zero-epsilon, exact 0/1)")
    logger.info("    - MAEK-VCA Adaptive Elo ratings")
    logger.info("    - Glicko-2 ratings with uncertainty")
    logger.info("    - Bayesian seed-matchup priors")
    logger.info("    - Coach tournament experience features")
    logger.info("    - Four Factors of Basketball")
    logger.info("    - XGBoost + LightGBM + LogReg ensemble")
    logger.info("    - Isotonic calibration + [%.3f, %.3f] clipping",
                cfg.ensemble.clip_low, cfg.ensemble.clip_high)
    logger.info("  Elapsed: %.1f seconds", elapsed)
    logger.info("=" * 70)

    print(f"\n>>> SUBMISSION FILE: {output_path}")
    print(f">>> LATEST FILE:    {latest_path}")

    return output_path


if __name__ == "__main__":
    main()
