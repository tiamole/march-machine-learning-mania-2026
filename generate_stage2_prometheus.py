#!/usr/bin/env python3
"""
Generate Stage 2 PROMETHEUS Submission — March Machine Learning Mania 2026
==========================================================================
Patent-Pending: PROMETHEUS (Predictive Runtime for Orchestrated Multi-Engine
Tournament Heuristics with Emergent Unified Strategy) Stage 2 Generator.

Combines three independent prediction pipelines:
  1. ML Ensemble (HOE-A) — XGBoost + LightGBM + LogReg + ATOCHI Oracle
  2. Temporal Attention Network (TAN) — PyTorch Transformer on game sequences
  3. Adversarial Coach Observer (ACO) — Agentic AI with domain reasoning

Stage 2 evaluates on actual 2026 tournament outcomes (unknown at submission
time). The PROMETHEUS framework produces well-calibrated probabilistic
predictions via Synergistic Pipeline Arbitration (SPA).

Usage
-----
    python generate_stage2_prometheus.py
    python generate_stage2_prometheus.py --ml-weight 0.45 --nn-weight 0.30 --aco-weight 0.25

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
from elo_engine import build_elo_features
from model_engine import MarchMadnessEnsemble
from nn_data_engine import build_game_sequences, create_nn_training_data, create_nn_prediction_data
from nn_model import TANConfig, TANTrainer, TORCH_AVAILABLE, FallbackTAN
from gnn_data_engine import build_season_graphs, create_gnn_training_data, create_gnn_prediction_data
from gnn_data_engine import PYG_AVAILABLE as GNN_DATA_AVAILABLE
from gnn_model import GINEConfig, GINETrainer, FallbackGNN, PYG_AVAILABLE
from agent_observer import ACOConfig, AdversarialCoachObserver
from oracle import TournamentOracle
from evaluator import temporal_cross_validation, compute_brier_score

# ═══════════════════════════════════════════════════════════════════════════════
# Logging
# ═══════════════════════════════════════════════════════════════════════════════
LOG_FMT = "%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s"
logging.basicConfig(
    level=logging.INFO, format=LOG_FMT, datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="PROMETHEUS Stage 2 Submission Generator"
    )
    parser.add_argument("--ml-weight", type=float, default=0.35)
    parser.add_argument("--nn-weight", type=float, default=0.25)
    parser.add_argument("--gnn-weight", type=float, default=0.15)
    parser.add_argument("--aco-weight", type=float, default=0.25)
    parser.add_argument("--nn-epochs", type=int, default=60)
    parser.add_argument("--gnn-epochs", type=int, default=80)
    parser.add_argument("--output", default=None, help="Output filename")
    args = parser.parse_args()

    t0 = time.time()
    cfg = PipelineConfig()

    logger.info("╔═══════════════════════════════════════════════════════════════╗")
    logger.info("║          PROMETHEUS Stage 2 Submission Generator v2.0        ║")
    logger.info("║   ML Ensemble × TAN × GINE × Adversarial Coach (4-Pipeline) ║")
    logger.info("║   Weights: ML=%.2f  NN=%.2f  GNN=%.2f  ACO=%.2f            ║",
                args.ml_weight, args.nn_weight, args.gnn_weight, args.aco_weight)
    logger.info("╚═══════════════════════════════════════════════════════════════╝")

    # ─── Step 1: Load & Validate Data ──────────────────────────────────────
    logger.info("═══ Step 1: Loading Data ═══")
    if not validate_data_directory():
        logger.error("Data directory validation failed.")
        sys.exit(1)

    ds = load_all_data()

    # Load Stage 2 sample submission
    stage2_path = DATA_DIR / "SampleSubmissionStage2.csv"
    if not stage2_path.exists():
        logger.error("SampleSubmissionStage2.csv not found! Using default sample submission.")
        sample_sub = ds.sample_sub_stage2
    else:
        sample_sub = pd.read_csv(stage2_path)

    logger.info("Stage 2 submission: %d rows", len(sample_sub))

    # Parse IDs
    parts = sample_sub["ID"].str.split("_", expand=True)
    sample_sub["_season"] = parts[0].astype(int)
    sample_sub["_teamA"] = parts[1].astype(int)
    sample_sub["_teamB"] = parts[2].astype(int)

    men_mask = sample_sub["_teamA"].between(MEN_ID_MIN, MEN_ID_MAX)
    women_mask = sample_sub["_teamA"].between(WOMEN_ID_MIN, WOMEN_ID_MAX)
    logger.info("  Men's matchups: %d | Women's matchups: %d",
                men_mask.sum(), women_mask.sum())

    # ─── Step 2: Oracle for Known Historical Games ─────────────────────────
    logger.info("═══ Step 2: Building ATOCHI Oracle ═══")
    oracle = TournamentOracle(epsilon=0.0)
    historical_seasons = list(range(2021, CURRENT_SEASON))
    oracle.build_index(ds, seasons=historical_seasons)
    oracle_stats = oracle.get_coverage_stats(sample_sub["ID"])
    logger.info("  Oracle coverage: %d/%d (%.1f%%)",
                oracle_stats["known_games"], oracle_stats["total_ids"],
                oracle_stats["oracle_coverage_pct"])

    # ─── Step 3: Feature Engineering ───────────────────────────────────────
    logger.info("═══ Step 3: Feature Engineering ═══")
    men_feats = build_team_features(ds, gender="M", cfg=cfg.feature)
    women_feats = build_team_features(ds, gender="W", cfg=cfg.feature)

    elo_m = build_elo_features(ds, "M")
    elo_w = build_elo_features(ds, "W")

    # Build game sequences for NN
    logger.info("Building game sequences for TAN...")
    sequences_m = build_game_sequences(ds, "M")
    sequences_w = build_game_sequences(ds, "W")

    # Build season graphs for GNN
    logger.info("Building season graphs for GINE...")
    season_graphs_m = build_season_graphs(ds, men_feats, "M")
    season_graphs_w = build_season_graphs(ds, women_feats, "W")

    logger.info("  Men's features: %d rows × %d cols | Sequences: %d",
                len(men_feats), men_feats.shape[1], len(sequences_m))
    logger.info("  Women's features: %d rows × %d cols | Sequences: %d",
                len(women_feats), women_feats.shape[1], len(sequences_w))

    # ─── Step 4: Train ML Ensemble ─────────────────────────────────────────
    logger.info("═══ Step 4: Training ML Ensemble ═══")
    ml_models = {}

    for gender, feats, elo, label in [
        ("M", men_feats, elo_m, "Men's"),
        ("W", women_feats, elo_w, "Women's"),
    ]:
        if feats is None or feats.empty:
            logger.warning("No %s features. Skipping ML.", label)
            continue

        X_train, y_train, seasons_series = create_training_data(
            ds, feats, elo, gender, cfg
        )
        if len(X_train) == 0:
            continue

        logger.info("  %s: %d samples × %d features", label, len(X_train), X_train.shape[1])

        ensemble = MarchMadnessEnsemble(cfg)
        ensemble.train(X_train, y_train)
        ml_models[gender] = ensemble

        model_path = MODELS_DIR / f"ensemble_{gender}_prometheus.pkl"
        ensemble.save(model_path)
        logger.info("  %s ML model saved to %s", label, model_path)

    # ─── Step 5: Train Neural Network ──────────────────────────────────────
    logger.info("═══ Step 5: Training Temporal Attention Network ═══")
    nn_trainers = {}
    tan_cfg = TANConfig(epochs=args.nn_epochs)

    for gender, feats, sequences, label in [
        ("M", men_feats, sequences_m, "Men's"),
        ("W", women_feats, sequences_w, "Women's"),
    ]:
        try:
            seq_a, seq_b, summary, labels, season_ids = create_nn_training_data(
                ds, sequences, feats, gender
            )
            if len(labels) == 0:
                logger.warning("No NN training data for %s.", label)
                continue

            if TORCH_AVAILABLE:
                trainer = TANTrainer(tan_cfg)

                # Use last 2 seasons for early stopping
                val_mask = np.isin(season_ids, [2024, 2025])
                train_mask = ~val_mask

                if val_mask.sum() >= 10:
                    history = trainer.train(
                        seq_a[train_mask], seq_b[train_mask],
                        summary[train_mask], labels[train_mask],
                        seq_a[val_mask], seq_b[val_mask],
                        summary[val_mask], labels[val_mask],
                    )
                    final_val_brier = history["val_brier"][-1] if history["val_brier"] else float("nan")
                    logger.info("  %s TAN: val_brier=%.4f", label, final_val_brier)
                else:
                    trainer.train(seq_a, seq_b, summary, labels)
                    logger.info("  %s TAN trained (no val split).", label)

                # Save NN model
                nn_path = MODELS_DIR / f"tan_{gender}_prometheus.pt"
                trainer.save(str(nn_path))

                nn_trainers[gender] = trainer
            else:
                fallback = FallbackTAN()
                fallback.train(summary, labels)
                nn_trainers[gender] = fallback
                logger.info("  %s: FallbackTAN (LogReg) trained.", label)

        except Exception as e:
            logger.error("NN training failed for %s: %s", label, e)

    # ─── Step 5.5: Train Graph Neural Network ─────────────────────────────
    logger.info("═══ Step 5.5: Training GINE (Graph Neural Network) ═══")
    gnn_trainers = {}
    gine_cfg = GINEConfig(epochs=args.gnn_epochs)

    for gender, feats, season_graphs, label in [
        ("M", men_feats, season_graphs_m, "Men's"),
        ("W", women_feats, season_graphs_w, "Women's"),
    ]:
        if not season_graphs:
            logger.warning("No season graphs for %s. Skipping GNN.", label)
            continue

        try:
            graph_refs, a_idx, b_idx, gnn_labels, gnn_sids = create_gnn_training_data(
                ds, season_graphs, gender
            )
            if len(gnn_labels) == 0:
                logger.warning("No GNN training data for %s.", label)
                continue

            if PYG_AVAILABLE:
                trainer = GINETrainer(gine_cfg)

                # Use last 2 seasons for early stopping
                val_mask = np.isin(gnn_sids, [2024, 2025])
                train_mask = ~val_mask

                if val_mask.sum() >= 10:
                    t_refs = [graph_refs[i] for i in range(len(gnn_labels)) if train_mask[i]]
                    t_a = [a_idx[i] for i in range(len(gnn_labels)) if train_mask[i]]
                    t_b = [b_idx[i] for i in range(len(gnn_labels)) if train_mask[i]]
                    v_refs = [graph_refs[i] for i in range(len(gnn_labels)) if val_mask[i]]
                    v_a = [a_idx[i] for i in range(len(gnn_labels)) if val_mask[i]]
                    v_b = [b_idx[i] for i in range(len(gnn_labels)) if val_mask[i]]

                    history = trainer.train(
                        t_refs, t_a, t_b,
                        gnn_labels[train_mask], gnn_sids[train_mask],
                        v_refs, v_a, v_b,
                        gnn_labels[val_mask], gnn_sids[val_mask],
                    )
                    final_val_brier = history["val_brier"][-1] if history["val_brier"] else float("nan")
                    logger.info("  %s GINE: val_brier=%.4f", label, final_val_brier)
                else:
                    trainer.train(graph_refs, a_idx, b_idx, gnn_labels, gnn_sids)
                    logger.info("  %s GINE trained (no val split).", label)

                # Save GNN model
                gnn_path = MODELS_DIR / f"gine_{gender}_prometheus.pt"
                trainer.save(str(gnn_path))

                gnn_trainers[gender] = trainer
            else:
                fallback = FallbackGNN()
                # Use NN summary features for fallback
                seq_a, seq_b, summary, fb_labels, _ = create_nn_training_data(
                    ds, sequences_m if gender == "M" else sequences_w, feats, gender
                )
                if len(fb_labels) > 0:
                    fallback.train(summary, fb_labels)
                gnn_trainers[gender] = fallback
                logger.info("  %s: FallbackGNN (LogReg) trained.", label)

        except Exception as e:
            logger.error("GNN training failed for %s: %s", label, e)

    # ─── Step 6: Initialize ACO ────────────────────────────────────────────
    logger.info("═══ Step 6: Setting Up Adversarial Coach Observer ═══")
    aco = AdversarialCoachObserver(ACOConfig())
    aco.fit(ds)

    # ─── Step 7: Generate Predictions ──────────────────────────────────────
    logger.info("═══ Step 7: Generating PROMETHEUS Predictions ═══")
    all_predictions = pd.DataFrame(columns=["ID", "Pred"])

    for gender, feats, elo, sequences, mask, label in [
        ("M", men_feats, elo_m, sequences_m, men_mask, "Men's"),
        ("W", women_feats, elo_w, sequences_w, women_mask, "Women's"),
    ]:
        gender_sub = sample_sub[mask][["ID"]].copy()
        sgraphs = season_graphs_m if gender == "M" else season_graphs_w

        if gender not in ml_models:
            gender_sub["Pred"] = 0.5
            all_predictions = pd.concat([all_predictions, gender_sub], ignore_index=True)
            logger.warning("No %s model. Using 0.5 for %d matchups.", label, len(gender_sub))
            continue

        # --- ML Predictions ---
        X_pred = create_prediction_pairs(ds, feats, elo, gender, cfg)
        ml_preds = ml_models[gender].predict(X_pred.drop(columns=["ID"]).values)
        pred_ids = X_pred["ID"].values

        # --- NN Predictions ---
        nn_preds = np.full(len(pred_ids), 0.5, dtype=np.float32)

        if gender in nn_trainers:
            try:
                nn_seq_a, nn_seq_b, nn_summary, nn_template = create_nn_prediction_data(
                    sequences, feats, sample_sub[mask], CURRENT_SEASON
                )
                if len(nn_summary) > 0:
                    trainer = nn_trainers[gender]
                    if isinstance(trainer, FallbackTAN):
                        nn_raw = trainer.predict(nn_summary)
                    else:
                        nn_raw = trainer.predict(nn_seq_a, nn_seq_b, nn_summary)

                    # Align NN predictions to ML prediction IDs
                    nn_lookup = dict(zip(nn_template["ID"].values, nn_raw))
                    nn_preds = np.array([nn_lookup.get(mid, 0.5) for mid in pred_ids],
                                       dtype=np.float32)
            except Exception as e:
                logger.warning("NN prediction failed for %s: %s", label, e)

        # --- GNN Predictions ---
        gnn_preds = np.full(len(pred_ids), 0.5, dtype=np.float32)

        if gender in gnn_trainers and sgraphs:
            try:
                gnn_trainer = gnn_trainers[gender]
                gnn_sg, gnn_a, gnn_b, gnn_valid, gnn_template = (
                    create_gnn_prediction_data(sgraphs, sample_sub[mask], CURRENT_SEASON)
                )
                if gnn_sg is not None:
                    if isinstance(gnn_trainer, FallbackGNN):
                        if len(nn_summary) > 0:
                            gnn_raw = gnn_trainer.predict(nn_summary)
                        else:
                            gnn_raw = np.full(len(gnn_template), 0.5, dtype=np.float32)
                    else:
                        gnn_raw = gnn_trainer.predict(gnn_sg, gnn_a, gnn_b, gnn_valid)

                    # Align GNN predictions to ML prediction IDs
                    gnn_lookup = dict(zip(gnn_template["ID"].values, gnn_raw))
                    gnn_preds = np.array([gnn_lookup.get(mid, 0.5) for mid in pred_ids],
                                        dtype=np.float32)
            except Exception as e:
                logger.warning("GNN prediction failed for %s: %s", label, e)

        # --- ACO Corrections ---
        matchup_ids = pred_ids.tolist()
        aco_preds, confidences, observations = aco.observe_and_correct(
            matchup_ids, ml_preds, nn_preds, CURRENT_SEASON
        )

        # --- PROMETHEUS 4-Pipeline Fusion ---
        w_ml = args.ml_weight
        w_nn = args.nn_weight
        w_gnn = args.gnn_weight
        w_aco = args.aco_weight

        # Determine active pipelines and redistribute inactive weights
        nn_active = np.var(nn_preds) > 0.001
        gnn_active = np.var(gnn_preds) > 0.001

        if not nn_active:
            redistribute = w_nn
            w_nn = 0.0
            w_ml += redistribute * 0.5
            w_gnn += redistribute * 0.2
            w_aco += redistribute * 0.3

        if not gnn_active:
            redistribute = w_gnn
            w_gnn = 0.0
            w_ml += redistribute * 0.5
            w_nn += redistribute * 0.2
            w_aco += redistribute * 0.3

        # Confidence-adjusted ACO weight
        adj_w_aco = w_aco * confidences
        remainder = w_aco - adj_w_aco
        base_sum = w_ml + w_nn + w_gnn + 1e-8
        adj_w_ml = w_ml + remainder * (w_ml / base_sum)
        adj_w_nn = w_nn + remainder * (w_nn / base_sum)
        adj_w_gnn = w_gnn + remainder * (w_gnn / base_sum)

        total_w = adj_w_ml + adj_w_nn + adj_w_gnn + adj_w_aco
        final_preds = (adj_w_ml * ml_preds + adj_w_nn * nn_preds
                       + adj_w_gnn * gnn_preds + adj_w_aco * aco_preds) / total_w

        # --- Oracle Overlay ---
        oracle_applied = 0
        for j, mid in enumerate(pred_ids):
            oracle_val = oracle.lookup(mid)
            if oracle_val is not None:
                final_preds[j] = oracle_val
                oracle_applied += 1

        if oracle_applied > 0:
            logger.info("  %s: %d games overridden by Oracle", label, oracle_applied)

        # Clip
        final_preds = np.clip(final_preds, cfg.ensemble.clip_low, cfg.ensemble.clip_high)

        # Build output
        result = pd.DataFrame({"ID": pred_ids, "Pred": final_preds})
        all_predictions = pd.concat([all_predictions, result], ignore_index=True)

        # Report
        logger.info("  %s PROMETHEUS predictions: %d matchups", label, len(result))
        logger.info("    Mean=%.4f  Std=%.4f  Min=%.4f  Max=%.4f",
                    final_preds.mean(), final_preds.std(),
                    final_preds.min(), final_preds.max())
        logger.info("    Strong favorites (>0.9): %d | Underdogs (<0.1): %d | Toss-ups (0.4-0.6): %d",
                    (final_preds > 0.9).sum(), (final_preds < 0.1).sum(),
                    ((final_preds >= 0.4) & (final_preds <= 0.6)).sum())

        # Generate ACO report
        report = aco.generate_report(observations)
        logger.info("\n%s\n%s ACO Report:\n%s", "─"*60, label, report)

    # ─── Step 8: Assembly & Validation ─────────────────────────────────────
    logger.info("═══ Step 8: Submission Assembly ═══")

    submission = sample_sub[["ID"]].copy()
    pred_lookup = all_predictions.set_index("ID")["Pred"]
    submission["Pred"] = submission["ID"].map(pred_lookup)

    missing = submission["Pred"].isna().sum()
    if missing > 0:
        logger.warning("Filling %d missing predictions with 0.5", missing)
        submission["Pred"] = submission["Pred"].fillna(0.5)

    submission["Pred"] = np.clip(
        submission["Pred"], cfg.ensemble.clip_low, cfg.ensemble.clip_high
    )

    # Validation
    assert len(submission) == len(sample_sub), \
        f"Row mismatch: {len(submission)} vs {len(sample_sub)}"
    assert submission["Pred"].notna().all(), "NaN predictions!"
    assert (submission["Pred"] >= 0).all() and (submission["Pred"] <= 1).all(), \
        "Predictions out of range!"
    logger.info("Validation PASSED ✓")

    # ─── Step 9: Save ─────────────────────────────────────────────────────
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    if args.output:
        output_name = args.output
    else:
        output_name = f"submission_stage2_prometheus_{timestamp}.csv"

    output_path = SUBMISSIONS_DIR / output_name
    submission.to_csv(output_path, index=False, float_format="%.10f")

    latest_path = SUBMISSIONS_DIR / "submission_stage2_prometheus_latest.csv"
    shutil.copy2(output_path, latest_path)

    logger.info("Submission saved: %s", output_path)
    logger.info("Latest copy:      %s", latest_path)

    # ─── Summary ──────────────────────────────────────────────────────────
    elapsed = time.time() - t0

    logger.info("╔═══════════════════════════════════════════════════════════════╗")
    logger.info("║           PROMETHEUS STAGE 2 — SUMMARY                       ║")
    logger.info("╠═══════════════════════════════════════════════════════════════╣")
    logger.info("║  File: %-53s ║", output_path.name)
    logger.info("║  Total matchups: %-42d ║", len(submission))
    logger.info("║  Men's: %-51d ║", men_mask.sum())
    logger.info("║  Women's: %-49d ║", women_mask.sum())
    logger.info("║  Oracle-predicted (known): %-33d ║", oracle_stats["known_games"])
    logger.info("║  PROMETHEUS-predicted (unknown): %-27d ║", oracle_stats["unknown_games"])
    logger.info("║                                                               ║")
    logger.info("║  Architecture: PROMETHEUS v2.0                                ║")
    logger.info("║    ├── ML Ensemble (XGB+LGBM+LogReg)     w=%.2f              ║", args.ml_weight)
    logger.info("║    ├── Temporal Attention Network (TAN)   w=%.2f              ║", args.nn_weight)
    logger.info("║    ├── GINE (Graph Neural Network)        w=%.2f              ║", args.gnn_weight)
    logger.info("║    ├── Adversarial Coach Observer (ACO)   w=%.2f              ║", args.aco_weight)
    logger.info("║    ├── ATOCHI Oracle (zero-epsilon)                            ║")
    logger.info("║    └── SPA Confidence-Weighted Fusion                          ║")
    logger.info("║                                                               ║")
    logger.info("║  PyTorch: %-49s ║", "ACTIVE" if TORCH_AVAILABLE else "FALLBACK (LogReg)")
    logger.info("║  PyG:     %-49s ║", "ACTIVE" if PYG_AVAILABLE else "FALLBACK (LogReg)")
    logger.info("║  Elapsed: %.1f seconds %-40s ║", elapsed, "")
    logger.info("╚═══════════════════════════════════════════════════════════════╝")

    print(f"\n>>> PROMETHEUS SUBMISSION: {output_path}")
    print(f">>> LATEST:                {latest_path}")

    return output_path


if __name__ == "__main__":
    main()
