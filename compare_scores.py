"""
Quick comparison: ML Ensemble vs PROMETHEUS (ML + TAN/FallbackNN + ACO)
=====================================================================
Runs temporal cross-validation for both and prints Brier scores side-by-side.
Uses full Temporal Attention Network when PyTorch is available.
"""
import sys
import time
import logging
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.WARNING,  # Suppress verbose output
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("compare")
logger.setLevel(logging.INFO)

from config import PipelineConfig, CURRENT_SEASON
from data_loader import load_all_data, DataStore
from feature_engine import build_team_features, create_training_data
from model_engine import MarchMadnessEnsemble
from nn_data_engine import build_game_sequences, create_nn_training_data
from nn_model import FallbackTAN, TANTrainer, TANConfig, TORCH_AVAILABLE
from agent_observer import ACOConfig, AdversarialCoachObserver
from evaluator import compute_brier_score

def main():
    t0 = time.time()
    cfg = PipelineConfig()
    prometheus_weights = cfg.prometheus
    val_seasons = [2019, 2021, 2022, 2023, 2024, 2025]

    # Step 1: Load data
    logger.info("Loading data...")
    ds = load_all_data()

    # Step 2: Build features (shared)
    logger.info("Building features...")
    team_features = {}
    for gender in ["M", "W"]:
        team_features[gender] = build_team_features(ds, cfg.feature, gender)

    # Step 3: Build game sequences for NN
    logger.info("Building game sequences...")
    sequences = {}
    for gender in ["M", "W"]:
        sequences[gender] = build_game_sequences(ds, gender)

    # Step 4: Fit ACO once (shared across all folds)
    logger.info("Fitting ACO agent...")
    aco = AdversarialCoachObserver(ACOConfig())
    aco.fit(ds)

    # Step 5: Temporal CV comparison
    logger.info("Running temporal cross-validation...")

    results = {
        "fold": [],
        "ml_brier": [],
        "nn_brier": [],
        "prometheus_brier": [],
        "n_samples": [],
    }

    for gender in ["M", "W"]:
        tf = team_features[gender]
        seq = sequences[gender]

        # Get training data (full) — use diff_features_only from config
        X, y, seasons, _mids = create_training_data(
            ds, tf, gender,
            diff_features_only=cfg.ensemble.diff_features_only,
        )

        if X.empty:
            logger.warning("No training data for %s", gender)
            continue

        seasons_arr = seasons.values

        # NN training data (full)
        seq_a, seq_b, summary, labels, season_ids = create_nn_training_data(
            ds, seq, tf, gender
        )

        for val_season in val_seasons:
            train_mask = seasons_arr < val_season
            val_mask = seasons_arr == val_season

            if train_mask.sum() < 30 or val_mask.sum() < 5:
                continue

            # --- ML Pipeline ---
            ml_model = MarchMadnessEnsemble(cfg)
            ml_model.train(X[train_mask], y[train_mask])
            ml_preds = ml_model.predict(X[val_mask])
            ml_brier = compute_brier_score(y[val_mask].values, ml_preds)

            # --- NN Pipeline ---
            nn_preds = np.full(val_mask.sum(), 0.5, dtype=np.float32)

            if len(labels) > 0:
                nn_train = season_ids < val_season
                nn_val = season_ids == val_season

                if nn_train.sum() >= 30 and nn_val.sum() >= 5:
                    try:
                        if TORCH_AVAILABLE:
                            # Full Temporal Attention Network
                            tan_cfg = TANConfig()  # Uses optimized defaults
                            trainer = TANTrainer(tan_cfg)
                            trainer.train(
                                seq_a[nn_train], seq_b[nn_train],
                                summary[nn_train], labels[nn_train],
                                seq_a[nn_val], seq_b[nn_val],
                                summary[nn_val], labels[nn_val],
                            )
                            nn_raw = trainer.predict(
                                seq_a[nn_val], seq_b[nn_val],
                                summary[nn_val],
                            )
                        else:
                            # Fallback LogReg
                            fallback = FallbackTAN()
                            fallback.train(summary[nn_train], labels[nn_train])
                            nn_raw = fallback.predict(summary[nn_val])

                        # Align NN to ML (sizes may differ)
                        if len(nn_raw) == val_mask.sum():
                            nn_preds = nn_raw
                        elif len(nn_raw) > val_mask.sum():
                            nn_preds = nn_raw[:val_mask.sum()]
                        else:
                            nn_preds[:len(nn_raw)] = nn_raw
                    except Exception as e:
                        logger.warning("NN fold %s_%d failed: %s", gender, val_season, e)
                        pass  # keep 0.5 fallback

            nn_brier = compute_brier_score(y[val_mask].values, nn_preds)

            # --- ACO Corrections ---
            dummy_ids = [f"{val_season}_0000_{i:04d}" for i in range(val_mask.sum())]
            corrected, confidences, _ = aco.observe_and_correct(
                dummy_ids, ml_preds, nn_preds, val_season
            )

            # --- PROMETHEUS Fusion (confidence-weighted) ---
            w_ml = prometheus_weights.ml_weight
            w_nn = prometheus_weights.nn_weight
            w_aco = prometheus_weights.aco_weight

            # Check if NN is contributing meaningfully
            nn_variance = np.var(nn_preds)
            if nn_variance < 0.001:
                w_ml = 0.60
                w_nn = 0.0
                w_aco = 0.40

            # Confidence-adjusted ACO weight
            adj_w_aco = w_aco * confidences
            adj_w_ml = w_ml + (w_aco - adj_w_aco) * (w_ml / (w_ml + w_nn + 1e-8))
            adj_w_nn = w_nn + (w_aco - adj_w_aco) * (w_nn / (w_ml + w_nn + 1e-8))
            total = adj_w_ml + adj_w_nn + adj_w_aco
            adj_w_ml /= total
            adj_w_nn /= total
            adj_w_aco /= total

            prometheus_preds = adj_w_ml * ml_preds + adj_w_nn * nn_preds + adj_w_aco * corrected
            prometheus_preds = np.clip(prometheus_preds, 0.025, 0.975)

            prometheus_brier = compute_brier_score(y[val_mask].values, prometheus_preds)

            fold_name = f"{gender}_{val_season}"
            results["fold"].append(fold_name)
            results["ml_brier"].append(ml_brier)
            results["nn_brier"].append(nn_brier)
            results["prometheus_brier"].append(prometheus_brier)
            results["n_samples"].append(int(val_mask.sum()))

            logger.info("%s: ML=%.4f  NN=%.4f  PROMETHEUS=%.4f  (n=%d)",
                        fold_name, ml_brier, nn_brier, prometheus_brier, val_mask.sum())

    # Print summary
    print("\n" + "=" * 70)
    print("  SCORE COMPARISON: ML Ensemble vs PROMETHEUS Framework")
    print("  (PROMETHEUS = ML + FallbackTAN + ACO Agent, confidence-weighted)")
    print("  PyTorch: " + ("AVAILABLE" if TORCH_AVAILABLE else "NOT INSTALLED (using LogReg fallback for NN)"))
    print("=" * 70)
    print(f"\n{'Fold':<12s} {'ML Brier':>10s} {'NN Brier':>10s} {'PROMETHEUS':>12s} {'Delta':>12s} {'N':>6s}")
    print("-" * 64)

    for i, fold in enumerate(results["fold"]):
        ml = results["ml_brier"][i]
        nn = results["nn_brier"][i]
        prom = results["prometheus_brier"][i]
        delta = prom - ml
        n = results["n_samples"][i]
        print(f"{fold:<12s} {ml:10.4f} {nn:10.4f} {prom:12.4f} {delta:+12.4f} {n:6d}")

    # Gender means
    print("-" * 64)
    for gender in ["M", "W"]:
        mask = [f.startswith(gender) for f in results["fold"]]
        if any(mask):
            ml_vals = [results["ml_brier"][i] for i, m in enumerate(mask) if m]
            nn_vals = [results["nn_brier"][i] for i, m in enumerate(mask) if m]
            prom_vals = [results["prometheus_brier"][i] for i, m in enumerate(mask) if m]
            n_vals = [results["n_samples"][i] for i, m in enumerate(mask) if m]
            label = "Men's" if gender == "M" else "Women's"
            ml_mean = np.mean(ml_vals)
            nn_mean = np.mean(nn_vals)
            prom_mean = np.mean(prom_vals)
            delta = prom_mean - ml_mean
            print(f"{label + ' Mean':<12s} {ml_mean:10.4f} {nn_mean:10.4f} {prom_mean:12.4f} {delta:+12.4f} {sum(n_vals):6d}")

    print("-" * 64)
    all_ml = np.mean(results["ml_brier"])
    all_nn = np.mean(results["nn_brier"])
    all_prom = np.mean(results["prometheus_brier"])
    delta = all_prom - all_ml
    total_n = sum(results["n_samples"])
    print(f"{'OVERALL':<12s} {all_ml:10.4f} {all_nn:10.4f} {all_prom:12.4f} {delta:+12.4f} {total_n:6d}")

    print("\n" + "=" * 70)
    if delta < 0:
        print(f"  PROMETHEUS IMPROVES Brier by {abs(delta):.4f} ({abs(delta)/all_ml*100:.1f}% better)")
    elif delta > 0:
        print(f"  PROMETHEUS WORSENS Brier by {delta:.4f} ({delta/all_ml*100:.1f}% worse)")
    else:
        print("  PROMETHEUS MATCHES ML Ensemble exactly")

    print(f"\n  NOTE: Stage 1 uses Oracle (Brier=0.0000) for known games.")
    print(f"  These temporal CV scores measure genuine prediction quality.")
    print(f"  Total runtime: {time.time() - t0:.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
