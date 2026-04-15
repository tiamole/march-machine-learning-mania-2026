"""
Quick diagnostic: Per-model correlation with outcomes for Men's tournament games.
Checks for sign-flip bugs or label convention mismatches.

For each holdout season, trains ensemble on seasons < holdout, gets individual
model predictions, then computes Pearson correlation and mean prediction for
label=1 vs label=0 games.
"""

import numpy as np
import pandas as pd
from scipy import stats

from config import PipelineConfig, DATA_DIR, MEN_ID_MIN, MEN_ID_MAX
from data_loader import load_all_data
from feature_engine import build_team_features, create_training_data, create_prediction_pairs
from model_engine import MarchMadnessEnsemble

import logging
logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def run_diagnostic():
    print("=" * 70)
    print("  PROMETHEUS — Per-Model Correlation Diagnostic")
    print("  Checking for sign-flip bugs in M tournament predictions")
    print("=" * 70)

    cfg = PipelineConfig()
    ds = load_all_data(DATA_DIR)
    team_features = build_team_features(ds, cfg.feature, "M")

    tourney = ds.m_tourney_compact
    if tourney is None or tourney.empty:
        print("ERROR: No men's tournament data found.")
        return

    # Check all Stage 1 seasons
    for season in [2022, 2023, 2024, 2025]:
        print(f"\n{'─' * 70}")
        print(f"  M {season} — Tournament Correlation Diagnostic")
        print(f"{'─' * 70}")

        # Train on seasons < holdout
        X_train, y_train, train_seasons, _ = create_training_data(
            ds, team_features, "M",
            seasons=list(range(2003, season)),
        )

        if X_train.empty:
            print(f"  No training data for M < {season}")
            continue

        ensemble = MarchMadnessEnsemble(cfg)
        ensemble.train(X_train, y_train)

        # Build all-pair predictions for this season
        # We need a dummy submission template — build from season's teams
        season_games = tourney[tourney["Season"] == season]
        if season_games.empty:
            print(f"  No tournament games for M {season}")
            continue

        # Get all team IDs from tournament games
        all_teams = sorted(set(season_games["WTeamID"].tolist() + season_games["LTeamID"].tolist()))

        # Build prediction pairs directly for tournament game IDs
        # Format: SEASON_LOWER_HIGHER
        game_ids = []
        game_labels = []  # 1 if lower-ID team won, 0 if higher-ID team won
        for _, row in season_games.iterrows():
            w = int(row["WTeamID"])
            l = int(row["LTeamID"])
            a = min(w, l)
            b = max(w, l)
            gid = f"{season}_{a}_{b}"
            label = 1.0 if w == a else 0.0  # lower-ID team won?
            game_ids.append(gid)
            game_labels.append(label)

        game_labels = np.array(game_labels)

        # Create dummy submission for these games
        dummy_sub = pd.DataFrame({"ID": game_ids})

        # Use create_prediction_pairs to get features
        X_pred, pred_template = create_prediction_pairs(
            team_features, dummy_sub, season=season,
        )

        if X_pred.empty:
            print(f"  No prediction features for M {season}")
            continue

        # Align features
        if ensemble.feature_names_:
            for col in ensemble.feature_names_:
                if col not in X_pred.columns:
                    X_pred[col] = 0.0
            X_pred = X_pred[ensemble.feature_names_]

        # Get individual predictions
        individual = ensemble.predict_individual(X_pred)
        ensemble_preds = ensemble.predict(X_pred)

        # Build lookup for labels
        label_lookup = dict(zip(game_ids, game_labels))

        # Align predictions to actual games
        pred_ids = pred_template["ID"].values
        aligned_labels = np.array([label_lookup.get(pid, np.nan) for pid in pred_ids])
        valid = ~np.isnan(aligned_labels)

        if valid.sum() == 0:
            print(f"  No matched games for M {season}")
            continue

        labels_v = aligned_labels[valid]
        n_games = int(valid.sum())
        label_mean = labels_v.mean()

        print(f"  Games matched: {n_games}")
        print(f"  Label mean: {label_mean:.3f} (fraction where lower-ID team won)")
        print(f"  Label=1 count: {int(labels_v.sum())}, Label=0 count: {int(n_games - labels_v.sum())}")
        print()

        # Header
        print(f"  {'Model':<20} {'Corr':>8} {'p-val':>10} {'Brier':>8} "
              f"{'Mean(L=1)':>10} {'Mean(L=0)':>10} {'Direction':>12}")
        print(f"  {'─' * 82}")

        results = []

        # Ensemble first
        ens_v = ensemble_preds[valid]
        corr_e, pval_e = stats.pearsonr(ens_v, labels_v)
        brier_e = float(np.mean((ens_v - labels_v) ** 2))
        mean_l1 = ens_v[labels_v == 1].mean()
        mean_l0 = ens_v[labels_v == 0].mean()
        direction = "CORRECT" if mean_l1 > mean_l0 else "*** FLIPPED ***"
        print(f"  {'ENSEMBLE':<20} {corr_e:>+8.4f} {pval_e:>10.4f} {brier_e:>8.4f} "
              f"{mean_l1:>10.4f} {mean_l0:>10.4f} {direction:>12}")

        # Per model
        for name in ensemble.MODEL_NAMES:
            if name not in individual:
                continue
            p = individual[name][valid]
            corr, pval = stats.pearsonr(p, labels_v)
            brier = float(np.mean((p - labels_v) ** 2))
            m1 = p[labels_v == 1].mean()
            m0 = p[labels_v == 0].mean()
            direction = "CORRECT" if m1 > m0 else "*** FLIPPED ***"
            results.append((name, corr, pval, brier, m1, m0, direction))

        # Sort by correlation (highest = best)
        results.sort(key=lambda x: x[1], reverse=True)
        for name, corr, pval, brier, m1, m0, direction in results:
            marker = " <<<" if "FLIPPED" in direction else ""
            print(f"  {name:<20} {corr:>+8.4f} {pval:>10.4f} {brier:>8.4f} "
                  f"{m1:>10.4f} {m0:>10.4f} {direction:>12}{marker}")

        # Also check: what's the ensemble doing differently?
        print(f"\n  Ensemble pred stats: mean={ensemble_preds[valid].mean():.4f}, "
              f"std={ensemble_preds[valid].std():.4f}, "
              f"min={ensemble_preds[valid].min():.4f}, "
              f"max={ensemble_preds[valid].max():.4f}")

        # Check if training labels have the same convention
        print(f"\n  Training data: {len(y_train)} samples, "
              f"label mean={y_train.mean():.4f} (should be ~0.5)")
        print(f"  Training seasons: {sorted(set(train_seasons))}")


if __name__ == "__main__":
    run_diagnostic()
