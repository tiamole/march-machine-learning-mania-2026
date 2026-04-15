"""
Generate Stage 1 submission for Kaggle March Mania 2026.

Stage 1 requires predictions for seasons 2022-2025 (known tournament results).
Kaggle scores these against actual outcomes to produce the pre-tournament leaderboard.
"""

import sys
import time
import logging
import numpy as np
import pandas as pd

from config import PipelineConfig, DATA_DIR, OUTPUT_DIR, SUBMISSIONS_DIR, MEN_ID_MIN, MEN_ID_MAX, WOMEN_ID_MIN, WOMEN_ID_MAX
from data_loader import load_all_data
from feature_engine import build_team_features, create_prediction_pairs
from model_engine import MarchMadnessEnsemble
from submission import generate_submission, submission_summary

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s")
logger = logging.getLogger(__name__)


def main():
    cfg = PipelineConfig()
    t0 = time.time()

    logger.info("Loading data...")
    ds = load_all_data()

    logger.info("Building features...")
    men_feats = build_team_features(ds, gender="M", cfg=cfg.feature)
    women_feats = build_team_features(ds, gender="W", cfg=cfg.feature)

    # Load Stage 1 sample submission (seasons 2022-2025)
    sample_sub = pd.read_csv(DATA_DIR / "SampleSubmissionStage1.csv")
    logger.info("Stage 1 sample: %d rows, seasons 2022-2025", len(sample_sub))

    # Parse seasons from sample
    parts = sample_sub["ID"].str.split("_", expand=True)
    sample_sub["_season"] = parts[0].astype(int)
    sample_sub["_teamA"] = parts[1].astype(int)

    # We need to generate predictions per season
    men_preds_list = []
    women_preds_list = []

    for season in sorted(sample_sub["_season"].unique()):
        logger.info("--- Season %d ---", season)
        season_sub = sample_sub[sample_sub["_season"] == season][["ID", "Pred"]].copy()

        # For each season, train on all prior seasons + generate predictions
        from feature_engine import create_training_data

        # Men
        men_mask = season_sub["ID"].str.split("_").str[1].astype(int).between(MEN_ID_MIN, MEN_ID_MAX)
        men_season_sub = season_sub[men_mask].copy()

        if not men_season_sub.empty and men_feats is not None:
            logger.info("  Men: training on seasons < %d...", season)
            X_train, y_train, _, _mids = create_training_data(
                ds, men_feats, gender="M",
                seasons=list(range(2003, season)),
            )

            if not X_train.empty:
                ensemble_m = MarchMadnessEnsemble(cfg)
                ensemble_m.train(X_train, y_train)

                X_pred, template = create_prediction_pairs(men_feats, men_season_sub, season=season)

                if not X_pred.empty:
                    # Align columns
                    if ensemble_m.feature_names_:
                        for col in ensemble_m.feature_names_:
                            if col not in X_pred.columns:
                                X_pred[col] = 0.0
                        X_pred = X_pred[ensemble_m.feature_names_]

                    template["Pred"] = ensemble_m.predict(X_pred)
                    men_preds_list.append(template)
                    logger.info("  Men %d: %d matchups, mean=%.4f",
                                season, len(template), template["Pred"].mean())

        # Women
        women_mask = season_sub["ID"].str.split("_").str[1].astype(int).between(WOMEN_ID_MIN, WOMEN_ID_MAX)
        women_season_sub = season_sub[women_mask].copy()

        if not women_season_sub.empty and women_feats is not None:
            logger.info("  Women: training on seasons < %d...", season)
            X_train_w, y_train_w, _, _mids = create_training_data(
                ds, women_feats, gender="W",
                seasons=list(range(2010, season)),
            )

            if not X_train_w.empty:
                ensemble_w = MarchMadnessEnsemble(cfg)
                ensemble_w.train(X_train_w, y_train_w)

                X_pred_w, template_w = create_prediction_pairs(women_feats, women_season_sub, season=season)

                if not X_pred_w.empty:
                    if ensemble_w.feature_names_:
                        for col in ensemble_w.feature_names_:
                            if col not in X_pred_w.columns:
                                X_pred_w[col] = 0.0
                        X_pred_w = X_pred_w[ensemble_w.feature_names_]

                    template_w["Pred"] = ensemble_w.predict(X_pred_w)
                    women_preds_list.append(template_w)
                    logger.info("  Women %d: %d matchups, mean=%.4f",
                                season, len(template_w), template_w["Pred"].mean())

    # Combine all predictions
    all_men = pd.concat(men_preds_list, ignore_index=True) if men_preds_list else None
    all_women = pd.concat(women_preds_list, ignore_index=True) if women_preds_list else None

    # Clean the sample_sub back to original format
    sample_clean = sample_sub[["ID", "Pred"]].copy()

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_name = f"submission_stage1_{timestamp}.csv"

    sub_path = generate_submission(all_men, all_women, sample_clean, cfg, output_name=output_name)

    if sub_path and sub_path.exists():
        summary = submission_summary(sub_path)
        logger.info("\n%s", summary)

        # Also save as latest
        import shutil
        latest = SUBMISSIONS_DIR / "submission_stage1_latest.csv"
        shutil.copy2(sub_path, latest)
        logger.info("Stage 1 submission ready: %s", latest)

    elapsed = time.time() - t0
    logger.info("Done in %.1f seconds", elapsed)


if __name__ == "__main__":
    main()
