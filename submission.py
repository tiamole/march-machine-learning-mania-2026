"""
Submission Generator — March Machine Learning Mania 2026
=========================================================
Creates properly formatted Kaggle submission CSV files with
validation and quality checks.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from config import PipelineConfig, SUBMISSIONS_DIR, CURRENT_SEASON

logger = logging.getLogger(__name__)


def generate_submission(
    men_predictions: Optional[pd.DataFrame],
    women_predictions: Optional[pd.DataFrame],
    sample_submission: pd.DataFrame,
    cfg: PipelineConfig,
    output_name: str = "submission.csv",
) -> Path:
    """Generate a complete Kaggle submission CSV.

    Parameters
    ----------
    men_predictions : pd.DataFrame
        DataFrame with columns [ID, Pred] for men's matchups.
    women_predictions : pd.DataFrame
        DataFrame with columns [ID, Pred] for women's matchups.
    sample_submission : pd.DataFrame
        Kaggle sample submission for format validation.
    cfg : PipelineConfig
        Pipeline configuration (for clipping bounds).
    output_name : str
        Output filename.

    Returns
    -------
    Path
        Path to the generated submission file.
    """
    logger.info("Generating submission file: %s", output_name)

    # Combine men's and women's predictions
    parts = []
    if men_predictions is not None and not men_predictions.empty:
        parts.append(men_predictions[["ID", "Pred"]])
    if women_predictions is not None and not women_predictions.empty:
        parts.append(women_predictions[["ID", "Pred"]])

    if not parts:
        logger.error("No predictions provided!")
        return Path()

    submission = pd.concat(parts, ignore_index=True)

    # Ensure we have predictions for ALL IDs in the sample submission
    required_ids = set(sample_submission["ID"])
    predicted_ids = set(submission["ID"])

    missing_ids = required_ids - predicted_ids
    if missing_ids:
        logger.warning(
            "%d IDs missing from predictions; filling with 0.5 (neutral)",
            len(missing_ids)
        )
        missing_df = pd.DataFrame({
            "ID": list(missing_ids),
            "Pred": 0.5,
        })
        submission = pd.concat([submission, missing_df], ignore_index=True)

    extra_ids = predicted_ids - required_ids
    if extra_ids:
        logger.info("Removing %d extra IDs not in sample submission", len(extra_ids))
        submission = submission[submission["ID"].isin(required_ids)]

    # Clip predictions to safe range
    submission["Pred"] = np.clip(
        submission["Pred"],
        cfg.ensemble.clip_low,
        cfg.ensemble.clip_high,
    )

    # Sort to match sample submission order
    submission = submission.set_index("ID").loc[sample_submission["ID"]].reset_index()

    # Validate
    _validate_submission(submission, sample_submission)

    # Save
    output_path = SUBMISSIONS_DIR / output_name
    submission.to_csv(output_path, index=False)
    logger.info("Submission saved: %s (%d rows)", output_path, len(submission))

    return output_path


def _validate_submission(
    submission: pd.DataFrame,
    sample: pd.DataFrame,
) -> bool:
    """Validate submission format against Kaggle requirements.

    Checks:
    1. Correct columns (ID, Pred)
    2. Correct number of rows
    3. All IDs match
    4. Pred values in [0, 1]
    5. No NaN values
    6. ID format is SSSS_XXXX_YYYY
    """
    issues = []

    # Column check
    if list(submission.columns) != ["ID", "Pred"]:
        issues.append(f"Columns mismatch: {list(submission.columns)} != ['ID', 'Pred']")

    # Row count check
    if len(submission) != len(sample):
        issues.append(f"Row count mismatch: {len(submission)} != {len(sample)}")

    # ID check
    if set(submission["ID"]) != set(sample["ID"]):
        diff = set(submission["ID"]).symmetric_difference(set(sample["ID"]))
        issues.append(f"ID mismatch: {len(diff)} differing IDs")

    # Value range check
    if submission["Pred"].min() < 0 or submission["Pred"].max() > 1:
        issues.append(f"Pred out of [0,1]: min={submission['Pred'].min():.6f}, "
                      f"max={submission['Pred'].max():.6f}")

    # NaN check
    nan_count = submission["Pred"].isna().sum()
    if nan_count > 0:
        issues.append(f"{nan_count} NaN values in Pred column")

    # ID format check
    sample_id = submission["ID"].iloc[0]
    parts = sample_id.split("_")
    if len(parts) != 3:
        issues.append(f"ID format incorrect: '{sample_id}' (expected SSSS_XXXX_YYYY)")

    if issues:
        for issue in issues:
            logger.error("Validation FAILED: %s", issue)
        return False

    logger.info("Submission validation PASSED (%d rows, Pred range [%.4f, %.4f])",
                len(submission), submission["Pred"].min(), submission["Pred"].max())
    return True


def submission_summary(submission_path: Path) -> str:
    """Generate a quick summary of a submission file.

    Parameters
    ----------
    submission_path : Path
        Path to the submission CSV.

    Returns
    -------
    str
        Human-readable summary.
    """
    df = pd.read_csv(submission_path)

    # Parse season and team ranges
    parts = df["ID"].str.split("_", expand=True)
    seasons = parts[0].astype(int).unique()
    team_a_ids = parts[1].astype(int)
    team_b_ids = parts[2].astype(int)

    # Separate men's and women's
    men_mask = team_a_ids.between(1000, 1999)
    women_mask = team_a_ids.between(3000, 3999)

    lines = [
        "=" * 50,
        "  SUBMISSION SUMMARY",
        "=" * 50,
        f"  File: {submission_path.name}",
        f"  Total matchups: {len(df):,}",
        f"  Seasons: {sorted(seasons)}",
        f"  Men's matchups: {men_mask.sum():,}",
        f"  Women's matchups: {women_mask.sum():,}",
        "",
        "  Prediction Distribution:",
        f"    Mean:   {df['Pred'].mean():.4f}",
        f"    Std:    {df['Pred'].std():.4f}",
        f"    Min:    {df['Pred'].min():.4f}",
        f"    Max:    {df['Pred'].max():.4f}",
        f"    Median: {df['Pred'].median():.4f}",
        "",
        f"  Predictions near 0.5 (±0.05): {((df['Pred'] > 0.45) & (df['Pred'] < 0.55)).sum():,}",
        f"  Predictions < 0.1:  {(df['Pred'] < 0.1).sum():,}",
        f"  Predictions > 0.9:  {(df['Pred'] > 0.9).sum():,}",
        "=" * 50,
    ]

    return "\n".join(lines)
