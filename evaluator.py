"""
Evaluator — March Machine Learning Mania 2026
===============================================
Validation framework with temporal cross-validation, Brier score
decomposition, calibration analysis, and diagnostic reporting.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, accuracy_score

from config import PipelineConfig, ValidationConfig

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Brier Score & Decomposition
# ═══════════════════════════════════════════════════════════════════════════════

def compute_brier_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute the Brier score (MSE for probabilistic predictions).

    Brier = (1/N) * Σ(p_i - o_i)²

    Lower is better. Perfect = 0.0.
    """
    return float(np.mean((y_pred - y_true) ** 2))


def brier_decomposition(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, float]:
    """Decompose Brier score into reliability, resolution, and uncertainty.

    Brier = Reliability - Resolution + Uncertainty

    - Reliability (calibration): lower is better — measures how well
      predicted probabilities match observed frequencies.
    - Resolution: higher is better — measures how far bin-level frequencies
      differ from the overall base rate.
    - Uncertainty: constant given the data — the variance of the outcomes.

    Parameters
    ----------
    y_true : array-like of {0, 1}
    y_pred : array-like of floats in [0, 1]
    n_bins : int
        Number of bins for grouping predictions.

    Returns
    -------
    dict with keys: brier, reliability, resolution, uncertainty
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    N = len(y_true)

    # Overall base rate
    base_rate = np.mean(y_true)
    uncertainty = base_rate * (1 - base_rate)

    # Bin predictions
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(y_pred, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    reliability = 0.0
    resolution = 0.0

    for k in range(n_bins):
        mask = bin_indices == k
        n_k = mask.sum()
        if n_k == 0:
            continue
        bin_mean_pred = y_pred[mask].mean()
        bin_mean_true = y_true[mask].mean()

        reliability += n_k * (bin_mean_pred - bin_mean_true) ** 2
        resolution += n_k * (bin_mean_true - base_rate) ** 2

    reliability /= N
    resolution /= N

    brier = compute_brier_score(y_true, y_pred)

    return {
        "brier": brier,
        "reliability": reliability,
        "resolution": resolution,
        "uncertainty": uncertainty,
        "calibration_error": reliability,  # alias
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Temporal Cross-Validation
# ═══════════════════════════════════════════════════════════════════════════════

def temporal_cross_validation(
    X: pd.DataFrame,
    y: pd.Series,
    seasons: pd.Series,
    train_fn,
    predict_fn,
    val_config: ValidationConfig,
    cfg: PipelineConfig,
) -> Dict[str, object]:
    """Perform temporal (expanding window) cross-validation.

    For each validation season, trains on all prior seasons and evaluates
    on the validation season. This prevents temporal data leakage.

    Parameters
    ----------
    X : pd.DataFrame
        Complete feature matrix.
    y : pd.Series
        Complete label vector.
    seasons : pd.Series
        Season for each sample (aligned with X, y).
    train_fn : callable
        Function(X_train, y_train, cfg) -> model
    predict_fn : callable
        Function(model, X_val) -> predictions
    val_config : ValidationConfig
        Validation settings.
    cfg : PipelineConfig
        Pipeline configuration.

    Returns
    -------
    dict with keys:
        fold_results : list of per-fold metric dicts
        overall_brier : float
        all_preds : np.ndarray
        all_trues : np.ndarray
    """
    fold_results = []
    all_preds = []
    all_trues = []

    for val_season in val_config.val_seasons:
        train_mask = seasons < val_season
        val_mask = seasons == val_season

        if train_mask.sum() < 100 or val_mask.sum() < 10:
            logger.debug("Skipping season %d: insufficient data (train=%d, val=%d)",
                         val_season, train_mask.sum(), val_mask.sum())
            continue

        X_train = X[train_mask].reset_index(drop=True)
        y_train = y[train_mask].reset_index(drop=True)
        X_val = X[val_mask].reset_index(drop=True)
        y_val = y[val_mask].reset_index(drop=True)

        # Train and predict
        model = train_fn(X_train, y_train, cfg)
        preds = predict_fn(model, X_val)

        # Metrics
        brier = compute_brier_score(y_val.values, preds)
        decomp = brier_decomposition(y_val.values, preds)
        acc = accuracy_score(y_val, (preds >= 0.5).astype(int))

        fold_result = {
            "season": val_season,
            "n_train": len(X_train),
            "n_val": len(X_val),
            "brier": brier,
            "accuracy": acc,
            "log_loss": log_loss(y_val, np.clip(preds, 1e-7, 1 - 1e-7)),
            **decomp,
        }
        fold_results.append(fold_result)
        all_preds.extend(preds.tolist())
        all_trues.extend(y_val.tolist())

        logger.info(
            "  Fold %d: Brier=%.6f  Acc=%.4f  Calib=%.6f  (train=%d, val=%d)",
            val_season, brier, acc, decomp["reliability"],
            len(X_train), len(X_val)
        )

    # Overall metrics
    all_preds = np.array(all_preds)
    all_trues = np.array(all_trues)
    overall_brier = compute_brier_score(all_trues, all_preds) if len(all_preds) > 0 else float("nan")

    logger.info("Overall CV Brier Score: %.6f", overall_brier)

    return {
        "fold_results": fold_results,
        "overall_brier": overall_brier,
        "all_preds": all_preds,
        "all_trues": all_trues,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Reporting
# ═══════════════════════════════════════════════════════════════════════════════

def generate_validation_report(cv_results: Dict, gender: str = "M") -> str:
    """Generate a human-readable validation report.

    Parameters
    ----------
    cv_results : dict
        Output from temporal_cross_validation().
    gender : str
        'M' or 'W' for report labeling.

    Returns
    -------
    str
        Formatted report string.
    """
    lines = []
    lines.append("=" * 70)
    lines.append(f"  VALIDATION REPORT — {'MEN' if gender == 'M' else 'WOMEN'}'S TOURNAMENT")
    lines.append("=" * 70)
    lines.append("")

    if not cv_results["fold_results"]:
        lines.append("  No validation folds completed.")
        return "\n".join(lines)

    # Per-fold table
    lines.append(f"  {'Season':>8}  {'Brier':>10}  {'Accuracy':>10}  {'LogLoss':>10}"
                 f"  {'Calib.Err':>10}  {'N_val':>8}")
    lines.append("  " + "-" * 66)

    for fold in cv_results["fold_results"]:
        lines.append(
            f"  {fold['season']:>8d}  {fold['brier']:>10.6f}  {fold['accuracy']:>10.4f}"
            f"  {fold['log_loss']:>10.6f}  {fold['reliability']:>10.6f}"
            f"  {fold['n_val']:>8d}"
        )

    lines.append("  " + "-" * 66)
    lines.append(f"  {'OVERALL':>8}  {cv_results['overall_brier']:>10.6f}")
    lines.append("")

    # Summary statistics
    briers = [f["brier"] for f in cv_results["fold_results"]]
    lines.append(f"  Mean Brier:   {np.mean(briers):.6f}")
    lines.append(f"  Std Brier:    {np.std(briers):.6f}")
    lines.append(f"  Best Fold:    {min(briers):.6f}")
    lines.append(f"  Worst Fold:   {max(briers):.6f}")
    lines.append("")
    lines.append("=" * 70)

    return "\n".join(lines)


def calibration_table(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Create a calibration table showing predicted vs. actual frequencies.

    Parameters
    ----------
    y_true : array of {0, 1}
    y_pred : array of floats in [0, 1]
    n_bins : int

    Returns
    -------
    pd.DataFrame with columns: bin_center, mean_predicted, mean_observed, count
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(y_pred, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    rows = []
    for k in range(n_bins):
        mask = bin_indices == k
        n_k = mask.sum()
        if n_k == 0:
            continue
        rows.append({
            "bin_center": (bin_edges[k] + bin_edges[k + 1]) / 2,
            "mean_predicted": y_pred[mask].mean(),
            "mean_observed": y_true[mask].mean(),
            "count": n_k,
        })

    return pd.DataFrame(rows)
