"""
PROMETHEUS Stage 1 — v2.28b F2-Only (Away/Neutral + Shrinkage k=5)
================================================================================
v2.27 ablation results:
  B0 = 0.1654 (v2.25 baseline — no bug confirmed)
  F1 = 0.1659 (recency — hurts, rejected)
  F2 = 0.1653 (away/neutral + shrinkage — ONLY improver, Δ=-0.0001)
  F3 = 0.1657 (SOS-adjusted — hurts, rejected)

v2.28 tested gender-conditional k (k_M=5, k_W=8) → E5=0.1655 (hurt).
Reverted to uniform k=5 (matching v2.27 F2 ablation = 0.1653).

v2.28b: Two surgical shrinkage-correctness fixes (no new features/hyperparams):
  (1) Off/Def baselines now possession-weighted (100*Σpts/Σposs) to match
      AN aggregation. Previously used mean(OffRtg_g) — a per-game mean mismatch.
  (2) NetRtg_AN derived as OffRtg_AN − DefRtg_AN post-shrinkage to preserve
      identity. Previously shrunk independently, breaking Off − Def = Net.

Final recipe:
  - 8 AN features: Games_AN, WinPct_AN, Margin_AN, OffRtg_AN, DefRtg_AN,
    NetRtg_AN, eFGPct_AN, OppeFGPct_AN
  - Uniform shrinkage: β = n/(n+k), k=5
  - E5 inverse confidence gate γ=1.0, clip=[0.025, 0.975]
  - ML-uncalibrated backbone, beta calibrator

Best E5: 0.1653 (v2.27 F2 k=5). v2.25 baseline: 0.1654.

Author  : Taiwo Feyijimi
Date    : March 2026
Version : 2.28 (F2-Only, uniform k=5 — LOCKED)
"""

import logging
import time
import shutil
import json
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import logit as sp_logit, expit as sp_expit

from config import (
    PipelineConfig, RANDOM_SEED, CURRENT_SEASON,
    DATA_DIR, SUBMISSIONS_DIR, OUTPUT_DIR,
    MEN_ID_MIN, MEN_ID_MAX, WOMEN_ID_MIN, WOMEN_ID_MAX,
)
from data_loader import DataStore, load_all_data
from feature_engine import (
    build_team_features, create_training_data, create_prediction_pairs,
)
from sklearn.model_selection import train_test_split
from model_engine import MarchMadnessEnsemble
# v2.19: NN (TAN) eliminated entirely — no imports needed
from gnn_data_engine import (
    build_season_graphs, create_gnn_training_data, create_gnn_prediction_data,
)
from gnn_data_engine import PYG_AVAILABLE as GNN_DATA_AVAILABLE
from gnn_model import GINEConfig, GINETrainer, FallbackGNN, PYG_AVAILABLE
from agent_observer import ACOConfig, AdversarialCoachObserver
from submission import generate_submission, submission_summary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


class PrometheusS1Config:
    """Configuration for Stage 1 predictions."""
    # Seasons to predict (Stage 1)
    stage1_seasons: List[int] = [2022, 2023, 2024, 2025]

    # v2.12: Fixed weights are now FALLBACK only.
    # Primary fusion uses gender-specific expanding-window stackers trained
    # on OOF tournament data (see build_expanding_stacker).
    # These weights only activate if the stacker is unavailable.
    ml_weight: float = 0.45
    nn_weight: float = 0.10
    gnn_weight: float = 0.20
    aco_weight: float = 0.25

    # Fallback weights when pipelines inactive
    ml_weight_no_nn: float = 0.55
    gnn_weight_no_nn: float = 0.20
    aco_weight_no_nn: float = 0.25

    ml_weight_no_gnn: float = 0.40
    nn_weight_no_gnn: float = 0.30
    aco_weight_no_gnn: float = 0.30

    ml_weight_fallback: float = 0.60
    aco_weight_fallback: float = 0.40

    # v2.12: Mild safety clip after stacker (not aggressive tuning)
    clip_low: float = 0.01
    clip_high: float = 0.99

    # v2.12: Expanding-window stacker settings
    stacker_alpha: float = 2.0   # regularization (C=0.5)
    stacker_min_samples: int = 50  # minimum OOF samples to train stacker

    # v2.25: α-blending settings
    # E1 settings (v2.21b reproduction — proven best at 0.1658)
    e1_bin_min_games: int = 8
    e1_alpha_grid: List[float] = [
        0.0, 0.05, 0.10, 0.15, 0.20, 0.25,
        0.30, 0.35, 0.40, 0.45, 0.50,
    ]

    # E5 settings: E1 + power gate γ=1.0, clip=[0.2, 1.0] (v2.24 champion, FIXED)
    # g(p) = clip((1 − |p − 0.5| / 0.5)^1.0, 0.2, 1.0)
    e5_inv_gate_clip_low: float = 0.20   # floor: even confident preds get 20% correction
    e5_inv_gate_clip_high: float = 1.0   # ceiling: tossups get full correction

    # E7 settings: Power gate g(u) = (1−u)^γ, γ grid-searched per season
    # γ < 1: more correction at moderate confidence (less damping at extremes)
    # γ > 1: corrections concentrated near p≈0.5 (steep dropoff)
    e7_gamma_grid: List[float] = [0.5, 0.75, 1.0, 1.5, 2.0]

    # E10 settings: Gender-specific power gate (separate γ per gender)
    # Women benefit more from E5 (0.1420 vs 0.1427) → try wider γ_w range
    e10_gamma_m_grid: List[float] = [0.5, 1.0, 1.5]
    e10_gamma_w_grid: List[float] = [0.5, 1.0, 1.5, 2.0]

    # Legacy alias for backward compat in code
    bin_min_games: int = 8


def fuse_predictions(
    ml_preds: np.ndarray,
    nn_preds: np.ndarray,
    gnn_preds: np.ndarray,
    aco_preds: np.ndarray,
    confidences: np.ndarray,
    cfg: PrometheusS1Config,
) -> np.ndarray:
    """Four-pipeline weighted fusion with ACO confidence adjustment."""
    # Sanitize NaN
    nn_preds = np.where(np.isfinite(nn_preds), nn_preds, 0.5)
    gnn_preds = np.where(np.isfinite(gnn_preds), gnn_preds, 0.5)
    aco_preds = np.where(np.isfinite(aco_preds), aco_preds, ml_preds)

    nn_active = np.var(nn_preds) > 0.001
    gnn_active = np.var(gnn_preds) > 0.001

    if nn_active and gnn_active:
        w_ml, w_nn, w_gnn, w_aco = cfg.ml_weight, cfg.nn_weight, cfg.gnn_weight, cfg.aco_weight
    elif nn_active and not gnn_active:
        w_ml, w_nn, w_gnn, w_aco = cfg.ml_weight_no_gnn, cfg.nn_weight_no_gnn, 0.0, cfg.aco_weight_no_gnn
    elif gnn_active and not nn_active:
        w_ml, w_nn, w_gnn, w_aco = cfg.ml_weight_no_nn, 0.0, cfg.gnn_weight_no_nn, cfg.aco_weight_no_nn
    else:
        w_ml, w_nn, w_gnn, w_aco = cfg.ml_weight_fallback, 0.0, 0.0, cfg.aco_weight_fallback

    # Confidence-adjusted ACO
    adj_w_aco = w_aco * confidences
    base_total = w_ml + w_nn + w_gnn + 1e-8
    adj_w_ml = w_ml + (w_aco - adj_w_aco) * (w_ml / base_total)
    adj_w_nn = w_nn + (w_aco - adj_w_aco) * (w_nn / base_total)
    adj_w_gnn = w_gnn + (w_aco - adj_w_aco) * (w_gnn / base_total)

    total = adj_w_ml + adj_w_nn + adj_w_gnn + adj_w_aco
    adj_w_ml /= total
    adj_w_nn /= total
    adj_w_gnn /= total
    adj_w_aco /= total

    fused = (adj_w_ml * ml_preds + adj_w_nn * nn_preds
             + adj_w_gnn * gnn_preds + adj_w_aco * aco_preds)

    return np.clip(fused, cfg.clip_low, cfg.clip_high)


# ═══════════════════════════════════════════════════════════════════════════════
# Archetype Binning
# ═══════════════════════════════════════════════════════════════════════════════

def compute_seed_diff_bin(seed_diff: float) -> str:
    """Assign a seed_diff to an archetype bin."""
    abs_diff = abs(seed_diff)
    if abs_diff <= 1:
        return "close_0-1"
    elif abs_diff <= 3:
        return "mid_2-3"
    elif abs_diff <= 5:
        return "mid_4-5"
    elif abs_diff <= 7:
        return "sep_6-7"
    elif abs_diff <= 10:
        return "far_8-10"
    else:
        return "blowout_11+"


def compute_confidence_bin(ml_pred: float) -> str:
    """Assign an ML prediction to a confidence bin."""
    p = ml_pred
    if 0.40 <= p <= 0.60:
        return "tossup"
    elif 0.30 <= p < 0.40 or 0.60 < p <= 0.70:
        return "lean"
    elif 0.20 <= p < 0.30 or 0.70 < p <= 0.80:
        return "confident"
    else:
        return "heavy_fav"


def apply_seed_shrinkage(
    seed_preds: np.ndarray,
    gamma: float = 0.10,
) -> np.ndarray:
    """Apply shrunken empirical seed prior: p_seed = (1-γ)·p_empirical + γ·0.5.

    Kept for potential future use. Not used in v2.25 mainline.
    """
    return (1.0 - gamma) * seed_preds + gamma * 0.5


# ═══════════════════════════════════════════════════════════════════════════════
# v2.25: Power Gate Family
# ═══════════════════════════════════════════════════════════════════════════════

def power_gate(
    p: float,
    gamma: float = 1.0,
    clip_low: float = 0.0,
    clip_high: float = 1.0,
) -> float:
    """Power gate: g(p) = clip((1 − |p − 0.5| / 0.5)^γ, clip_low, clip_high).

    Let u = |p − 0.5| / 0.5 ∈ [0, 1].  g(u) = (1 − u)^γ.

    γ = 1.0 : linear (same shape as v2.24 E5)
    γ < 1.0 : more correction at moderate confidence (slower dropoff)
    γ > 1.0 : corrections concentrated near p ≈ 0.5 (steeper dropoff)

    E5 reference: γ=1.0, clip_low=0.2, clip_high=1.0
    E7/E10: γ fitted, clip_low=0.0, clip_high=1.0
    """
    u = abs(p - 0.5) / 0.5
    base = max(1.0 - u, 0.0)
    raw = base ** gamma
    return min(max(raw, clip_low), clip_high)


def power_gate_array(
    preds: np.ndarray,
    gamma: float = 1.0,
    clip_low: float = 0.0,
    clip_high: float = 1.0,
) -> np.ndarray:
    """Vectorized power gate for an array of predictions."""
    u = np.abs(preds - 0.5) / 0.5
    base = np.maximum(1.0 - u, 0.0)
    raw = np.power(base, gamma)
    return np.clip(raw, clip_low, clip_high)


# ═══════════════════════════════════════════════════════════════════════════════
# v2.25: Fit Power Gate γ on Prior Records
# ═══════════════════════════════════════════════════════════════════════════════

def fit_gate_gamma(
    game_records: List[Dict],
    gender: Optional[str],
    alpha_table: Dict,
    gamma_grid: List[float],
    clip_low: float = 0.01,
    clip_high: float = 0.99,
) -> Dict[str, float]:
    """Fit best power gate γ on prior tournament games.

    For each γ candidate, applies the E1 α-table with power gate g(u)=(1-u)^γ
    (no clip floor) to the game records and measures mean Brier score.
    Picks the γ that minimizes Brier. Must beat E1 (no gate) to activate.

    Parameters
    ----------
    game_records : per-game dicts with pred_a, pred_c, pred_seed, label, etc.
    gender : 'M' or 'W' to filter, or None to pool both genders
    alpha_table : E1 α-table {(gender, bin): {...}}
    gamma_grid : list of γ candidates
    clip_low, clip_high : prediction clip bounds

    Returns
    -------
    dict with 'gamma', 'brier_e1', 'brier_best', 'improvement', 'n_games'
    """
    if gender is not None:
        recs = [r for r in game_records if r["gender"] == gender]
    else:
        recs = list(game_records)

    if len(recs) < 20 or alpha_table is None:
        return {
            "gamma": 1.0,
            "brier_e1": float("nan"),
            "brier_best": float("nan"),
            "improvement": 0.0,
            "n_games": len(recs),
        }

    # Compute E1 (no gate) Brier as baseline
    e1_preds = []
    for rec in recs:
        key = (rec["gender"], rec["seed_diff_bin"])
        pred = rec["pred_a"]
        if key in alpha_table and alpha_table[key]["active"]:
            alpha_val = alpha_table[key]["alpha"]
            aux = alpha_table[key]["best_aux"]
            aux_pred = rec["pred_c"] if aux == "C" else rec["pred_seed"]
            pred = pred + alpha_val * (aux_pred - pred)
        e1_preds.append(min(max(pred, clip_low), clip_high))

    labels = np.array([r["label"] for r in recs])
    e1_arr = np.array(e1_preds)
    brier_e1 = float(np.mean((e1_arr - labels) ** 2))

    best_gamma = 1.0
    best_brier = brier_e1  # must beat E1 to activate

    for gamma in gamma_grid:
        gated_preds = []
        for rec in recs:
            key = (rec["gender"], rec["seed_diff_bin"])
            pred = rec["pred_a"]
            if key in alpha_table and alpha_table[key]["active"]:
                alpha_val = alpha_table[key]["alpha"]
                aux = alpha_table[key]["best_aux"]
                aux_pred = rec["pred_c"] if aux == "C" else rec["pred_seed"]
                g = power_gate(rec["pred_a"], gamma=gamma,
                              clip_low=0.0, clip_high=1.0)
                pred = pred + alpha_val * g * (aux_pred - pred)
            gated_preds.append(min(max(pred, clip_low), clip_high))

        gated_arr = np.array(gated_preds)
        brier_g = float(np.mean((gated_arr - labels) ** 2))
        if brier_g < best_brier:
            best_brier = brier_g
            best_gamma = gamma

    return {
        "gamma": float(best_gamma),
        "brier_e1": float(brier_e1),
        "brier_best": float(best_brier),
        "improvement": float(brier_e1 - best_brier),
        "n_games": len(recs),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# v2.25: α-Blending Table (E1 mode only — no penalty, no conf bins)
# ═══════════════════════════════════════════════════════════════════════════════

def build_alpha_table(
    game_records: List[Dict],
    cfg: PrometheusS1Config,
    alpha_grid: Optional[List[float]] = None,
    bin_min_games: Optional[int] = None,
) -> Dict[tuple, Dict]:
    """Build per-bin optimal α-blending table.

    v2.24: Simplified — single mode (E1-style). No penalties, no conf bins.
    Key = (gender, seed_diff_bin).

    For each bin, grid-searches α for blending A' toward:
      - C (PROM-noNN)
      - seed_baseline
    Picks the (aux, α) that minimizes raw Brier score.
    Only activates if it strictly improves over α=0 (pure A').

    Parameters
    ----------
    game_records : list of per-game dicts with pred_a, pred_c, pred_seed, label, etc.
    cfg : PrometheusS1Config
    alpha_grid : override grid (default: cfg.e1_alpha_grid)
    bin_min_games : override min games (default: cfg.e1_bin_min_games)

    Returns
    -------
    dict: {(gender, bin): {"active": bool, "alpha": float, "best_aux": str, ...}}
    """
    if alpha_grid is None:
        alpha_grid = cfg.e1_alpha_grid
    if bin_min_games is None:
        bin_min_games = cfg.e1_bin_min_games

    bins = defaultdict(lambda: {"preds_a": [], "preds_c": [], "preds_seed": [], "labels": [], "gender": None})

    for rec in game_records:
        key = (rec["gender"], rec["seed_diff_bin"])
        bins[key]["preds_a"].append(rec["pred_a"])
        bins[key]["preds_c"].append(rec["pred_c"])
        bins[key]["preds_seed"].append(rec["pred_seed"])
        bins[key]["labels"].append(rec["label"])
        bins[key]["gender"] = rec["gender"]

    alpha_table = {}
    for key, data in bins.items():
        n = len(data["labels"])
        pa = np.array(data["preds_a"])
        pc = np.array(data["preds_c"])
        ps = np.array(data["preds_seed"])
        labels = np.array(data["labels"])

        brier_base = float(np.mean((pa - labels) ** 2))

        if n < bin_min_games:
            alpha_table[key] = {
                "active": False,
                "alpha": 0.0,
                "best_aux": "none",
                "n_games": n,
                "brier_base": brier_base,
                "brier_blended": brier_base,
                "improvement": 0.0,
            }
            continue

        best_brier = brier_base
        best_alpha = 0.0
        best_aux = "none"

        for aux_name, aux_preds in [("C", pc), ("seed", ps)]:
            for alpha_val in alpha_grid:
                if alpha_val == 0.0:
                    continue
                blended = pa + alpha_val * (aux_preds - pa)
                blended = np.clip(blended, cfg.clip_low, cfg.clip_high)
                brier = float(np.mean((blended - labels) ** 2))
                if brier < best_brier:
                    best_brier = brier
                    best_alpha = alpha_val
                    best_aux = aux_name

        alpha_table[key] = {
            "active": best_alpha > 0,
            "alpha": float(best_alpha),
            "best_aux": best_aux,
            "n_games": n,
            "brier_base": float(brier_base),
            "brier_blended": float(best_brier),
            "improvement": float(brier_base - best_brier),
        }

    return alpha_table


def apply_alpha_blending(
    ml_preds: np.ndarray,
    vc_preds: np.ndarray,
    seed_preds: np.ndarray,
    seed_diffs: np.ndarray,
    gender: str,
    alpha_table: Dict,
    cfg: PrometheusS1Config,
    gate_gamma: Optional[float] = None,
    gate_clip_low: float = 0.0,
    gate_clip_high: float = 1.0,
) -> np.ndarray:
    """Apply bin-wise α-blending residual correction.

    Standard (E1, gate_gamma=None):
      p_new = p_ML + α · (p_aux − p_ML)

    With gate_gamma set (E5/E7/E10):
      p_new = p_ML + α · g(p_ML) · (p_aux − p_ML)
      where g(p) = clip((1 − |p − 0.5| / 0.5)^γ, gate_clip_low, gate_clip_high)
      Only applied in bins where E1 already activates.

    v2.25: Generalized power gate replaces boolean inverse_gate.
    """
    result = ml_preds.copy()
    n_blended = 0

    for i in range(len(ml_preds)):
        sd_bin = compute_seed_diff_bin(seed_diffs[i])
        key = (gender, sd_bin)
        if key in alpha_table and alpha_table[key]["active"]:
            alpha_val = alpha_table[key]["alpha"]
            aux = alpha_table[key]["best_aux"]
            if aux == "C":
                aux_pred = vc_preds[i]
            else:  # seed
                aux_pred = seed_preds[i]

            if gate_gamma is not None:
                g = power_gate(
                    ml_preds[i],
                    gamma=gate_gamma,
                    clip_low=gate_clip_low,
                    clip_high=gate_clip_high,
                )
                result[i] = ml_preds[i] + alpha_val * g * (aux_pred - ml_preds[i])
            else:
                result[i] = ml_preds[i] + alpha_val * (aux_pred - ml_preds[i])
            n_blended += 1

    result = np.clip(result, cfg.clip_low, cfg.clip_high)

    gate_label = f" (γ={gate_gamma:.2f})" if gate_gamma is not None else ""
    if n_blended > 0:
        logger.info("    α-blending%s applied: %d/%d matchups (%.1f%%)",
                    gate_label, n_blended, len(ml_preds), 100 * n_blended / len(ml_preds))
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# v2.21: Pooled Expanding-Window Temperature Scaling
# ═══════════════════════════════════════════════════════════════════════════════

def fit_pooled_temperature(
    game_records: List[Dict],
    gender: str,
    min_games: int = 60,
) -> Optional[float]:
    """Fit temperature from pooled prior tournament game records.

    Uses all tournament games from prior seasons to learn a stable
    temperature mapping. Returns T or None if insufficient data.
    Searches T ∈ [0.80, 1.20] in steps of 0.01.
    """
    recs = [r for r in game_records if r["gender"] == gender]
    if len(recs) < min_games:
        return None

    preds = np.array([r["pred_a"] for r in recs])
    labels = np.array([r["label"] for r in recs])

    preds_clip = np.clip(preds, 0.001, 0.999)
    logits = sp_logit(preds_clip)

    best_T = 1.0
    best_brier = float(np.mean((preds - labels) ** 2))

    for T_cand in np.arange(0.80, 1.21, 0.01):
        cal_preds = sp_expit(logits / T_cand)
        brier = float(np.mean((cal_preds - labels) ** 2))
        if brier < best_brier:
            best_brier = brier
            best_T = float(T_cand)

    if abs(best_T - 1.0) < 0.005:
        return None  # No meaningful temperature shift found

    return best_T


def apply_pooled_temperature(
    preds: np.ndarray,
    T: float,
    clip_low: float = 0.01,
    clip_high: float = 0.99,
) -> np.ndarray:
    """Apply temperature scaling to predictions."""
    preds_clip = np.clip(preds, 0.001, 0.999)
    logits = sp_logit(preds_clip)
    cal_preds = sp_expit(logits / T)
    return np.clip(cal_preds, clip_low, clip_high)


# ═══════════════════════════════════════════════════════════════════════════════
# Paired Bootstrap Confidence Intervals
# ═══════════════════════════════════════════════════════════════════════════════

def paired_bootstrap_ci(
    sq_errors_a: np.ndarray,
    sq_errors_b: np.ndarray,
    n_bootstrap: int = 10000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap CI for Brier score difference (B - A).

    Negative mean_delta = B is better.
    """
    rng = np.random.RandomState(seed)
    n = len(sq_errors_a)
    diff = sq_errors_b - sq_errors_a

    boot_deltas = np.zeros(n_bootstrap)
    for b in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        boot_deltas[b] = diff[idx].mean()

    alpha_ci = 1 - ci_level
    ci_low = float(np.percentile(boot_deltas, 100 * alpha_ci / 2))
    ci_high = float(np.percentile(boot_deltas, 100 * (1 - alpha_ci / 2)))
    mean_delta = float(diff.mean())

    if mean_delta > 0:
        p_value = float(np.mean(boot_deltas <= 0)) * 2
    else:
        p_value = float(np.mean(boot_deltas >= 0)) * 2
    p_value = min(p_value, 1.0)

    return {
        "mean_delta": mean_delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
        "n_games": n,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# v2.12: Expanding-Window Gender-Specific Stackers
# ═══════════════════════════════════════════════════════════════════════════════

def load_oof_artifact(models_dir: Path) -> Optional[Dict]:
    """Load OOF tournament data artifact saved by the orchestrator."""
    import pickle
    oof_path = models_dir / "oof_tournament_data.pkl"
    if not oof_path.exists():
        logger.warning("OOF artifact not found at %s — falling back to fixed weights", oof_path)
        return None

    with open(oof_path, "rb") as f:
        artifact = pickle.load(f)

    n_folds = len(artifact.get("folds", []))
    total_samples = sum(f.get("n_samples", len(f["labels"])) for f in artifact.get("folds", []))
    logger.info("v2.12: Loaded OOF artifact: %d folds, %d total samples", n_folds, total_samples)
    return artifact


def build_expanding_stacker(
    oof_artifact: Dict,
    gender: str,
    max_season: int,
    cfg: PrometheusS1Config,
    exclude_nn: bool = False,
):
    """Build a gender-specific stacker using OOF data from seasons < max_season.

    v2.12: Expanding-window approach — strictly no leakage.
    The stacker is trained only on tournament OOF from earlier seasons.

    v2.19: When exclude_nn=True, replaces NN predictions with 0.5 in OOF
    so the stacker learns to operate without NN signal.

    Parameters
    ----------
    oof_artifact : dict with "folds" key
    gender : 'M' or 'W'
    max_season : predict for this season; train stacker on < max_season
    cfg : PrometheusS1Config
    exclude_nn : bool — if True, zero out NN predictions (set to 0.5)

    Returns
    -------
    Fitted LogitMetaLearner or None if insufficient data.
    """
    from prometheus_orchestrator import LogitMetaLearner

    folds = [f for f in oof_artifact["folds"]
             if f["gender"] == gender and f["val_season"] < max_season]

    if not folds:
        logger.info("  v2.19 %s <=%d: no OOF folds available — using fixed weights", gender, max_season - 1)
        return None

    ml = np.concatenate([f["ml_preds"] for f in folds])
    nn = np.concatenate([f["nn_preds"] for f in folds])
    gnn = np.concatenate([f["gnn_preds"] for f in folds])
    aco = np.concatenate([f["aco_preds"] for f in folds])
    labels = np.concatenate([f["labels"] for f in folds])
    seeds = np.concatenate([f["seed_diffs"] for f in folds])

    # v2.19: Replace NN predictions with 0.5 so stacker ignores NN
    if exclude_nn:
        nn = np.full_like(nn, 0.5)
        logger.info("  v2.19 %s <=%d: NN predictions replaced with 0.5 (exclude_nn=True)",
                    gender, max_season - 1)

    n_samples = len(labels)
    n_folds = len(folds)

    if n_samples < cfg.stacker_min_samples:
        logger.info("  v2.19 %s <=%d: only %d samples (%d folds) — below threshold %d, using fixed weights",
                     gender, max_season - 1, n_samples, n_folds, cfg.stacker_min_samples)
        return None

    stacker = LogitMetaLearner(
        alpha=cfg.stacker_alpha,
        clip_low=cfg.clip_low,
        clip_high=cfg.clip_high,
    )
    brier = stacker.fit(ml, nn, gnn, aco, labels, seed_diffs=seeds)

    # Diagnostic: check stacker Brier on training data
    preds = stacker.predict(ml, nn, gnn, aco, seed_diffs=seeds)
    train_brier = float(np.mean((preds - labels) ** 2))

    nn_label = "noNN" if exclude_nn else "full"
    logger.info("  v2.19 %s stacker-%s (<=%d): %d samples from %d folds, train Brier=%.4f",
                gender, nn_label, max_season - 1, n_samples, n_folds, train_brier)

    return stacker


def extract_seed_diffs_for_pairs(
    matchup_ids: np.ndarray,
    ds: 'DataStore',
    gender: str,
    season: int,
) -> np.ndarray:
    """Extract seed_diff archetype feature for all-pair predictions.

    v2.12: For tournament-seeded teams, seed_diff = seed_A - seed_B.
    For unseeded teams, defaults to 8.5 (middle of 1-16 range).
    """
    from data_loader import parse_seed as _parse_seed

    seeds_df = ds.m_tourney_seeds if gender == "M" else ds.w_tourney_seeds
    if seeds_df is None or seeds_df.empty:
        return np.zeros(len(matchup_ids), dtype=np.float32)

    # Build team_id → seed_num lookup for this season
    season_seeds = seeds_df[seeds_df["Season"] == season]
    seed_lookup = {}
    for _, row in season_seeds.iterrows():
        seed_lookup[int(row["TeamID"])] = _parse_seed(row["Seed"])

    diffs = np.zeros(len(matchup_ids), dtype=np.float32)
    for i, mid in enumerate(matchup_ids):
        parts = mid.split("_")
        team_a, team_b = int(parts[1]), int(parts[2])
        seed_a = seed_lookup.get(team_a, 8.5)
        seed_b = seed_lookup.get(team_b, 8.5)
        diffs[i] = seed_a - seed_b

    return diffs


def extract_seeds_for_pairs(
    matchup_ids: np.ndarray,
    ds: 'DataStore',
    gender: str,
    season: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract individual seeds (A and B) for all matchup pairs."""
    from data_loader import parse_seed as _parse_seed

    seeds_df = ds.m_tourney_seeds if gender == "M" else ds.w_tourney_seeds
    if seeds_df is None or seeds_df.empty:
        return (np.full(len(matchup_ids), 8.5, dtype=np.float32),
                np.full(len(matchup_ids), 8.5, dtype=np.float32))

    season_seeds = seeds_df[seeds_df["Season"] == season]
    seed_lookup = {}
    for _, row in season_seeds.iterrows():
        seed_lookup[int(row["TeamID"])] = _parse_seed(row["Seed"])

    seeds_a = np.full(len(matchup_ids), 8.5, dtype=np.float32)
    seeds_b = np.full(len(matchup_ids), 8.5, dtype=np.float32)
    for i, mid in enumerate(matchup_ids):
        parts = mid.split("_")
        team_a, team_b = int(parts[1]), int(parts[2])
        seeds_a[i] = seed_lookup.get(team_a, 8.5)
        seeds_b[i] = seed_lookup.get(team_b, 8.5)

    return seeds_a, seeds_b


def align_predictions(
    source_template: Optional[pd.DataFrame],
    source_preds: np.ndarray,
    target_ids: np.ndarray,
) -> np.ndarray:
    """Align pipeline predictions to ML prediction IDs."""
    if source_template is None or len(source_preds) == 0:
        return np.full(len(target_ids), 0.5, dtype=np.float32)

    lookup = dict(zip(source_template["ID"].values, source_preds))
    return np.array([lookup.get(mid, 0.5) for mid in target_ids], dtype=np.float32)


def compute_brier_on_tourney(
    predictions: pd.DataFrame,
    ds: DataStore,
    gender: str,
    season: int,
) -> Dict[str, float]:
    """Compute Brier score on actual tournament games within all-pair predictions.

    Also returns per-game squared errors for paired bootstrap CI.
    """
    tourney = ds.m_tourney_compact if gender == "M" else ds.w_tourney_compact
    if tourney is None or tourney.empty:
        return {"brier": float("nan"), "n_games": 0, "accuracy": 0.0, "sq_errors": np.array([])}

    season_games = tourney[tourney["Season"] == season]
    if season_games.empty:
        return {"brier": float("nan"), "n_games": 0, "accuracy": 0.0, "sq_errors": np.array([])}

    pred_lookup = dict(zip(predictions["ID"].values, predictions["Pred"].values))
    brier_parts = []
    correct = 0
    total = 0

    for _, row in season_games.iterrows():
        w_team = int(row["WTeamID"])
        l_team = int(row["LTeamID"])
        team_a = min(w_team, l_team)
        team_b = max(w_team, l_team)
        game_id = f"{season}_{team_a}_{team_b}"

        if game_id in pred_lookup:
            pred = pred_lookup[game_id]
            label = 1.0 if w_team == team_a else 0.0
            brier_parts.append((pred - label) ** 2)
            if (pred > 0.5 and label == 1) or (pred < 0.5 and label == 0):
                correct += 1
            total += 1

    if not brier_parts:
        return {"brier": float("nan"), "n_games": 0, "accuracy": 0.0, "sq_errors": np.array([])}

    return {
        "brier": float(np.mean(brier_parts)),
        "n_games": total,
        "accuracy": correct / total if total > 0 else 0.0,
        "sq_errors": np.array(brier_parts, dtype=np.float64),
    }


def collect_tournament_game_records(
    template: pd.DataFrame,
    ds: DataStore,
    gender: str,
    season: int,
    ml_preds: np.ndarray,
    vc_preds: np.ndarray,
    seed_preds: np.ndarray,
    aco_preds: np.ndarray,
    seed_diffs: np.ndarray,
    seeds_a: np.ndarray,
    seeds_b: np.ndarray,
) -> List[Dict]:
    """Collect per-game prediction records for tournament games only.

    v2.25: Includes _template_idx for annotating per-variant predictions later.
    """
    tourney = ds.m_tourney_compact if gender == "M" else ds.w_tourney_compact
    if tourney is None or tourney.empty:
        return []

    season_games = tourney[tourney["Season"] == season]
    if season_games.empty:
        return []

    id_to_idx = {mid: i for i, mid in enumerate(template["ID"].values)}
    records = []

    for _, row in season_games.iterrows():
        w_team = int(row["WTeamID"])
        l_team = int(row["LTeamID"])
        team_a = min(w_team, l_team)
        team_b = max(w_team, l_team)
        game_id = f"{season}_{team_a}_{team_b}"

        if game_id in id_to_idx:
            idx = id_to_idx[game_id]
            label = 1.0 if w_team == team_a else 0.0
            records.append({
                "season": season,
                "gender": gender,
                "game_id": game_id,
                "_template_idx": idx,
                "team_a": team_a,
                "team_b": team_b,
                "label": label,
                "pred_a": float(ml_preds[idx]),
                "pred_c": float(vc_preds[idx]),
                "pred_seed": float(seed_preds[idx]),
                "pred_aco": float(aco_preds[idx]),
                "seed_a": float(seeds_a[idx]),
                "seed_b": float(seeds_b[idx]),
                "seed_diff": float(seed_diffs[idx]),
                "seed_diff_bin": compute_seed_diff_bin(seed_diffs[idx]),
                "confidence_bin": compute_confidence_bin(ml_preds[idx]),
            })

    return records


# ═══════════════════════════════════════════════════════════════════════════════
# v2.25: Per-Season Gender Prediction
# ═══════════════════════════════════════════════════════════════════════════════

def predict_season_gender(
    gender: str,
    season: int,
    season_sub: pd.DataFrame,
    ds: DataStore,
    team_features: pd.DataFrame,
    season_graphs: Dict,
    pipeline_cfg: PipelineConfig,
    gine_cfg: GINEConfig,
    aco_cfg: ACOConfig,
    s1_cfg: PrometheusS1Config,
    stacker_nonn=None,
    alpha_table_e1: Optional[Dict] = None,
    gate_gamma_e7: Optional[float] = None,
    gate_gamma_e10: Optional[float] = None,
    split_seed: int = RANDOM_SEED,
) -> Optional[Tuple[pd.DataFrame, Dict, List[Dict]]]:
    """Generate predictions for one gender in one season.

    v2.25: ML-Only UNCALIBRATED backbone + E1/E5/E7/E10.
    Returns (result_df, stats_dict, game_records_list).

    Parameters
    ----------
    split_seed : int
        Random state for the 80/20 train/val split. Defaults to RANDOM_SEED (42).
        Used by seed stability testing to vary the split alongside model seeds.
    """
    t0 = time.time()

    # --- Filter submission to this gender ---
    parts = season_sub["ID"].str.split("_", expand=True)
    team_a_ids = parts[1].astype(int)
    if gender == "M":
        mask = team_a_ids.between(MEN_ID_MIN, MEN_ID_MAX)
        train_start = 2003
    else:
        mask = team_a_ids.between(WOMEN_ID_MIN, WOMEN_ID_MAX)
        train_start = 2010

    gender_sub = season_sub[mask].copy()
    if gender_sub.empty:
        return None

    n_pairs = len(gender_sub)
    logger.info("  %s %d: %d team pairs to predict", gender, season, n_pairs)

    template = gender_sub[["ID"]].copy()
    template["Pred"] = 0.5

    # ╔══════════════════════════════════════════════════════════╗
    # ║  Pipeline 1: ML Ensemble (uncalibrated — v2.22)         ║
    # ║  80/20 split for GBDT early stopping, use raw A' only   ║
    # ╚══════════════════════════════════════════════════════════╝
    X_train, y_train, train_seasons, _mids = create_training_data(
        ds, team_features, gender,
        seasons=list(range(train_start, season)),
    )

    ml_preds = np.full(n_pairs, 0.5, dtype=np.float32)
    seed_preds = np.full(n_pairs, 0.5, dtype=np.float32)
    individual_aligned = {}

    if not X_train.empty:
        # v2.21-fix: Restore 80/20 split for GBDT early stopping
        # (v2.20 proved that early stopping → A'=0.1660 vs no early stopping → 0.1666)
        # Calibrator may be fitted but is NEVER used — A' = _raw_predict only
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train, y_train, test_size=0.20, random_state=split_seed,
        )
        ensemble = MarchMadnessEnsemble(pipeline_cfg, gender=gender)
        ensemble.train(X_tr, y_tr, X_val, y_val)

        X_pred, pred_template = create_prediction_pairs(
            team_features, gender_sub, season=season,
        )

        if not X_pred.empty:
            if ensemble.feature_names_:
                for col in ensemble.feature_names_:
                    if col not in X_pred.columns:
                        X_pred[col] = 0.0
                X_pred = X_pred[ensemble.feature_names_]

            # A': raw uncalibrated blend, clipped
            raw_blend = ensemble._raw_predict(X_pred)
            raw_clip = np.clip(
                raw_blend,
                pipeline_cfg.ensemble.clip_low,
                pipeline_cfg.ensemble.clip_high,
            )

            # Align to full template
            uncal_lookup = dict(zip(pred_template["ID"].values, raw_clip))
            ml_preds = np.array(
                [uncal_lookup.get(mid, 0.5) for mid in template["ID"].values],
                dtype=np.float32,
            )

            # Per-model predictions (for ablation + seed_baseline aux)
            individual_preds = ensemble.predict_individual(X_pred)
            for mname, mpreds in individual_preds.items():
                m_clip = np.clip(mpreds,
                                pipeline_cfg.ensemble.clip_low,
                                pipeline_cfg.ensemble.clip_high)
                m_lookup = dict(zip(pred_template["ID"].values, m_clip))
                individual_aligned[mname] = np.array(
                    [m_lookup.get(mid, 0.5) for mid in template["ID"].values],
                    dtype=np.float32,
                )

            # seed_baseline aux candidate
            seed_preds = individual_aligned.get(
                "seed_baseline", np.full(n_pairs, 0.5, dtype=np.float32)
            )

            logger.info("    ML: %d preds (mean=%.4f, uncalibrated)",
                        len(raw_clip), raw_clip.mean())
    else:
        logger.warning("    ML: No training data for %s < %d", gender, season)

    # ╔════════════════════════════════════╗
    # ║  NN: Eliminated (since v2.19)      ║
    # ╚════════════════════════════════════╝
    nn_preds = np.full(n_pairs, 0.5, dtype=np.float32)
    logger.info("    NN: SKIPPED (eliminated since v2.19)")

    # ╔════════════════════════════════════╗
    # ║  Pipeline 3: GINE (GNN)            ║
    # ╚════════════════════════════════════╝
    gnn_preds = np.full(n_pairs, 0.5, dtype=np.float32)

    if PYG_AVAILABLE and season_graphs:
        try:
            gnn_refs, gnn_a, gnn_b, gnn_labels, gnn_sids = create_gnn_training_data(
                ds, season_graphs, gender,
            )
            if len(gnn_labels) > 0:
                gnn_train_mask = gnn_sids < season
                if gnn_train_mask.sum() >= 30:
                    gnn_trainer = GINETrainer(gine_cfg)
                    t_refs = [gnn_refs[i] for i in range(len(gnn_labels)) if gnn_train_mask[i]]
                    t_a = [gnn_a[i] for i in range(len(gnn_labels)) if gnn_train_mask[i]]
                    t_b = [gnn_b[i] for i in range(len(gnn_labels)) if gnn_train_mask[i]]
                    gnn_trainer.train(
                        t_refs, t_a, t_b,
                        gnn_labels[gnn_train_mask], gnn_sids[gnn_train_mask],
                    )
                    gnn_sg, gnn_a_idx, gnn_b_idx, gnn_valid, gnn_template = (
                        create_gnn_prediction_data(season_graphs, gender_sub, season)
                    )
                    if gnn_sg is not None:
                        gnn_raw = gnn_trainer.predict(
                            gnn_sg, gnn_a_idx, gnn_b_idx, gnn_valid,
                        )
                        gnn_preds = align_predictions(
                            gnn_template, gnn_raw, template["ID"].values,
                        )
                        logger.info("    GNN: %d preds (mean=%.4f)",
                                    len(gnn_raw), gnn_raw.mean())
        except Exception as e:
            logger.warning("    GNN failed for %s %d: %s", gender, season, e)

    # ╔════════════════════════════════════╗
    # ║  Pipeline 4: ACO (Agent)           ║
    # ╚════════════════════════════════════╝
    matchup_ids = template["ID"].values.tolist()
    aco = AdversarialCoachObserver(aco_cfg)
    aco.fit(ds, max_season=season)
    aco_preds, confidences, _ = aco.observe_and_correct(
        matchup_ids, ml_preds, nn_preds, season,
    )

    # ╔════════════════════════════════════════════════════════════════╗
    # ║  v2.24: Compute Variant C (PROMETHEUS-noNN) for blending      ║
    # ╚════════════════════════════════════════════════════════════════╝
    seed_diffs = extract_seed_diffs_for_pairs(template["ID"].values, ds, gender, season)
    seeds_a, seeds_b = extract_seeds_for_pairs(template["ID"].values, ds, gender, season)
    gnn_active = np.var(gnn_preds) > 0.001

    nn_dummy = np.full(n_pairs, 0.5, dtype=np.float32)
    if stacker_nonn is not None:
        vc_preds = stacker_nonn.predict(
            ml_preds, nn_dummy, gnn_preds, aco_preds,
            seed_diffs=seed_diffs,
        )
        vc_label = "stacker-noNN"
    else:
        if gnn_active:
            w_ml, w_gnn, w_aco = 0.55, 0.20, 0.25
        else:
            w_ml, w_gnn, w_aco = 0.60, 0.0, 0.40
        total_w = w_ml + w_gnn + w_aco
        vc_preds = (w_ml * ml_preds + w_gnn * gnn_preds + w_aco * aco_preds) / total_w
        vc_preds = np.clip(vc_preds, s1_cfg.clip_low, s1_cfg.clip_high)
        vc_label = "fixed-weight-noNN"

    # ╔════════════════════════════════════════════════════════════════╗
    # ║  v2.25: Collect per-game records                               ║
    # ╚════════════════════════════════════════════════════════════════╝
    game_records = collect_tournament_game_records(
        template, ds, gender, season,
        ml_preds, vc_preds, seed_preds, aco_preds,
        seed_diffs, seeds_a, seeds_b,
    )

    # ╔════════════════════════════════════════════════════════════════╗
    # ║  v2.25: Apply E1 α-Blend (v2.21b — proven at 0.1658)          ║
    # ╚════════════════════════════════════════════════════════════════╝
    if alpha_table_e1 is not None:
        e1_preds = apply_alpha_blending(
            ml_preds, vc_preds, seed_preds, seed_diffs, gender,
            alpha_table_e1, s1_cfg,
            gate_gamma=None,     # E1: no gate
        )
    else:
        e1_preds = ml_preds.copy()
    e1_clipped = np.clip(e1_preds, s1_cfg.clip_low, s1_cfg.clip_high)

    # ╔════════════════════════════════════════════════════════════════╗
    # ║  v2.25: Apply E5 — power gate γ=1.0, clip=[0.2, 1.0]         ║
    # ║  (v2.24 champion at 0.1654, FIXED reference)                   ║
    # ╚════════════════════════════════════════════════════════════════╝
    if alpha_table_e1 is not None:
        e5_preds = apply_alpha_blending(
            ml_preds, vc_preds, seed_preds, seed_diffs, gender,
            alpha_table_e1, s1_cfg,
            gate_gamma=1.0,
            gate_clip_low=s1_cfg.e5_inv_gate_clip_low,
            gate_clip_high=s1_cfg.e5_inv_gate_clip_high,
        )
    else:
        e5_preds = ml_preds.copy()
    e5_clipped = np.clip(e5_preds, s1_cfg.clip_low, s1_cfg.clip_high)

    # ╔════════════════════════════════════════════════════════════════╗
    # ║  v2.25: Apply E7 — power gate g(u)=(1-u)^γ, γ fitted          ║
    # ║  No clip floor. Same E1 α-table, fitted γ scales correction.   ║
    # ╚════════════════════════════════════════════════════════════════╝
    if alpha_table_e1 is not None and gate_gamma_e7 is not None:
        e7_preds = apply_alpha_blending(
            ml_preds, vc_preds, seed_preds, seed_diffs, gender,
            alpha_table_e1, s1_cfg,
            gate_gamma=gate_gamma_e7,
            gate_clip_low=0.0,
            gate_clip_high=1.0,
        )
        logger.info("    E7 power gate γ=%.2f applied", gate_gamma_e7)
    else:
        e7_preds = ml_preds.copy()
    e7_clipped = np.clip(e7_preds, s1_cfg.clip_low, s1_cfg.clip_high)

    # ╔════════════════════════════════════════════════════════════════╗
    # ║  v2.25: Apply E10 — gender-specific power gate γ               ║
    # ║  Separate γ_m and γ_w, each fitted on prior records.           ║
    # ╚════════════════════════════════════════════════════════════════╝
    if alpha_table_e1 is not None and gate_gamma_e10 is not None:
        e10_preds = apply_alpha_blending(
            ml_preds, vc_preds, seed_preds, seed_diffs, gender,
            alpha_table_e1, s1_cfg,
            gate_gamma=gate_gamma_e10,
            gate_clip_low=0.0,
            gate_clip_high=1.0,
        )
        logger.info("    E10 gender-specific γ=%.2f applied (%s)", gate_gamma_e10, gender)
    else:
        e10_preds = ml_preds.copy()
    e10_clipped = np.clip(e10_preds, s1_cfg.clip_low, s1_cfg.clip_high)

    elapsed = time.time() - t0

    # ╔════════════════════════════════════════════════════════════════╗
    # ║  Brier Comparison: A' vs E1 vs E5 vs E7 vs E10                ║
    # ╚════════════════════════════════════════════════════════════════╝
    va_result = template.copy()
    va_result["Pred"] = np.clip(ml_preds, s1_cfg.clip_low, s1_cfg.clip_high)
    va_stats = compute_brier_on_tourney(va_result, ds, gender, season)

    ve1_result = template.copy()
    ve1_result["Pred"] = e1_clipped
    ve1_stats = compute_brier_on_tourney(ve1_result, ds, gender, season)

    ve5_result = template.copy()
    ve5_result["Pred"] = e5_clipped
    ve5_stats = compute_brier_on_tourney(ve5_result, ds, gender, season)

    ve7_result = template.copy()
    ve7_result["Pred"] = e7_clipped
    ve7_stats = compute_brier_on_tourney(ve7_result, ds, gender, season)

    ve10_result = template.copy()
    ve10_result["Pred"] = e10_clipped
    ve10_stats = compute_brier_on_tourney(ve10_result, ds, gender, season)

    # ── Log Comparison Table ──
    logger.info("")
    logger.info("  ╔══════════════════════════════════════════════════════════════════════════╗")
    logger.info("  ║  v2.25 Brier Comparison: %s %d                                           ║", gender, season)
    logger.info("  ╠══════════════════════════════════════════════════════════════════════════╣")
    logger.info("  ║  %-28s  %8s  %6s  %8s  ║", "Variant", "Brier", "Games", "Acc")
    logger.info("  ║  ──────────────────────────────────────────────────────────────────────  ║")

    for vname, vstats in [
        ("A': ML-Only (uncal)", va_stats),
        ("E1: v2.21b α-Blend", ve1_stats),
        ("E5: gate γ=1.0 clip=0.2", ve5_stats),
        (f"E7: gate γ={gate_gamma_e7 or 0:.2f}", ve7_stats),
        (f"E10: gender γ={gate_gamma_e10 or 0:.2f}", ve10_stats),
    ]:
        if vstats["n_games"] > 0:
            logger.info("  ║  %-28s  %8.4f  %6d  %6.1f%%    ║",
                        vname, vstats["brier"], vstats["n_games"],
                        vstats["accuracy"] * 100)

    if va_stats["n_games"] > 0:
        logger.info("  ║  ──────────────────────────────────────────────────────────────────────  ║")
        logger.info("  ║  Deltas vs E1:                                                          ║")
        for ename, estats in [("E5", ve5_stats), ("E7", ve7_stats), ("E10", ve10_stats)]:
            if estats["n_games"] > 0:
                d = estats["brier"] - ve1_stats["brier"]
                logger.info("  ║    %s vs E1:     %+.4f                                               ║", ename, d)

    logger.info("  ╚══════════════════════════════════════════════════════════════════════════╝")
    logger.info("  %s %d completed in %.1fs", gender, season, elapsed)

    # ── Annotate game_records with per-variant predictions for bootstrap ──
    for rec in game_records:
        idx = rec["_template_idx"]
        rec["pred_e1"] = float(e1_clipped[idx])
        rec["pred_e5"] = float(e5_clipped[idx])
        rec["pred_e7"] = float(e7_clipped[idx])
        rec["pred_e10"] = float(e10_clipped[idx])

    # ── Per-Model Brier Ablation ──
    if individual_aligned and va_stats["n_games"] > 0:
        model_briers = []
        for mname, mpreds_arr in individual_aligned.items():
            m_result = template.copy()
            m_result["Pred"] = mpreds_arr
            m_stats = compute_brier_on_tourney(m_result, ds, gender, season)
            if m_stats["n_games"] > 0:
                model_briers.append((mname, m_stats["brier"], m_stats["accuracy"]))
        model_briers.sort(key=lambda x: x[1])
        logger.info("    ── Per-Model Brier (%s %d, %d games) ──",
                    gender, season, va_stats["n_games"])
        for mname, mbrier, macc in model_briers:
            delta = mbrier - va_stats["brier"]
            logger.info("      %-18s Brier=%.4f  Acc=%.1f%%  (vs A' %+.4f)",
                        mname, mbrier, macc * 100, delta)

    # Choose best variant for submission
    # Prefer E5 (v2.24 champion) unless E7 or E10 strictly beats it
    best_result = ve5_result
    best_label = "E5"
    best_brier = ve5_stats.get("brier", float("inf"))
    for label, vresult, vstats in [("E7", ve7_result, ve7_stats), ("E10", ve10_result, ve10_stats)]:
        if vstats.get("brier", float("inf")) < best_brier:
            best_result = vresult
            best_label = label
            best_brier = vstats["brier"]

    combined_stats = {
        **ve5_stats,  # default to E5 stats for submission
        "variant_a_brier": va_stats.get("brier", float("nan")),
        "variant_e1_brier": ve1_stats.get("brier", float("nan")),
        "variant_e5_brier": ve5_stats.get("brier", float("nan")),
        "variant_e7_brier": ve7_stats.get("brier", float("nan")),
        "variant_e10_brier": ve10_stats.get("brier", float("nan")),
    }
    return best_result, combined_stats, game_records


# ═══════════════════════════════════════════════════════════════════════════════
# Main Entry Point
# ═══════════════════════════════════════════════════════════════════════════════

def _main_v226():
    """Generate Stage 1 submission with α-blended ML-Only backbone + meta corrections."""
    logger.info("╔═══════════════════════════════════════════════════════════════════╗")
    logger.info("║  PROMETHEUS v2.26 — Backbone Feature Upgrades                    ║")
    logger.info("║  +Recency +Away/Neutral +SOS-Adjusted (26 new features)          ║")
    logger.info("║  Seasons 2022-2025, Gender-Specific, Bootstrap CI                ║")
    logger.info("╚═══════════════════════════════════════════════════════════════════╝")

    total_t0 = time.time()

    pipeline_cfg = PipelineConfig()
    gine_cfg = GINEConfig()
    aco_cfg = ACOConfig()
    s1_cfg = PrometheusS1Config()

    # Step 1: Load data
    logger.info("\n═══ Step 1: Loading Data ═══")
    ds = load_all_data(DATA_DIR)

    from config import MODELS_DIR
    oof_artifact = load_oof_artifact(MODELS_DIR)

    # Step 2: Build features
    logger.info("\n═══ Step 2: Building Features ═══")
    t0 = time.time()
    men_feats = build_team_features(ds, pipeline_cfg.feature, "M")
    women_feats = build_team_features(ds, pipeline_cfg.feature, "W")
    logger.info("  Skipping NN sequences (eliminated since v2.19)")

    season_graphs_m = build_season_graphs(ds, men_feats, "M")
    season_graphs_w = build_season_graphs(ds, women_feats, "W")
    logger.info("Features built in %.1fs", time.time() - t0)

    # Step 3: Load sample submission
    sample_sub = pd.read_csv(DATA_DIR / "SampleSubmissionStage1.csv")
    logger.info("Stage 1 sample: %d rows", len(sample_sub))
    parts = sample_sub["ID"].str.split("_", expand=True)
    sample_sub["_season"] = parts[0].astype(int)

    # ╔═══════════════════════════════════════════════════════════════════╗
    # ║  v2.25: Expanding-Window E1/E5/E7/E10 α-Blended Prediction       ║
    # ║  For each season S: build E1 α-table from records < S,           ║
    # ║  fit E7 γ per season, fit E10 gender-specific γ, predict all.    ║
    # ╚═══════════════════════════════════════════════════════════════════╝

    logger.info("\n═══ Step 4: Expanding-Window α-Blended Predictions (v2.26 features) ═══")
    logger.info("  E1: grid=[0..0.50], bin_min=%d (v2.21b reproduction)",
                s1_cfg.e1_bin_min_games)
    logger.info("  E5: power gate γ=1.0, clip=[%.2f, %.1f] (v2.24 champion)",
                s1_cfg.e5_inv_gate_clip_low, s1_cfg.e5_inv_gate_clip_high)
    logger.info("  E7: power gate g(u)=(1-u)^γ, γ fitted from %s", s1_cfg.e7_gamma_grid)
    logger.info("  E10: gender-specific γ, M from %s, W from %s",
                s1_cfg.e10_gamma_m_grid, s1_cfg.e10_gamma_w_grid)

    all_game_records = []
    all_men_preds = []
    all_women_preds = []
    brier_results = []

    for season in s1_cfg.stage1_seasons:
        logger.info("\n╔══════════════════════════════════════════════════╗")
        logger.info("║  Season %d — v2.26 Backbone Feature Upgrades       ║", season)
        logger.info("╚══════════════════════════════════════════════════╝")

        season_sub = sample_sub[sample_sub["_season"] == season][["ID", "Pred"]].copy()
        if season_sub.empty:
            logger.warning("No matchups for season %d", season)
            continue

        # Build expanding-window stackers (noNN) for Variant C
        men_stacker_nonn = None
        women_stacker_nonn = None
        if oof_artifact is not None:
            men_stacker_nonn = build_expanding_stacker(
                oof_artifact, "M", season, s1_cfg, exclude_nn=True)
            women_stacker_nonn = build_expanding_stacker(
                oof_artifact, "W", season, s1_cfg, exclude_nn=True)

        # v2.25: Build E1 α-table from prior records
        prior_records = [r for r in all_game_records if r["season"] < season]

        # E1 α-table
        if len(prior_records) >= s1_cfg.e1_bin_min_games:
            alpha_table_e1 = build_alpha_table(
                prior_records, s1_cfg,
                alpha_grid=s1_cfg.e1_alpha_grid,
                bin_min_games=s1_cfg.e1_bin_min_games,
            )
            active_e1 = sum(1 for v in alpha_table_e1.values() if v["active"])
            logger.info("  E1 α-table: %d bins, %d active (from %d prior games)",
                        len(alpha_table_e1), active_e1, len(prior_records))
        else:
            alpha_table_e1 = None
            logger.info("  E1 α-table: not enough prior games (%d < %d)",
                        len(prior_records), s1_cfg.e1_bin_min_games)

        # E7: Fit best γ on prior records (both genders pooled)
        gamma_fit_e7 = fit_gate_gamma(
            prior_records, None,  # None = pool both genders
            alpha_table_e1, s1_cfg.e7_gamma_grid,
            clip_low=0.0, clip_high=1.0,
        )
        gate_gamma_e7 = gamma_fit_e7["gamma"]
        logger.info("  E7 γ fit: γ=%.2f (n=%d, Brier_e1=%.4f, Brier_best=%.4f, Δ=%+.4f)",
                    gamma_fit_e7["gamma"], gamma_fit_e7["n_games"],
                    gamma_fit_e7["brier_e1"], gamma_fit_e7["brier_best"],
                    gamma_fit_e7["improvement"])

        # E10: Fit gender-specific γ
        gamma_fit_e10_m = fit_gate_gamma(
            prior_records, "M",
            alpha_table_e1, s1_cfg.e10_gamma_m_grid,
            clip_low=0.0, clip_high=1.0,
        )
        gamma_fit_e10_w = fit_gate_gamma(
            prior_records, "W",
            alpha_table_e1, s1_cfg.e10_gamma_w_grid,
            clip_low=0.0, clip_high=1.0,
        )
        logger.info("  E10 γ fit: M=%.2f (n=%d, Δ=%+.4f), W=%.2f (n=%d, Δ=%+.4f)",
                    gamma_fit_e10_m["gamma"], gamma_fit_e10_m["n_games"],
                    gamma_fit_e10_m["improvement"],
                    gamma_fit_e10_w["gamma"], gamma_fit_e10_w["n_games"],
                    gamma_fit_e10_w["improvement"])

        # Men
        men_out = predict_season_gender(
            "M", season, season_sub, ds,
            men_feats, season_graphs_m,
            pipeline_cfg, gine_cfg, aco_cfg, s1_cfg,
            stacker_nonn=men_stacker_nonn,
            alpha_table_e1=alpha_table_e1,
            gate_gamma_e7=gate_gamma_e7,
            gate_gamma_e10=gamma_fit_e10_m["gamma"],
        )
        if men_out is not None:
            men_result, men_stats, men_records = men_out
            all_men_preds.append(men_result)
            brier_results.append({"season": season, "gender": "M", **men_stats})
            all_game_records.extend(men_records)

        # Women
        women_out = predict_season_gender(
            "W", season, season_sub, ds,
            women_feats, season_graphs_w,
            pipeline_cfg, gine_cfg, aco_cfg, s1_cfg,
            stacker_nonn=women_stacker_nonn,
            alpha_table_e1=alpha_table_e1,
            gate_gamma_e7=gate_gamma_e7,
            gate_gamma_e10=gamma_fit_e10_w["gamma"],
        )
        if women_out is not None:
            women_result, women_stats, women_records = women_out
            all_women_preds.append(women_result)
            brier_results.append({"season": season, "gender": "W", **women_stats})
            all_game_records.extend(women_records)

    # ╔═══════════════════════════════════════════════════════════════════╗
    # ║  v2.25: Export Per-Game Predictions CSV                          ║
    # ╚═══════════════════════════════════════════════════════════════════╝
    if all_game_records:
        csv_path = OUTPUT_DIR / "v2.26_per_game_predictions.csv"
        csv_df = pd.DataFrame(all_game_records)
        csv_df.to_csv(csv_path, index=False, float_format="%.6f")
        logger.info("\nPer-game predictions saved: %s (%d games)", csv_path, len(csv_df))

        # Save final E1 α-table (from all seasons)
        final_e1 = build_alpha_table(
            all_game_records, s1_cfg,
            alpha_grid=s1_cfg.e1_alpha_grid,
            bin_min_games=s1_cfg.e1_bin_min_games,
        )
        alpha_path_e1 = OUTPUT_DIR / "v2.26_alpha_table_e1.json"
        alpha_json_e1 = {"_".join(str(k) for k in key): v for key, v in final_e1.items()}
        with open(alpha_path_e1, "w") as f:
            json.dump(alpha_json_e1, f, indent=2)
        logger.info("E1 α-table saved: %s", alpha_path_e1)

        # Save final E7/E10 gamma fits (from all records)
        final_e7 = fit_gate_gamma(
            all_game_records, None,
            final_e1, s1_cfg.e7_gamma_grid,
            clip_low=0.0, clip_high=1.0,
        )
        final_e10_m = fit_gate_gamma(
            all_game_records, "M",
            final_e1, s1_cfg.e10_gamma_m_grid,
            clip_low=0.0, clip_high=1.0,
        )
        final_e10_w = fit_gate_gamma(
            all_game_records, "W",
            final_e1, s1_cfg.e10_gamma_w_grid,
            clip_low=0.0, clip_high=1.0,
        )
        gamma_path = OUTPUT_DIR / "v2.26_gamma_fits.json"
        with open(gamma_path, "w") as f:
            json.dump({
                "E7_pooled": final_e7,
                "E10_M": final_e10_m,
                "E10_W": final_e10_w,
            }, f, indent=2)
        logger.info("Gamma fits saved: %s", gamma_path)

    # ╔═══════════════════════════════════════════════════════════════════╗
    # ║  v2.25: Paired Bootstrap CIs                                     ║
    # ╚═══════════════════════════════════════════════════════════════════╝
    if all_game_records:
        logger.info("\n═══ Paired Bootstrap Confidence Intervals ═══")

        sq_a_all = np.array([(r["pred_a"] - r["label"]) ** 2 for r in all_game_records])
        sq_c_all = np.array([(r["pred_c"] - r["label"]) ** 2 for r in all_game_records])
        sq_s_all = np.array([(r["pred_seed"] - r["label"]) ** 2 for r in all_game_records])
        sq_e1_all = np.array([(r.get("pred_e1", r["pred_a"]) - r["label"]) ** 2 for r in all_game_records])
        sq_e5_all = np.array([(r.get("pred_e5", r["pred_a"]) - r["label"]) ** 2 for r in all_game_records])
        sq_e7_all = np.array([(r.get("pred_e7", r["pred_a"]) - r["label"]) ** 2 for r in all_game_records])
        sq_e10_all = np.array([(r.get("pred_e10", r["pred_a"]) - r["label"]) ** 2 for r in all_game_records])

        # A' vs C overall
        ci_ac = paired_bootstrap_ci(sq_a_all, sq_c_all)
        logger.info("  A' vs C (C-A'):  delta=%.4f  95%%CI=[%.4f, %.4f]  p=%.4f  n=%d",
                    ci_ac["mean_delta"], ci_ac["ci_low"], ci_ac["ci_high"],
                    ci_ac["p_value"], ci_ac["n_games"])

        # A' vs seed_baseline
        ci_as = paired_bootstrap_ci(sq_a_all, sq_s_all)
        logger.info("  A' vs Seed (S-A'):  delta=%.4f  95%%CI=[%.4f, %.4f]  p=%.4f  n=%d",
                    ci_as["mean_delta"], ci_as["ci_low"], ci_as["ci_high"],
                    ci_as["p_value"], ci_as["n_games"])

        # E5 vs E1 (key statistical confirmation of v2.24 champion)
        ci_e5_e1 = paired_bootstrap_ci(sq_e1_all, sq_e5_all)
        logger.info("  E5 vs E1 (E5-E1):  delta=%.4f  95%%CI=[%.4f, %.4f]  p=%.4f  n=%d",
                    ci_e5_e1["mean_delta"], ci_e5_e1["ci_low"], ci_e5_e1["ci_high"],
                    ci_e5_e1["p_value"], ci_e5_e1["n_games"])

        # E7 vs E5
        ci_e7_e5 = paired_bootstrap_ci(sq_e5_all, sq_e7_all)
        logger.info("  E7 vs E5 (E7-E5):  delta=%.4f  95%%CI=[%.4f, %.4f]  p=%.4f  n=%d",
                    ci_e7_e5["mean_delta"], ci_e7_e5["ci_low"], ci_e7_e5["ci_high"],
                    ci_e7_e5["p_value"], ci_e7_e5["n_games"])

        # E10 vs E5
        ci_e10_e5 = paired_bootstrap_ci(sq_e5_all, sq_e10_all)
        logger.info("  E10 vs E5 (E10-E5):  delta=%.4f  95%%CI=[%.4f, %.4f]  p=%.4f  n=%d",
                    ci_e10_e5["mean_delta"], ci_e10_e5["ci_low"], ci_e10_e5["ci_high"],
                    ci_e10_e5["p_value"], ci_e10_e5["n_games"])

        # Per-gender bootstrap: E5 vs E1
        for g in ["M", "W"]:
            g_recs = [r for r in all_game_records if r["gender"] == g]
            if len(g_recs) >= 20:
                g_sq_a = np.array([(r["pred_a"] - r["label"]) ** 2 for r in g_recs])
                g_sq_c = np.array([(r["pred_c"] - r["label"]) ** 2 for r in g_recs])
                g_sq_e1 = np.array([(r.get("pred_e1", r["pred_a"]) - r["label"]) ** 2 for r in g_recs])
                g_sq_e5 = np.array([(r.get("pred_e5", r["pred_a"]) - r["label"]) ** 2 for r in g_recs])
                ci_g = paired_bootstrap_ci(g_sq_a, g_sq_c)
                ci_g_e5e1 = paired_bootstrap_ci(g_sq_e1, g_sq_e5)
                logger.info("  %s A' vs C: delta=%.4f  95%%CI=[%.4f, %.4f]  p=%.4f  n=%d",
                            g, ci_g["mean_delta"], ci_g["ci_low"], ci_g["ci_high"],
                            ci_g["p_value"], ci_g["n_games"])
                logger.info("  %s E5 vs E1: delta=%.4f  95%%CI=[%.4f, %.4f]  p=%.4f  n=%d",
                            g, ci_g_e5e1["mean_delta"], ci_g_e5e1["ci_low"], ci_g_e5e1["ci_high"],
                            ci_g_e5e1["p_value"], ci_g_e5e1["n_games"])

    # ╔═══════════════════════════════════════════════════════════════════╗
    # ║  v2.26: Brier Summary Report (feature ablation)                  ║
    # ╚═══════════════════════════════════════════════════════════════════╝
    if brier_results:
        logger.info("\n╔═══════════════════════════════════════════════════════════════════════════════════════════════╗")
        logger.info("║           PROMETHEUS v2.26 — Brier Summary Report (Feature Ablation)                        ║")
        logger.info("╠═══════════════════════════════════════════════════════════════════════════════════════════════╣")
        logger.info("║  %-10s  %10s  %10s  %10s  %10s  %12s  %6s  ║",
                     "Fold", "A':ML-uncal", "E1:v2.21b", "E5:γ=1.0", "E7:fitted-γ", "E10:gender-γ", "Games")
        logger.info("║  ──────────────────────────────────────────────────────────────────────────────────────────  ║")

        sum_a, sum_e1, sum_e5, sum_e7, sum_e10 = 0.0, 0.0, 0.0, 0.0, 0.0
        total_games = 0
        sum_m_a, sum_m_e1, sum_m_e5, sum_m_e7, sum_m_e10, total_m = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        sum_w_a, sum_w_e1, sum_w_e5, sum_w_e7, sum_w_e10, total_w = 0.0, 0.0, 0.0, 0.0, 0.0, 0

        for r in brier_results:
            label = f"{r['gender']}_{r['season']}"
            ng = r.get("n_games", 0)
            ba = r.get("variant_a_brier", float("nan"))
            be1 = r.get("variant_e1_brier", float("nan"))
            be5 = r.get("variant_e5_brier", float("nan"))
            be7 = r.get("variant_e7_brier", float("nan"))
            be10 = r.get("variant_e10_brier", float("nan"))
            if ng > 0:
                logger.info("║  %-10s  %10.4f  %10.4f  %10.4f  %10.4f  %12.4f  %6d  ║",
                             label, ba, be1, be5, be7, be10, ng)
                sum_a += ba * ng; sum_e1 += be1 * ng; sum_e5 += be5 * ng
                sum_e7 += be7 * ng; sum_e10 += be10 * ng
                total_games += ng
                if r["gender"] == "M":
                    sum_m_a += ba * ng; sum_m_e1 += be1 * ng; sum_m_e5 += be5 * ng
                    sum_m_e7 += be7 * ng; sum_m_e10 += be10 * ng; total_m += ng
                else:
                    sum_w_a += ba * ng; sum_w_e1 += be1 * ng; sum_w_e5 += be5 * ng
                    sum_w_e7 += be7 * ng; sum_w_e10 += be10 * ng; total_w += ng

        if total_games > 0:
            mean_a = sum_a / total_games
            mean_e1 = sum_e1 / total_games
            mean_e5 = sum_e5 / total_games
            mean_e7 = sum_e7 / total_games
            mean_e10 = sum_e10 / total_games
            logger.info("║  ──────────────────────────────────────────────────────────────────────────────────────────  ║")
            logger.info("║  %-10s  %10.4f  %10.4f  %10.4f  %10.4f  %12.4f  %6d  ║",
                         "MEAN", mean_a, mean_e1, mean_e5, mean_e7, mean_e10, total_games)

            if total_m > 0:
                logger.info("║  %-10s  %10.4f  %10.4f  %10.4f  %10.4f  %12.4f  %6d  ║",
                             "MEN_MEAN", sum_m_a/total_m, sum_m_e1/total_m,
                             sum_m_e5/total_m, sum_m_e7/total_m, sum_m_e10/total_m, total_m)
            if total_w > 0:
                logger.info("║  %-10s  %10.4f  %10.4f  %10.4f  %10.4f  %12.4f  %6d  ║",
                             "WMN_MEAN", sum_w_a/total_w, sum_w_e1/total_w,
                             sum_w_e5/total_w, sum_w_e7/total_w, sum_w_e10/total_w, total_w)

            logger.info("║  ──────────────────────────────────────────────────────────────────────────────────────────  ║")

            best_name, best_val = min(
                [("A':ML-uncal", mean_a), ("E1:v2.21b", mean_e1),
                 ("E5:γ=1.0", mean_e5), ("E7:fitted-γ", mean_e7),
                 ("E10:gender-γ", mean_e10)],
                key=lambda x: x[1],
            )
            logger.info("║  Best: %s (%.4f)                                                                           ║",
                         best_name, best_val)
            logger.info("║  E5 vs E1=%+.4f | E7 vs E5=%+.4f | E10 vs E5=%+.4f                                       ║",
                         mean_e5 - mean_e1, mean_e7 - mean_e5, mean_e10 - mean_e5)

            # v2.26 success criteria: compare against v2.25 baselines
            #   v2.25: A'=0.1660, E1=0.1658, E5=0.1654
            v25_a = 0.1660; v25_e1 = 0.1658; v25_e5 = 0.1654
            logger.info("║                                                                                              ║")
            logger.info("║  v2.26 vs v2.25 baselines:                                                                   ║")
            logger.info("║    A'  : %.4f vs %.4f (v2.25)  Δ=%+.4f  %s                                                 ║",
                         mean_a, v25_a, mean_a - v25_a,
                         "✓ IMPROVE" if mean_a < v25_a else "✗ REGRESS" if mean_a > v25_a else "= TIED")
            logger.info("║    E1  : %.4f vs %.4f (v2.25)  Δ=%+.4f  %s                                                 ║",
                         mean_e1, v25_e1, mean_e1 - v25_e1,
                         "✓ IMPROVE" if mean_e1 < v25_e1 else "✗ REGRESS" if mean_e1 > v25_e1 else "= TIED")
            logger.info("║    E5  : %.4f vs %.4f (v2.25)  Δ=%+.4f  %s                                                 ║",
                         mean_e5, v25_e5, mean_e5 - v25_e5,
                         "✓ IMPROVE" if mean_e5 < v25_e5 else "✗ REGRESS" if mean_e5 > v25_e5 else "= TIED")

            # Feature impact thresholds (user-specified)
            if (v25_a - mean_a) >= 0.0008:
                logger.info("║    ✓ A' improved by ≥0.0008: backbone features are helping                                 ║")
            else:
                logger.info("║    ✗ A' improved by <0.0008: backbone features insufficient alone                          ║")

            if mean_e5 < v25_e5:
                logger.info("║    ✓ E5 NEW BEST: %.4f < %.4f                                                             ║",
                             mean_e5, v25_e5)
            elif mean_e5 == v25_e5:
                logger.info("║    = E5 TIED with v2.25: %.4f                                                              ║", mean_e5)
            else:
                logger.info("║    ✗ E5 REGRESSED: %.4f > %.4f                                                            ║",
                             mean_e5, v25_e5)

            # Check worst-fold regression vs v2.25 E5
            worst_regression = 0.0
            for r in brier_results:
                be5 = r.get("variant_e5_brier", float("nan"))
                if not np.isnan(be5):
                    worst_regression = max(worst_regression, be5 - v25_e5)
            if worst_regression <= 0.0015:
                logger.info("║    ✓ Worst-fold E5 regression vs v2.25 = %.4f (≤ 0.0015)                                  ║", worst_regression)
            else:
                logger.info("║    ✗ Worst-fold E5 regression vs v2.25 = %.4f (> 0.0015)                                  ║", worst_regression)

        logger.info("╚═══════════════════════════════════════════════════════════════════════════════════════════════╝")

    # ╔═══════════════════════════════════════════════════════════════════╗
    # ║  v2.26: Final α-Table Analysis (E1) + Gamma Summary               ║
    # ╚═══════════════════════════════════════════════════════════════════╝
    if all_game_records:
        # E1 final table
        final_e1 = build_alpha_table(
            all_game_records, s1_cfg,
            alpha_grid=s1_cfg.e1_alpha_grid,
            bin_min_games=s1_cfg.e1_bin_min_games,
        )
        logger.info("\n═══ E1 (v2.21b) α-Table (all %d games) ═══", len(all_game_records))
        logger.info("  %-6s  %-14s  %6s  %8s  %8s  %8s  %5s  %6s",
                    "Gender", "Bin", "Games", "Brier_A'", "BestBlnd", "Improve", "α", "Aux")
        logger.info("  " + "─" * 75)
        for key in sorted(final_e1.keys()):
            g = final_e1[key]
            aux_str = g["best_aux"] if g["active"] else "---"
            bin_str = "_".join(str(k) for k in key[1:])
            logger.info("  %-6s  %-14s  %6d  %8.4f  %8.4f  %+8.4f  %5.2f  %6s",
                        key[0], bin_str, g["n_games"],
                        g["brier_base"], g["brier_blended"], g["improvement"],
                        g["alpha"], aux_str)

        # E7 gamma summary (pooled)
        logger.info("\n═══ E7 Power Gate γ Summary (pooled, all %d games) ═══", len(all_game_records))
        logger.info("  γ=%.2f  Brier_e1=%.4f  Brier_gated=%.4f  Δ=%+.4f  n=%d",
                    final_e7["gamma"], final_e7["brier_e1"],
                    final_e7["brier_best"], final_e7["improvement"],
                    final_e7["n_games"])

        # E10 gamma summary (per gender)
        logger.info("\n═══ E10 Gender-Specific γ Summary (all %d games) ═══", len(all_game_records))
        for g_label, g_info in [("M", final_e10_m), ("W", final_e10_w)]:
            logger.info("  %s: γ=%.2f  Brier_e1=%.4f  Brier_gated=%.4f  Δ=%+.4f  n=%d",
                        g_label, g_info["gamma"], g_info["brier_e1"],
                        g_info["brier_best"], g_info["improvement"],
                        g_info["n_games"])

    # Step 5: Generate submission
    logger.info("\n═══ Step 5: Generating Submission ═══")
    all_men = pd.concat(all_men_preds, ignore_index=True) if all_men_preds else None
    all_women = pd.concat(all_women_preds, ignore_index=True) if all_women_preds else None

    sample_clean = sample_sub[["ID", "Pred"]].copy()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_name = f"submission_stage1_prometheus_{timestamp}.csv"

    sub_path = generate_submission(
        all_men, all_women, sample_clean, pipeline_cfg, output_name=output_name,
    )

    if sub_path and sub_path.exists():
        summary = submission_summary(sub_path)
        logger.info("\n%s", summary)

        latest = SUBMISSIONS_DIR / "submission_stage1_prometheus.csv"
        shutil.copy2(sub_path, latest)
        logger.info("Stage 1 submission: %s", latest)

        df = pd.read_csv(sub_path)
        logger.info("Final row count: %d (expected: %d)", len(df), len(sample_clean))
        if len(df) != len(sample_clean):
            logger.error("ROW COUNT MISMATCH!")
    else:
        logger.error("Submission generation failed!")

    total_time = time.time() - total_t0
    logger.info("\n═══ PROMETHEUS v2.26 Stage 1 complete in %.1fs (%.1f min) ═══",
                total_time, total_time / 60)


# ═══════════════════════════════════════════════════════════════════════════════
# v2.27: Ablation Configuration Runner
# ═══════════════════════════════════════════════════════════════════════════════

def run_ablation_config(
    config_name: str,
    feature_families,
    ds: 'DataStore',
    sample_sub: pd.DataFrame,
    pipeline_cfg: 'PipelineConfig',
    gine_cfg: 'GINEConfig',
    aco_cfg: 'ACOConfig',
    s1_cfg: PrometheusS1Config,
    oof_artifact,
) -> Dict:
    """Run the full pipeline for one feature configuration.

    Returns dict with mean Brier scores per variant and per gender.
    """
    t0 = time.time()
    families_str = str(feature_families) if feature_families else "NONE (v2.25 baseline)"
    logger.info("\n╔══════════════════════════════════════════════════════════╗")
    logger.info("║  Ablation: %-46s ║", config_name)
    logger.info("║  Families: %-46s ║", families_str[:46])
    logger.info("╚══════════════════════════════════════════════════════════╝")

    # Build features with selected families
    from feature_engine import diagnose_feature_quality
    men_feats = build_team_features(ds, pipeline_cfg.feature, "M",
                                     feature_families=feature_families)
    women_feats = build_team_features(ds, pipeline_cfg.feature, "W",
                                       feature_families=feature_families)

    # Feature quality diagnostics (only for non-baseline configs)
    if feature_families:
        diagnose_feature_quality(men_feats, women_feats, config_name)

    # Build GNN season graphs
    season_graphs_m = build_season_graphs(ds, men_feats, "M")
    season_graphs_w = build_season_graphs(ds, women_feats, "W")
    logger.info("  Features & graphs built in %.1fs", time.time() - t0)

    # Expanding-window season loop
    all_game_records = []
    brier_results = []

    for season in s1_cfg.stage1_seasons:
        season_sub = sample_sub[sample_sub["_season"] == season][["ID", "Pred"]].copy()
        if season_sub.empty:
            continue

        # Build expanding-window stackers (noNN) for Variant C
        men_stacker_nonn = None
        women_stacker_nonn = None
        if oof_artifact is not None:
            men_stacker_nonn = build_expanding_stacker(
                oof_artifact, "M", season, s1_cfg, exclude_nn=True)
            women_stacker_nonn = build_expanding_stacker(
                oof_artifact, "W", season, s1_cfg, exclude_nn=True)

        # E1 α-table from prior records
        prior_records = [r for r in all_game_records if r["season"] < season]
        if len(prior_records) >= s1_cfg.e1_bin_min_games:
            alpha_table_e1 = build_alpha_table(prior_records, s1_cfg)
        else:
            alpha_table_e1 = None

        # E7: fit γ (pooled)
        gamma_fit_e7 = fit_gate_gamma(
            prior_records, None, alpha_table_e1, s1_cfg.e7_gamma_grid)

        # E10: gender-specific γ
        gamma_fit_e10_m = fit_gate_gamma(
            prior_records, "M", alpha_table_e1, s1_cfg.e10_gamma_m_grid)
        gamma_fit_e10_w = fit_gate_gamma(
            prior_records, "W", alpha_table_e1, s1_cfg.e10_gamma_w_grid)

        # Men
        men_out = predict_season_gender(
            "M", season, season_sub, ds,
            men_feats, season_graphs_m,
            pipeline_cfg, gine_cfg, aco_cfg, s1_cfg,
            stacker_nonn=men_stacker_nonn,
            alpha_table_e1=alpha_table_e1,
            gate_gamma_e7=gamma_fit_e7["gamma"],
            gate_gamma_e10=gamma_fit_e10_m["gamma"],
        )
        if men_out is not None:
            _, men_stats, men_records = men_out
            brier_results.append({"season": season, "gender": "M", **men_stats})
            all_game_records.extend(men_records)

        # Women
        women_out = predict_season_gender(
            "W", season, season_sub, ds,
            women_feats, season_graphs_w,
            pipeline_cfg, gine_cfg, aco_cfg, s1_cfg,
            stacker_nonn=women_stacker_nonn,
            alpha_table_e1=alpha_table_e1,
            gate_gamma_e7=gamma_fit_e7["gamma"],
            gate_gamma_e10=gamma_fit_e10_w["gamma"],
        )
        if women_out is not None:
            _, women_stats, women_records = women_out
            brier_results.append({"season": season, "gender": "W", **women_stats})
            all_game_records.extend(women_records)

    elapsed = time.time() - t0

    # Compute summary
    summary = {
        "config": config_name, "families": feature_families,
        "elapsed": elapsed, "per_fold": brier_results,
    }

    if brier_results:
        total_games = 0
        sum_a, sum_e1, sum_e5 = 0.0, 0.0, 0.0
        sum_m_a, sum_m_e1, sum_m_e5, total_m = 0.0, 0.0, 0.0, 0
        sum_w_a, sum_w_e1, sum_w_e5, total_w = 0.0, 0.0, 0.0, 0

        for r in brier_results:
            ng = r.get("n_games", 0)
            ba = r.get("variant_a_brier", float("nan"))
            be1 = r.get("variant_e1_brier", float("nan"))
            be5 = r.get("variant_e5_brier", float("nan"))
            if ng > 0 and not np.isnan(ba):
                sum_a += ba * ng; sum_e1 += be1 * ng; sum_e5 += be5 * ng
                total_games += ng
                if r["gender"] == "M":
                    sum_m_a += ba * ng; sum_m_e1 += be1 * ng
                    sum_m_e5 += be5 * ng; total_m += ng
                else:
                    sum_w_a += ba * ng; sum_w_e1 += be1 * ng
                    sum_w_e5 += be5 * ng; total_w += ng

        if total_games > 0:
            summary["mean_a"] = sum_a / total_games
            summary["mean_e1"] = sum_e1 / total_games
            summary["mean_e5"] = sum_e5 / total_games
            summary["total_games"] = total_games
        if total_m > 0:
            summary["men_a"] = sum_m_a / total_m
            summary["men_e5"] = sum_m_e5 / total_m
        if total_w > 0:
            summary["wmn_a"] = sum_w_a / total_w
            summary["wmn_e5"] = sum_w_e5 / total_w

    logger.info("  [%s] complete in %.1fs — A'=%.4f  E5=%.4f",
                config_name, elapsed,
                summary.get("mean_a", float("nan")),
                summary.get("mean_e5", float("nan")))

    return summary


# ═══════════════════════════════════════════════════════════════════════════════
# Main Entry Point (v2.28b)
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    """v2.28b: F2-only production run with aligned shrinkage baselines."""
    logger.info("╔═══════════════════════════════════════════════════════════════════╗")
    logger.info("║  PROMETHEUS v2.28b — F2-Only + Aligned Shrinkage Baselines      ║")
    logger.info("║  Away/Neutral features (8 cols), k=5 uniform, E5 gate γ=1.0     ║")
    logger.info("║  Seasons 2022-2025, Gender-Specific, Bootstrap CI                ║")
    logger.info("╚═══════════════════════════════════════════════════════════════════╝")

    total_t0 = time.time()

    pipeline_cfg = PipelineConfig()
    gine_cfg = GINEConfig()
    aco_cfg = ACOConfig()
    s1_cfg = PrometheusS1Config()

    # Step 1: Load data
    logger.info("\n═══ Step 1: Loading Data ═══")
    ds = load_all_data(DATA_DIR)

    from config import MODELS_DIR
    oof_artifact = load_oof_artifact(MODELS_DIR)

    # Step 2: Build features with F2 (away/neutral) only
    logger.info("\n═══ Step 2: Building Features (F2: Away/Neutral) ═══")
    t0 = time.time()
    F2_FAMILIES = {"away_neutral"}
    men_feats = build_team_features(ds, pipeline_cfg.feature, "M",
                                     feature_families=F2_FAMILIES)
    women_feats = build_team_features(ds, pipeline_cfg.feature, "W",
                                       feature_families=F2_FAMILIES)

    # F2 diagnostics
    from feature_engine import diagnose_feature_quality
    diagnose_feature_quality(men_feats, women_feats, "v2.28b_F2")

    logger.info("  Skipping NN sequences (eliminated since v2.19)")

    season_graphs_m = build_season_graphs(ds, men_feats, "M")
    season_graphs_w = build_season_graphs(ds, women_feats, "W")
    logger.info("Features built in %.1fs", time.time() - t0)

    # Step 3: Load sample submission
    sample_sub = pd.read_csv(DATA_DIR / "SampleSubmissionStage1.csv")
    logger.info("Stage 1 sample: %d rows", len(sample_sub))
    parts = sample_sub["ID"].str.split("_", expand=True)
    sample_sub["_season"] = parts[0].astype(int)

    # ╔═══════════════════════════════════════════════════════════════════╗
    # ║  v2.28b: Expanding-Window E1/E5/E7/E10 α-Blended Prediction      ║
    # ║  Same pipeline as v2.25, using F2 features + aligned baselines   ║
    # ╚═══════════════════════════════════════════════════════════════════╝

    logger.info("\n═══ Step 4: Expanding-Window α-Blended Predictions (v2.28b F2) ═══")
    logger.info("  E1: grid=[0..0.50], bin_min=%d (v2.21b reproduction)",
                s1_cfg.e1_bin_min_games)
    logger.info("  E5: power gate γ=1.0, clip=[%.2f, %.1f] (v2.24 champion)",
                s1_cfg.e5_inv_gate_clip_low, s1_cfg.e5_inv_gate_clip_high)
    logger.info("  E7: power gate g(u)=(1-u)^γ, γ fitted from %s", s1_cfg.e7_gamma_grid)
    logger.info("  E10: gender-specific γ, M from %s, W from %s",
                s1_cfg.e10_gamma_m_grid, s1_cfg.e10_gamma_w_grid)

    all_game_records = []
    all_men_preds = []
    all_women_preds = []
    brier_results = []

    for season in s1_cfg.stage1_seasons:
        logger.info("\n╔══════════════════════════════════════════════════╗")
        logger.info("║  Season %d — v2.28b F2-Only Production             ║", season)
        logger.info("╚══════════════════════════════════════════════════╝")

        season_sub = sample_sub[sample_sub["_season"] == season][["ID", "Pred"]].copy()
        if season_sub.empty:
            logger.warning("No matchups for season %d", season)
            continue

        # Build expanding-window stackers (noNN) for Variant C
        men_stacker_nonn = None
        women_stacker_nonn = None
        if oof_artifact is not None:
            men_stacker_nonn = build_expanding_stacker(
                oof_artifact, "M", season, s1_cfg, exclude_nn=True)
            women_stacker_nonn = build_expanding_stacker(
                oof_artifact, "W", season, s1_cfg, exclude_nn=True)

        # v2.25: Build E1 α-table from prior records
        prior_records = [r for r in all_game_records if r["season"] < season]

        # E1 α-table
        if len(prior_records) >= s1_cfg.e1_bin_min_games:
            alpha_table_e1 = build_alpha_table(
                prior_records, s1_cfg,
                alpha_grid=s1_cfg.e1_alpha_grid,
                bin_min_games=s1_cfg.e1_bin_min_games,
            )
            active_e1 = sum(1 for v in alpha_table_e1.values() if v["active"])
            logger.info("  E1 α-table: %d bins, %d active (from %d prior games)",
                        len(alpha_table_e1), active_e1, len(prior_records))
        else:
            alpha_table_e1 = None
            logger.info("  E1 α-table: not enough prior games (%d < %d)",
                        len(prior_records), s1_cfg.e1_bin_min_games)

        # E7: Fit best γ on prior records (both genders pooled)
        gamma_fit_e7 = fit_gate_gamma(
            prior_records, None,
            alpha_table_e1, s1_cfg.e7_gamma_grid,
            clip_low=0.0, clip_high=1.0,
        )
        gate_gamma_e7 = gamma_fit_e7["gamma"]
        logger.info("  E7 γ fit: γ=%.2f (n=%d, Brier_e1=%.4f, Brier_best=%.4f, Δ=%+.4f)",
                    gamma_fit_e7["gamma"], gamma_fit_e7["n_games"],
                    gamma_fit_e7["brier_e1"], gamma_fit_e7["brier_best"],
                    gamma_fit_e7["improvement"])

        # E10: Fit gender-specific γ
        gamma_fit_e10_m = fit_gate_gamma(
            prior_records, "M",
            alpha_table_e1, s1_cfg.e10_gamma_m_grid,
            clip_low=0.0, clip_high=1.0,
        )
        gamma_fit_e10_w = fit_gate_gamma(
            prior_records, "W",
            alpha_table_e1, s1_cfg.e10_gamma_w_grid,
            clip_low=0.0, clip_high=1.0,
        )
        logger.info("  E10 γ fit: M=%.2f (n=%d, Δ=%+.4f), W=%.2f (n=%d, Δ=%+.4f)",
                    gamma_fit_e10_m["gamma"], gamma_fit_e10_m["n_games"],
                    gamma_fit_e10_m["improvement"],
                    gamma_fit_e10_w["gamma"], gamma_fit_e10_w["n_games"],
                    gamma_fit_e10_w["improvement"])

        # Men
        men_out = predict_season_gender(
            "M", season, season_sub, ds,
            men_feats, season_graphs_m,
            pipeline_cfg, gine_cfg, aco_cfg, s1_cfg,
            stacker_nonn=men_stacker_nonn,
            alpha_table_e1=alpha_table_e1,
            gate_gamma_e7=gate_gamma_e7,
            gate_gamma_e10=gamma_fit_e10_m["gamma"],
        )
        if men_out is not None:
            men_result, men_stats, men_records = men_out
            all_men_preds.append(men_result)
            brier_results.append({"season": season, "gender": "M", **men_stats})
            all_game_records.extend(men_records)

        # Women
        women_out = predict_season_gender(
            "W", season, season_sub, ds,
            women_feats, season_graphs_w,
            pipeline_cfg, gine_cfg, aco_cfg, s1_cfg,
            stacker_nonn=women_stacker_nonn,
            alpha_table_e1=alpha_table_e1,
            gate_gamma_e7=gate_gamma_e7,
            gate_gamma_e10=gamma_fit_e10_w["gamma"],
        )
        if women_out is not None:
            women_result, women_stats, women_records = women_out
            all_women_preds.append(women_result)
            brier_results.append({"season": season, "gender": "W", **women_stats})
            all_game_records.extend(women_records)

    # ╔═══════════════════════════════════════════════════════════════════╗
    # ║  v2.28b: Export Per-Game Predictions CSV                         ║
    # ╚═══════════════════════════════════════════════════════════════════╝
    if all_game_records:
        csv_path = OUTPUT_DIR / "v2.28b_per_game_predictions.csv"
        csv_df = pd.DataFrame(all_game_records)
        csv_df.to_csv(csv_path, index=False, float_format="%.6f")
        logger.info("\nPer-game predictions saved: %s (%d games)", csv_path, len(csv_df))

        # Save final E1 α-table (from all seasons)
        final_e1 = build_alpha_table(
            all_game_records, s1_cfg,
            alpha_grid=s1_cfg.e1_alpha_grid,
            bin_min_games=s1_cfg.e1_bin_min_games,
        )
        alpha_path_e1 = OUTPUT_DIR / "v2.28b_alpha_table_e1.json"
        alpha_json_e1 = {"_".join(str(k) for k in key): v for key, v in final_e1.items()}
        with open(alpha_path_e1, "w") as f:
            json.dump(alpha_json_e1, f, indent=2)
        logger.info("E1 α-table saved: %s", alpha_path_e1)

        # Save final E7/E10 gamma fits (from all records)
        final_e7 = fit_gate_gamma(
            all_game_records, None,
            final_e1, s1_cfg.e7_gamma_grid,
            clip_low=0.0, clip_high=1.0,
        )
        final_e10_m = fit_gate_gamma(
            all_game_records, "M",
            final_e1, s1_cfg.e10_gamma_m_grid,
            clip_low=0.0, clip_high=1.0,
        )
        final_e10_w = fit_gate_gamma(
            all_game_records, "W",
            final_e1, s1_cfg.e10_gamma_w_grid,
            clip_low=0.0, clip_high=1.0,
        )
        gamma_path = OUTPUT_DIR / "v2.28b_gamma_fits.json"
        with open(gamma_path, "w") as f:
            json.dump({
                "E7_pooled": final_e7,
                "E10_M": final_e10_m,
                "E10_W": final_e10_w,
            }, f, indent=2)
        logger.info("Gamma fits saved: %s", gamma_path)

    # ╔═══════════════════════════════════════════════════════════════════╗
    # ║  v2.28b: Paired Bootstrap CIs                                    ║
    # ╚═══════════════════════════════════════════════════════════════════╝
    if all_game_records:
        logger.info("\n═══ Paired Bootstrap Confidence Intervals ═══")

        sq_a_all = np.array([(r["pred_a"] - r["label"]) ** 2 for r in all_game_records])
        sq_c_all = np.array([(r["pred_c"] - r["label"]) ** 2 for r in all_game_records])
        sq_s_all = np.array([(r["pred_seed"] - r["label"]) ** 2 for r in all_game_records])
        sq_e1_all = np.array([(r.get("pred_e1", r["pred_a"]) - r["label"]) ** 2 for r in all_game_records])
        sq_e5_all = np.array([(r.get("pred_e5", r["pred_a"]) - r["label"]) ** 2 for r in all_game_records])
        sq_e7_all = np.array([(r.get("pred_e7", r["pred_a"]) - r["label"]) ** 2 for r in all_game_records])
        sq_e10_all = np.array([(r.get("pred_e10", r["pred_a"]) - r["label"]) ** 2 for r in all_game_records])

        # A' vs C overall
        ci_ac = paired_bootstrap_ci(sq_a_all, sq_c_all)
        logger.info("  A' vs C (C-A'):  delta=%.4f  95%%CI=[%.4f, %.4f]  p=%.4f  n=%d",
                    ci_ac["mean_delta"], ci_ac["ci_low"], ci_ac["ci_high"],
                    ci_ac["p_value"], ci_ac["n_games"])

        # A' vs seed_baseline
        ci_as = paired_bootstrap_ci(sq_a_all, sq_s_all)
        logger.info("  A' vs Seed (S-A'):  delta=%.4f  95%%CI=[%.4f, %.4f]  p=%.4f  n=%d",
                    ci_as["mean_delta"], ci_as["ci_low"], ci_as["ci_high"],
                    ci_as["p_value"], ci_as["n_games"])

        # E5 vs E1
        ci_e5_e1 = paired_bootstrap_ci(sq_e1_all, sq_e5_all)
        logger.info("  E5 vs E1 (E5-E1):  delta=%.4f  95%%CI=[%.4f, %.4f]  p=%.4f  n=%d",
                    ci_e5_e1["mean_delta"], ci_e5_e1["ci_low"], ci_e5_e1["ci_high"],
                    ci_e5_e1["p_value"], ci_e5_e1["n_games"])

        # E7 vs E5
        ci_e7_e5 = paired_bootstrap_ci(sq_e5_all, sq_e7_all)
        logger.info("  E7 vs E5 (E7-E5):  delta=%.4f  95%%CI=[%.4f, %.4f]  p=%.4f  n=%d",
                    ci_e7_e5["mean_delta"], ci_e7_e5["ci_low"], ci_e7_e5["ci_high"],
                    ci_e7_e5["p_value"], ci_e7_e5["n_games"])

        # E10 vs E5
        ci_e10_e5 = paired_bootstrap_ci(sq_e5_all, sq_e10_all)
        logger.info("  E10 vs E5 (E10-E5):  delta=%.4f  95%%CI=[%.4f, %.4f]  p=%.4f  n=%d",
                    ci_e10_e5["mean_delta"], ci_e10_e5["ci_low"], ci_e10_e5["ci_high"],
                    ci_e10_e5["p_value"], ci_e10_e5["n_games"])

        # Per-gender bootstrap: E5 vs E1
        for g in ["M", "W"]:
            g_recs = [r for r in all_game_records if r["gender"] == g]
            if len(g_recs) >= 20:
                g_sq_a = np.array([(r["pred_a"] - r["label"]) ** 2 for r in g_recs])
                g_sq_c = np.array([(r["pred_c"] - r["label"]) ** 2 for r in g_recs])
                g_sq_e1 = np.array([(r.get("pred_e1", r["pred_a"]) - r["label"]) ** 2 for r in g_recs])
                g_sq_e5 = np.array([(r.get("pred_e5", r["pred_a"]) - r["label"]) ** 2 for r in g_recs])
                ci_g = paired_bootstrap_ci(g_sq_a, g_sq_c)
                ci_g_e5e1 = paired_bootstrap_ci(g_sq_e1, g_sq_e5)
                logger.info("  %s A' vs C: delta=%.4f  95%%CI=[%.4f, %.4f]  p=%.4f  n=%d",
                            g, ci_g["mean_delta"], ci_g["ci_low"], ci_g["ci_high"],
                            ci_g["p_value"], ci_g["n_games"])
                logger.info("  %s E5 vs E1: delta=%.4f  95%%CI=[%.4f, %.4f]  p=%.4f  n=%d",
                            g, ci_g_e5e1["mean_delta"], ci_g_e5e1["ci_low"], ci_g_e5e1["ci_high"],
                            ci_g_e5e1["p_value"], ci_g_e5e1["n_games"])

    # ╔═══════════════════════════════════════════════════════════════════╗
    # ║  v2.28b: Brier Summary Report                                    ║
    # ╚═══════════════════════════════════════════════════════════════════╝
    if brier_results:
        logger.info("\n╔═══════════════════════════════════════════════════════════════════════════════════════════════╗")
        logger.info("║           PROMETHEUS v2.28b — Brier Summary (F2-Only, aligned baselines)                   ║")
        logger.info("╠═══════════════════════════════════════════════════════════════════════════════════════════════╣")
        logger.info("║  %-10s  %10s  %10s  %10s  %10s  %12s  %6s  ║",
                     "Fold", "A':ML-uncal", "E1:v2.21b", "E5:γ=1.0", "E7:fitted-γ", "E10:gender-γ", "Games")
        logger.info("║  ──────────────────────────────────────────────────────────────────────────────────────────  ║")

        sum_a, sum_e1, sum_e5, sum_e7, sum_e10 = 0.0, 0.0, 0.0, 0.0, 0.0
        total_games = 0
        sum_m_a, sum_m_e1, sum_m_e5, sum_m_e7, sum_m_e10, total_m = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        sum_w_a, sum_w_e1, sum_w_e5, sum_w_e7, sum_w_e10, total_w = 0.0, 0.0, 0.0, 0.0, 0.0, 0

        for r in brier_results:
            label = f"{r['gender']}_{r['season']}"
            ng = r.get("n_games", 0)
            ba = r.get("variant_a_brier", float("nan"))
            be1 = r.get("variant_e1_brier", float("nan"))
            be5 = r.get("variant_e5_brier", float("nan"))
            be7 = r.get("variant_e7_brier", float("nan"))
            be10 = r.get("variant_e10_brier", float("nan"))
            if ng > 0:
                logger.info("║  %-10s  %10.4f  %10.4f  %10.4f  %10.4f  %12.4f  %6d  ║",
                             label, ba, be1, be5, be7, be10, ng)
                sum_a += ba * ng; sum_e1 += be1 * ng; sum_e5 += be5 * ng
                sum_e7 += be7 * ng; sum_e10 += be10 * ng
                total_games += ng
                if r["gender"] == "M":
                    sum_m_a += ba * ng; sum_m_e1 += be1 * ng; sum_m_e5 += be5 * ng
                    sum_m_e7 += be7 * ng; sum_m_e10 += be10 * ng; total_m += ng
                else:
                    sum_w_a += ba * ng; sum_w_e1 += be1 * ng; sum_w_e5 += be5 * ng
                    sum_w_e7 += be7 * ng; sum_w_e10 += be10 * ng; total_w += ng

        if total_games > 0:
            mean_a = sum_a / total_games
            mean_e1 = sum_e1 / total_games
            mean_e5 = sum_e5 / total_games
            mean_e7 = sum_e7 / total_games
            mean_e10 = sum_e10 / total_games
            logger.info("║  ──────────────────────────────────────────────────────────────────────────────────────────  ║")
            logger.info("║  %-10s  %10.4f  %10.4f  %10.4f  %10.4f  %12.4f  %6d  ║",
                         "MEAN", mean_a, mean_e1, mean_e5, mean_e7, mean_e10, total_games)

            if total_m > 0:
                logger.info("║  %-10s  %10.4f  %10.4f  %10.4f  %10.4f  %12.4f  %6d  ║",
                             "MEN_MEAN", sum_m_a/total_m, sum_m_e1/total_m,
                             sum_m_e5/total_m, sum_m_e7/total_m, sum_m_e10/total_m, total_m)
            if total_w > 0:
                logger.info("║  %-10s  %10.4f  %10.4f  %10.4f  %10.4f  %12.4f  %6d  ║",
                             "WMN_MEAN", sum_w_a/total_w, sum_w_e1/total_w,
                             sum_w_e5/total_w, sum_w_e7/total_w, sum_w_e10/total_w, total_w)

            logger.info("║  ──────────────────────────────────────────────────────────────────────────────────────────  ║")

            best_name, best_val = min(
                [("A':ML-uncal", mean_a), ("E1:v2.21b", mean_e1),
                 ("E5:γ=1.0", mean_e5), ("E7:fitted-γ", mean_e7),
                 ("E10:gender-γ", mean_e10)],
                key=lambda x: x[1],
            )
            logger.info("║  Best: %s (%.4f)                                                                           ║",
                         best_name, best_val)
            logger.info("║  E5 vs E1=%+.4f | E7 vs E5=%+.4f | E10 vs E5=%+.4f                                       ║",
                         mean_e5 - mean_e1, mean_e7 - mean_e5, mean_e10 - mean_e5)

            # v2.28b vs v2.25 baselines + v2.27 F2 ablation result
            v25_a = 0.1660; v25_e1 = 0.1658; v25_e5 = 0.1654
            v27_f2_e5 = 0.1653  # v2.27 ablation F2 result (k=5 uniform)
            logger.info("║                                                                                              ║")
            logger.info("║  v2.28b vs v2.25/v2.27 baselines (v2.27 F2 k=5 = 0.1653):                                    ║")
            logger.info("║    A'  : %.4f vs %.4f (v2.25)  Δ=%+.4f  %s                                                 ║",
                         mean_a, v25_a, mean_a - v25_a,
                         "✓ IMPROVE" if mean_a < v25_a else "✗ REGRESS" if mean_a > v25_a else "= TIED")
            logger.info("║    E1  : %.4f vs %.4f (v2.25)  Δ=%+.4f  %s                                                 ║",
                         mean_e1, v25_e1, mean_e1 - v25_e1,
                         "✓ IMPROVE" if mean_e1 < v25_e1 else "✗ REGRESS" if mean_e1 > v25_e1 else "= TIED")
            logger.info("║    E5  : %.4f vs %.4f (v2.25)  Δ=%+.4f  %s                                                 ║",
                         mean_e5, v25_e5, mean_e5 - v25_e5,
                         "✓ IMPROVE" if mean_e5 < v25_e5 else "✗ REGRESS" if mean_e5 > v25_e5 else "= TIED")
            logger.info("║    E5  : %.4f vs %.4f (v2.27 F2 k=5)  Δ=%+.4f  %s                                         ║",
                         mean_e5, v27_f2_e5, mean_e5 - v27_f2_e5,
                         "✓ reproduces" if abs(mean_e5 - v27_f2_e5) < 0.0002
                         else "✗ drift" if mean_e5 > v27_f2_e5
                         else "✓ improved")

            # Gender breakdown vs v2.25
            if total_m > 0 and total_w > 0:
                v25_m_e5 = 0.1887; v25_w_e5 = 0.1420
                m_e5 = sum_m_e5 / total_m; w_e5 = sum_w_e5 / total_w
                logger.info("║                                                                                              ║")
                logger.info("║  Gender breakdown (E5):                                                                      ║")
                logger.info("║    Men:   %.4f vs %.4f (v2.25)  Δ=%+.4f                                                    ║",
                             m_e5, v25_m_e5, m_e5 - v25_m_e5)
                logger.info("║    Women: %.4f vs %.4f (v2.25)  Δ=%+.4f  %s                                               ║",
                             w_e5, v25_w_e5, w_e5 - v25_w_e5,
                             "✓ SAFE" if w_e5 - v25_w_e5 <= 0.0015 else "✗ REGRESS")

            if mean_e5 < v25_e5:
                logger.info("║    ★ NEW ALL-TIME BEST E5: %.4f                                                             ║", mean_e5)

        logger.info("╚═══════════════════════════════════════════════════════════════════════════════════════════════╝")

    # ╔═══════════════════════════════════════════════════════════════════╗
    # ║  v2.28b: Final α-Table Analysis (E1) + Gamma Summary              ║
    # ╚═══════════════════════════════════════════════════════════════════╝
    if all_game_records:
        # E1 final table
        final_e1 = build_alpha_table(
            all_game_records, s1_cfg,
            alpha_grid=s1_cfg.e1_alpha_grid,
            bin_min_games=s1_cfg.e1_bin_min_games,
        )
        logger.info("\n═══ E1 (v2.21b) α-Table (all %d games) ═══", len(all_game_records))
        logger.info("  %-6s  %-14s  %6s  %8s  %8s  %8s  %5s  %6s",
                    "Gender", "Bin", "Games", "Brier_A'", "BestBlnd", "Improve", "α", "Aux")
        logger.info("  " + "─" * 75)
        for key in sorted(final_e1.keys()):
            g = final_e1[key]
            aux_str = g["best_aux"] if g["active"] else "---"
            bin_str = "_".join(str(k) for k in key[1:])
            logger.info("  %-6s  %-14s  %6d  %8.4f  %8.4f  %+8.4f  %5.2f  %6s",
                        key[0], bin_str, g["n_games"],
                        g["brier_base"], g["brier_blended"], g["improvement"],
                        g["alpha"], aux_str)

        # E7 gamma summary (pooled)
        logger.info("\n═══ E7 Power Gate γ Summary (pooled, all %d games) ═══", len(all_game_records))
        logger.info("  γ=%.2f  Brier_e1=%.4f  Brier_gated=%.4f  Δ=%+.4f  n=%d",
                    final_e7["gamma"], final_e7["brier_e1"],
                    final_e7["brier_best"], final_e7["improvement"],
                    final_e7["n_games"])

        # E10 gamma summary (per gender)
        logger.info("\n═══ E10 Gender-Specific γ Summary (all %d games) ═══", len(all_game_records))
        for g_label, g_info in [("M", final_e10_m), ("W", final_e10_w)]:
            logger.info("  %s: γ=%.2f  Brier_e1=%.4f  Brier_gated=%.4f  Δ=%+.4f  n=%d",
                        g_label, g_info["gamma"], g_info["brier_e1"],
                        g_info["brier_best"], g_info["improvement"],
                        g_info["n_games"])

    # Step 5: Generate submission
    logger.info("\n═══ Step 5: Generating Submission ═══")
    all_men = pd.concat(all_men_preds, ignore_index=True) if all_men_preds else None
    all_women = pd.concat(all_women_preds, ignore_index=True) if all_women_preds else None

    sample_clean = sample_sub[["ID", "Pred"]].copy()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_name = f"submission_stage1_prometheus_{timestamp}.csv"

    sub_path = generate_submission(
        all_men, all_women, sample_clean, pipeline_cfg, output_name=output_name,
    )

    if sub_path and sub_path.exists():
        summary = submission_summary(sub_path)
        logger.info("\n%s", summary)

        latest = SUBMISSIONS_DIR / "submission_stage1_prometheus.csv"
        shutil.copy2(sub_path, latest)
        logger.info("Stage 1 submission: %s", latest)

        df = pd.read_csv(sub_path)
        logger.info("Final row count: %d (expected: %d)", len(df), len(sample_clean))
        if len(df) != len(sample_clean):
            logger.error("ROW COUNT MISMATCH!")
    else:
        logger.error("Submission generation failed!")

    total_time = time.time() - total_t0
    logger.info("\n═══ PROMETHEUS v2.28b Stage 1 complete in %.1fs (%.1f min) ═══",
                total_time, total_time / 60)


# ═══════════════════════════════════════════════════════════════════════════════
# Stage 2 Entry Point (v2.28b)
# ═══════════════════════════════════════════════════════════════════════════════

def main_stage2():
    """v2.28b Stage 2: Predict all 2026 matchups using full training data.

    Uses the same v2.28b pipeline:
      - F2 features (away_neutral, k=5 uniform, aligned baselines)
      - ML-uncalibrated backbone (train on ALL seasons through 2025)
      - E5 inverse confidence gate (γ=1.0)
      - Alpha table loaded from Stage 1 artifacts (536 games, 2022-2025)

    Reads SampleSubmissionStage2.csv and outputs a Kaggle submission.
    """
    total_t0 = time.time()
    logger.info("╔═══════════════════════════════════════════════════════════════════╗")
    logger.info("║  PROMETHEUS v2.28b — Stage 2 (2026 Tournament Predictions)      ║")
    logger.info("║  F2-Only + Aligned Baselines, E5 gate γ=1.0, ALL training data  ║")
    logger.info("╚═══════════════════════════════════════════════════════════════════╝")

    pipeline_cfg = PipelineConfig()
    s1_cfg = PrometheusS1Config()
    gine_cfg = GINEConfig()
    aco_cfg = ACOConfig()

    # Step 1: Load data
    t0 = time.time()
    logger.info("\n═══ Step 1: Loading Data ═══")
    ds = load_all_data()
    logger.info("Data loaded in %.1fs", time.time() - t0)

    # Step 2: Load Stage 2 sample submission
    stage2_path = DATA_DIR / "SampleSubmissionStage2.csv"
    if not stage2_path.exists():
        logger.error("SampleSubmissionStage2.csv not found at %s", stage2_path)
        logger.error("Please download it from the Kaggle competition page.")
        return
    sample_sub = pd.read_csv(stage2_path)
    logger.info("Stage 2 sample: %d rows", len(sample_sub))
    parts = sample_sub["ID"].str.split("_", expand=True)
    sample_sub["_season"] = parts[0].astype(int)

    # Verify it's 2026
    seasons = sorted(sample_sub["_season"].unique())
    logger.info("  Seasons in Stage 2: %s", seasons)

    # Step 3: Build features
    t0 = time.time()
    logger.info("\n═══ Step 2: Building Features ═══")
    F2_FAMILIES = {"away_neutral"}

    men_feats = build_team_features(ds, pipeline_cfg.feature, "M",
                                     feature_families=F2_FAMILIES)
    women_feats = build_team_features(ds, pipeline_cfg.feature, "W",
                                       feature_families=F2_FAMILIES)

    from feature_engine import diagnose_feature_quality
    diagnose_feature_quality(men_feats, women_feats, "v2.28b_S2")

    season_graphs_m = build_season_graphs(ds, men_feats, "M")
    season_graphs_w = build_season_graphs(ds, women_feats, "W")
    logger.info("Features built in %.1fs", time.time() - t0)

    # Step 4: Load E1 alpha table from Stage 1 artifacts
    logger.info("\n═══ Step 3: Loading Stage 1 Calibration Artifacts ═══")
    alpha_table_e1 = None
    alpha_path = OUTPUT_DIR / "v2.28b_alpha_table_e1.json"
    if alpha_path.exists():
        with open(alpha_path, "r") as f:
            raw = json.load(f)
        # Convert string keys back to tuple keys
        alpha_table_e1 = {}
        for key_str, val in raw.items():
            parts_k = key_str.split("_")
            # Keys are like "M_close_0-1" → ("M", "close", "0-1")
            key_tuple = tuple(parts_k)
            alpha_table_e1[key_tuple] = val
        logger.info("  Loaded alpha table from %s (%d bins)", alpha_path, len(alpha_table_e1))
    else:
        logger.warning("  Alpha table not found at %s — E5 will fall back to raw ML preds",
                       alpha_path)
        logger.warning("  Run Stage 1 first to generate calibration artifacts.")

    # Step 5: Predict 2026 matchups for each gender
    logger.info("\n═══ Step 4: Predicting 2026 Matchups ═══")

    all_men_preds = []
    all_women_preds = []

    for season in seasons:
        logger.info("\n╔══════════════════════════════════════════════════╗")
        logger.info("║  Season %d — Stage 2 Predictions                  ║", season)
        logger.info("╚══════════════════════════════════════════════════╝")

        season_sub = sample_sub[sample_sub["_season"] == season][["ID", "Pred"]].copy()
        if season_sub.empty:
            logger.warning("No matchups for season %d", season)
            continue

        # No expanding-window stacker for Stage 2 (not needed — we use E5 directly)
        stacker_nonn = None

        # Men
        men_out = predict_season_gender(
            "M", season, season_sub, ds,
            men_feats, season_graphs_m,
            pipeline_cfg, gine_cfg, aco_cfg, s1_cfg,
            stacker_nonn=stacker_nonn,
            alpha_table_e1=alpha_table_e1,
            gate_gamma_e7=1.0,      # E7 = same as E5 (γ=1.0 was best)
            gate_gamma_e10=1.0,     # E10 = same as E5
        )
        if men_out is not None:
            men_result, _, _ = men_out
            all_men_preds.append(men_result)
            logger.info("  Men: %d predictions generated", len(men_result))

        # Women
        women_out = predict_season_gender(
            "W", season, season_sub, ds,
            women_feats, season_graphs_w,
            pipeline_cfg, gine_cfg, aco_cfg, s1_cfg,
            stacker_nonn=stacker_nonn,
            alpha_table_e1=alpha_table_e1,
            gate_gamma_e7=1.0,
            gate_gamma_e10=1.0,
        )
        if women_out is not None:
            women_result, _, _ = women_out
            all_women_preds.append(women_result)
            logger.info("  Women: %d predictions generated", len(women_result))

    # Step 6: Assemble and save submission
    logger.info("\n═══ Step 5: Generating Stage 2 Submission ═══")
    all_men = pd.concat(all_men_preds, ignore_index=True) if all_men_preds else None
    all_women = pd.concat(all_women_preds, ignore_index=True) if all_women_preds else None

    sample_clean = sample_sub[["ID", "Pred"]].copy()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_name = f"submission_stage2_prometheus_{timestamp}.csv"

    sub_path = generate_submission(
        all_men, all_women, sample_clean, pipeline_cfg, output_name=output_name,
    )

    if sub_path and sub_path.exists():
        summary = submission_summary(sub_path)
        logger.info("\n%s", summary)

        latest = SUBMISSIONS_DIR / "submission_stage2_prometheus.csv"
        shutil.copy2(sub_path, latest)
        logger.info("Stage 2 submission: %s", latest)

        df = pd.read_csv(sub_path)
        logger.info("Final row count: %d (expected: %d)", len(df), len(sample_clean))
        if len(df) != len(sample_clean):
            logger.error("ROW COUNT MISMATCH!")

        # Distribution summary
        logger.info("\n╔═══════════════════════════════════════════════════════════════════╗")
        logger.info("║  PROMETHEUS v2.28b — Stage 2 Summary                            ║")
        logger.info("╠═══════════════════════════════════════════════════════════════════╣")
        logger.info("║  File: %-55s ║", output_name)
        logger.info("║  Total matchups:  %d%s║", len(df), " " * (48 - len(str(len(df)))))
        parts = df["ID"].str.split("_", expand=True)
        team_a = parts[1].astype(int)
        n_men = team_a.between(MEN_ID_MIN, MEN_ID_MAX).sum()
        n_women = team_a.between(WOMEN_ID_MIN, WOMEN_ID_MAX).sum()
        logger.info("║  Men's matchups:  %d%s║", n_men, " " * (48 - len(str(n_men))))
        logger.info("║  Women's matchups: %d%s║", n_women, " " * (48 - len(str(n_women))))
        logger.info("║  Pred mean=%.4f  std=%.4f  min=%.4f  max=%.4f        ║",
                     df["Pred"].mean(), df["Pred"].std(),
                     df["Pred"].min(), df["Pred"].max())
        logger.info("║  Pipeline: v2.28b F2-Only + E5 gate + aligned baselines        ║")
        logger.info("║  Alpha table: %s%s║",
                     "loaded (Stage 1 artifacts)" if alpha_table_e1 else "MISSING — raw ML only",
                     " " * (36 if alpha_table_e1 else 24))
        logger.info("╚═══════════════════════════════════════════════════════════════════╝")
    else:
        logger.error("Stage 2 submission generation failed!")

    total_time = time.time() - total_t0
    logger.info("\n═══ PROMETHEUS v2.28b Stage 2 complete in %.1fs (%.1f min) ═══",
                total_time, total_time / 60)


# ═══════════════════════════════════════════════════════════════════════════════
# Stage 2 Multi-Seed Averaged Submission (v2.28b)
# ═══════════════════════════════════════════════════════════════════════════════

def main_stage2_seedavg():
    """v2.28b Stage 2 with multi-seed averaging for variance reduction.

    Runs the full Stage 2 prediction pipeline K times, each with a different
    random seed for stochastic models (RF, ET, XGB, LGBM, ElasticNet, LogReg).
    CatBoost and the overall pipeline structure are unchanged.

    Final submission = average of per-seed probabilities:
        p_final = (1/K) * sum(p_k for k in seeds)

    This reduces stochastic variance in bagging/boosting models and typically
    improves Brier score (Brier loves averaged probabilities).

    CLI usage:
        python generate_stage1_prometheus.py --stage2-seedavg [42,123,2026]
    """
    import sys as _sys_local

    # Parse seed list from CLI
    default_seeds = [42, 123, 2026]
    seed_list = default_seeds
    for i, arg in enumerate(_sys_local.argv):
        if arg == "--stage2-seedavg" and i + 1 < len(_sys_local.argv):
            try:
                seed_list = [int(s.strip()) for s in _sys_local.argv[i + 1].split(",")]
            except ValueError:
                pass
            break

    n_seeds = len(seed_list)
    total_t0 = time.time()
    logger.info("╔═══════════════════════════════════════════════════════════════════╗")
    logger.info("║  PROMETHEUS v2.28b — Stage 2 Multi-Seed Averaged Submission     ║")
    logger.info("║  Seeds: %s%s║",
                ", ".join(str(s) for s in seed_list),
                " " * max(1, 55 - len(", ".join(str(s) for s in seed_list))))
    logger.info("║  F2-Only + Aligned Baselines, E5 gate γ=1.0, ALL training data  ║")
    logger.info("╚═══════════════════════════════════════════════════════════════════╝")

    # Step 1: Load data (ONCE)
    t0 = time.time()
    logger.info("\n═══ Step 1: Loading Data ═══")
    ds = load_all_data()
    logger.info("Data loaded in %.1fs", time.time() - t0)

    # Step 2: Load Stage 2 sample submission
    stage2_path = DATA_DIR / "SampleSubmissionStage2.csv"
    if not stage2_path.exists():
        logger.error("SampleSubmissionStage2.csv not found at %s", stage2_path)
        return
    sample_sub = pd.read_csv(stage2_path)
    logger.info("Stage 2 sample: %d rows", len(sample_sub))
    parts = sample_sub["ID"].str.split("_", expand=True)
    sample_sub["_season"] = parts[0].astype(int)
    seasons = sorted(sample_sub["_season"].unique())
    logger.info("  Seasons in Stage 2: %s", seasons)

    # Step 3: Build features (ONCE — features are deterministic)
    t0 = time.time()
    logger.info("\n═══ Step 2: Building Features (shared across all seeds) ═══")
    F2_FAMILIES = {"away_neutral"}

    s1_cfg = PrometheusS1Config()
    gine_cfg = GINEConfig()
    aco_cfg = ACOConfig()

    # Build features with default config (features don't depend on model seeds)
    base_cfg = PipelineConfig()
    men_feats = build_team_features(ds, base_cfg.feature, "M",
                                     feature_families=F2_FAMILIES)
    women_feats = build_team_features(ds, base_cfg.feature, "W",
                                       feature_families=F2_FAMILIES)

    from feature_engine import diagnose_feature_quality
    diagnose_feature_quality(men_feats, women_feats, "v2.28b_S2_seedavg")

    season_graphs_m = build_season_graphs(ds, men_feats, "M")
    season_graphs_w = build_season_graphs(ds, women_feats, "W")
    logger.info("Features built in %.1fs", time.time() - t0)

    # Step 4: Load E1 alpha table from Stage 1 artifacts
    logger.info("\n═══ Step 3: Loading Stage 1 Calibration Artifacts ═══")
    alpha_table_e1 = None
    alpha_path = OUTPUT_DIR / "v2.28b_alpha_table_e1.json"
    if alpha_path.exists():
        with open(alpha_path, "r") as f:
            raw = json.load(f)
        alpha_table_e1 = {}
        for key_str, val in raw.items():
            parts_k = key_str.split("_")
            key_tuple = tuple(parts_k)
            alpha_table_e1[key_tuple] = val
        logger.info("  Loaded alpha table from %s (%d bins)", alpha_path, len(alpha_table_e1))
    else:
        logger.warning("  Alpha table not found at %s — E5 will fall back to raw ML preds",
                       alpha_path)

    # Step 5: Per-seed prediction loop
    logger.info("\n═══ Step 4: Multi-Seed Prediction Loop (%d seeds) ═══", n_seeds)

    # Accumulate per-ID prediction arrays: {ID: [p_seed1, p_seed2, ...]}
    men_pred_accum = {}   # ID -> list of floats
    women_pred_accum = {}

    for seed_idx, seed in enumerate(seed_list):
        seed_t0 = time.time()
        logger.info("\n╔══════════════════════════════════════════════════╗")
        logger.info("║  Seed %d/%d: %d%s║",
                    seed_idx + 1, n_seeds, seed,
                    " " * max(1, 38 - len(str(seed_idx + 1)) - len(str(n_seeds)) - len(str(seed))))
        logger.info("╚══════════════════════════════════════════════════╝")

        # Fresh config per seed
        pipeline_cfg = PipelineConfig()
        set_model_seeds(pipeline_cfg, seed, keep_catboost=True)

        for season in seasons:
            season_sub = sample_sub[sample_sub["_season"] == season][["ID", "Pred"]].copy()
            if season_sub.empty:
                continue

            stacker_nonn = None

            # Men
            men_out = predict_season_gender(
                "M", season, season_sub, ds,
                men_feats, season_graphs_m,
                pipeline_cfg, gine_cfg, aco_cfg, s1_cfg,
                stacker_nonn=stacker_nonn,
                alpha_table_e1=alpha_table_e1,
                gate_gamma_e7=1.0,
                gate_gamma_e10=1.0,
                split_seed=seed,
            )
            if men_out is not None:
                men_result, _, _ = men_out
                for _, row in men_result.iterrows():
                    mid = row["ID"]
                    men_pred_accum.setdefault(mid, []).append(float(row["Pred"]))

            # Women
            women_out = predict_season_gender(
                "W", season, season_sub, ds,
                women_feats, season_graphs_w,
                pipeline_cfg, gine_cfg, aco_cfg, s1_cfg,
                stacker_nonn=stacker_nonn,
                alpha_table_e1=alpha_table_e1,
                gate_gamma_e7=1.0,
                gate_gamma_e10=1.0,
                split_seed=seed,
            )
            if women_out is not None:
                women_result, _, _ = women_out
                for _, row in women_result.iterrows():
                    wid = row["ID"]
                    women_pred_accum.setdefault(wid, []).append(float(row["Pred"]))

        seed_elapsed = time.time() - seed_t0
        logger.info("  Seed %d complete in %.1fs", seed, seed_elapsed)

    # Step 6: Average predictions across seeds
    logger.info("\n═══ Step 5: Averaging Predictions Across %d Seeds ═══", n_seeds)

    men_avg_rows = []
    for mid, preds in men_pred_accum.items():
        men_avg_rows.append({"ID": mid, "Pred": np.mean(preds)})
        if len(preds) != n_seeds:
            logger.warning("  Men ID %s has %d preds (expected %d)", mid, len(preds), n_seeds)
    all_men = pd.DataFrame(men_avg_rows) if men_avg_rows else None

    women_avg_rows = []
    for wid, preds in women_pred_accum.items():
        women_avg_rows.append({"ID": wid, "Pred": np.mean(preds)})
        if len(preds) != n_seeds:
            logger.warning("  Women ID %s has %d preds (expected %d)", wid, len(preds), n_seeds)
    all_women = pd.DataFrame(women_avg_rows) if women_avg_rows else None

    if all_men is not None:
        logger.info("  Men: %d IDs averaged (mean=%.4f, std=%.4f, min=%.4f, max=%.4f)",
                    len(all_men), all_men["Pred"].mean(), all_men["Pred"].std(),
                    all_men["Pred"].min(), all_men["Pred"].max())
    if all_women is not None:
        logger.info("  Women: %d IDs averaged (mean=%.4f, std=%.4f, min=%.4f, max=%.4f)",
                    len(all_women), all_women["Pred"].mean(), all_women["Pred"].std(),
                    all_women["Pred"].min(), all_women["Pred"].max())

    # Per-seed spread summary
    all_spreads = []
    for accum in [men_pred_accum, women_pred_accum]:
        for mid, preds in accum.items():
            if len(preds) == n_seeds:
                all_spreads.append(max(preds) - min(preds))
    if all_spreads:
        spread_arr = np.array(all_spreads)
        logger.info("  Per-matchup spread: mean=%.5f, median=%.5f, max=%.5f, p99=%.5f",
                    spread_arr.mean(), np.median(spread_arr),
                    spread_arr.max(), np.percentile(spread_arr, 99))

    # Step 7: Generate submission
    logger.info("\n═══ Step 6: Generating Multi-Seed Averaged Submission ═══")

    sample_clean = sample_sub[["ID", "Pred"]].copy()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    seed_tag = f"seedavg{n_seeds}"
    output_name = f"submission_stage2_prometheus_{seed_tag}_{timestamp}.csv"

    sub_path = generate_submission(
        all_men, all_women, sample_clean, base_cfg, output_name=output_name,
    )

    if sub_path and sub_path.exists():
        summary = submission_summary(sub_path)
        logger.info("\n%s", summary)

        latest = SUBMISSIONS_DIR / f"submission_stage2_prometheus_{seed_tag}.csv"
        shutil.copy2(sub_path, latest)
        logger.info("Latest symlink: %s", latest)

        # Also copy to the standard name for easy Kaggle submission
        standard = SUBMISSIONS_DIR / "submission_stage2_prometheus.csv"
        shutil.copy2(sub_path, standard)
        logger.info("Standard submission: %s", standard)

        df = pd.read_csv(sub_path)
        logger.info("Final row count: %d (expected: %d)", len(df), len(sample_clean))

        logger.info("\n╔═══════════════════════════════════════════════════════════════════╗")
        logger.info("║  PROMETHEUS v2.28b — Stage 2 Multi-Seed Averaged Summary        ║")
        logger.info("╠═══════════════════════════════════════════════════════════════════╣")
        logger.info("║  File: %-55s ║", output_name)
        logger.info("║  Seeds: %-54s ║", ", ".join(str(s) for s in seed_list))
        logger.info("║  Total matchups:  %d%s║", len(df), " " * (48 - len(str(len(df)))))
        parts_df = df["ID"].str.split("_", expand=True)
        team_a = parts_df[1].astype(int)
        n_men = team_a.between(MEN_ID_MIN, MEN_ID_MAX).sum()
        n_women = team_a.between(WOMEN_ID_MIN, WOMEN_ID_MAX).sum()
        logger.info("║  Men's matchups:  %d%s║", n_men, " " * (48 - len(str(n_men))))
        logger.info("║  Women's matchups: %d%s║", n_women, " " * (48 - len(str(n_women))))
        logger.info("║  Pred mean=%.4f  std=%.4f  min=%.4f  max=%.4f        ║",
                     df["Pred"].mean(), df["Pred"].std(),
                     df["Pred"].min(), df["Pred"].max())
        logger.info("║  Pipeline: v2.28b E5 + %d-seed average (variance reduction)    ║", n_seeds)
        logger.info("╚═══════════════════════════════════════════════════════════════════╝")
    else:
        logger.error("Stage 2 multi-seed submission generation failed!")

    total_time = time.time() - total_t0
    logger.info("\n═══ PROMETHEUS v2.28b Stage 2 (%d-seed avg) complete in %.1fs (%.1f min) ═══",
                n_seeds, total_time, total_time / 60)


# ═══════════════════════════════════════════════════════════════════════════════
# Seed Stability Test (v2.28b guardrail)
# ═══════════════════════════════════════════════════════════════════════════════

def set_model_seeds(cfg: PipelineConfig, seed: int, keep_catboost: bool = True):
    """Override stochastic model seeds in-place.

    Varies: RF, ExtraTrees, XGB, LGBM, ElasticNet, LogReg.
    Keeps CatBoost fixed (ordered boosting + Bernoulli bootstrap on small data
    is sensitive to seed changes — per user guidance).

    Parameters
    ----------
    cfg : PipelineConfig
        Pipeline config to mutate in-place.
    seed : int
        New random seed for stochastic models.
    keep_catboost : bool
        If True, CatBoost seed stays at RANDOM_SEED (42).
    """
    cfg.xgb.seed = seed
    cfg.lgbm.seed = seed
    cfg.random_forest.random_state = seed
    cfg.extratrees.random_state = seed
    cfg.elasticnet.random_state = seed
    cfg.logreg.random_state = seed
    if not keep_catboost:
        cfg.catboost.random_seed = seed


def main_seed_stability():
    """Multi-seed stability test for v2.28b.

    Runs the full Stage 1 expanding-window evaluation with multiple random
    seeds for stochastic models (RF, ET, XGB, LGBM). CatBoost seed is fixed.
    Reports per-seed E5 Brier, per-gender breakdown, worst-fold, and
    cross-seed confidence intervals.

    Acceptance criteria:
      - Std dev across seeds ≤ 0.0003 overall
      - Worst-fold swing ≤ 0.0015
      - Per-gender means within ±0.0005
    """
    import sys as _sys

    # Parse seed list from CLI: --seed-stability 42,123,7,2026,314
    seed_list = [42, 123, 7, 2026, 314]  # default
    for i, arg in enumerate(_sys.argv):
        if arg == "--seed-stability" and i + 1 < len(_sys.argv):
            try:
                seed_list = [int(s) for s in _sys.argv[i + 1].split(",")]
            except ValueError:
                pass
            break

    n_seeds = len(seed_list)

    logger.info("╔═══════════════════════════════════════════════════════════════════╗")
    logger.info("║  PROMETHEUS v2.28b — Seed Stability Test                        ║")
    logger.info("║  Seeds: %s%s║",
                str(seed_list), " " * max(0, 52 - len(str(seed_list))))
    logger.info("║  Varies: RF, ET, XGB, LGBM, ElasticNet, LogReg, train/val split ║")
    logger.info("║  Fixed:  CatBoost (seed=42), features, folds, E5 gating          ║")
    logger.info("╚═══════════════════════════════════════════════════════════════════╝")

    total_t0 = time.time()

    # ═══ Deterministic setup (computed ONCE) ═══
    pipeline_cfg = PipelineConfig()
    gine_cfg = GINEConfig()
    aco_cfg = ACOConfig()
    s1_cfg = PrometheusS1Config()

    logger.info("\n═══ Loading Data (once) ═══")
    ds = load_all_data(DATA_DIR)

    from config import MODELS_DIR
    oof_artifact = load_oof_artifact(MODELS_DIR)

    logger.info("\n═══ Building Features (once — F2: Away/Neutral) ═══")
    t0 = time.time()
    F2_FAMILIES = {"away_neutral"}
    men_feats = build_team_features(ds, pipeline_cfg.feature, "M",
                                     feature_families=F2_FAMILIES)
    women_feats = build_team_features(ds, pipeline_cfg.feature, "W",
                                       feature_families=F2_FAMILIES)
    logger.info("  Skipping NN sequences (eliminated since v2.19)")

    season_graphs_m = build_season_graphs(ds, men_feats, "M")
    season_graphs_w = build_season_graphs(ds, women_feats, "W")
    logger.info("Features built in %.1fs", time.time() - t0)

    sample_sub = pd.read_csv(DATA_DIR / "SampleSubmissionStage1.csv")
    parts = sample_sub["ID"].str.split("_", expand=True)
    sample_sub["_season"] = parts[0].astype(int)
    logger.info("Stage 1 sample: %d rows", len(sample_sub))

    # ═══ Seed Loop ═══
    # Columns: seed, e5_mean, e5_men, e5_women, worst_fold, per_fold_dict
    seed_results = []

    for seed_idx, seed in enumerate(seed_list):
        seed_t0 = time.time()
        logger.info("\n" + "═" * 70)
        logger.info("  SEED %d/%d: %d", seed_idx + 1, n_seeds, seed)
        logger.info("═" * 70)

        # Reset config seeds (mutate in-place)
        pipeline_cfg_fresh = PipelineConfig()
        set_model_seeds(pipeline_cfg_fresh, seed, keep_catboost=True)

        all_game_records = []
        brier_results = []

        for season in s1_cfg.stage1_seasons:
            season_sub_filt = sample_sub[sample_sub["_season"] == season][["ID", "Pred"]].copy()
            if season_sub_filt.empty:
                continue

            # Build expanding-window stackers
            men_stacker_nonn = None
            women_stacker_nonn = None
            if oof_artifact is not None:
                men_stacker_nonn = build_expanding_stacker(
                    oof_artifact, "M", season, s1_cfg, exclude_nn=True)
                women_stacker_nonn = build_expanding_stacker(
                    oof_artifact, "W", season, s1_cfg, exclude_nn=True)

            # E1 α-table from prior records
            prior_records = [r for r in all_game_records if r["season"] < season]
            if len(prior_records) >= s1_cfg.e1_bin_min_games:
                alpha_table_e1 = build_alpha_table(
                    prior_records, s1_cfg,
                    alpha_grid=s1_cfg.e1_alpha_grid,
                    bin_min_games=s1_cfg.e1_bin_min_games,
                )
            else:
                alpha_table_e1 = None

            # E7 gamma fit
            gamma_fit_e7 = fit_gate_gamma(
                prior_records, None,
                alpha_table_e1, s1_cfg.e7_gamma_grid,
                clip_low=0.0, clip_high=1.0,
            )
            gate_gamma_e7 = gamma_fit_e7["gamma"]

            # E10 gender-specific gamma
            gamma_fit_e10_m = fit_gate_gamma(
                prior_records, "M",
                alpha_table_e1, s1_cfg.e10_gamma_m_grid,
                clip_low=0.0, clip_high=1.0,
            )
            gamma_fit_e10_w = fit_gate_gamma(
                prior_records, "W",
                alpha_table_e1, s1_cfg.e10_gamma_w_grid,
                clip_low=0.0, clip_high=1.0,
            )

            # Men
            men_out = predict_season_gender(
                "M", season, season_sub_filt, ds,
                men_feats, season_graphs_m,
                pipeline_cfg_fresh, gine_cfg, aco_cfg, s1_cfg,
                stacker_nonn=men_stacker_nonn,
                alpha_table_e1=alpha_table_e1,
                gate_gamma_e7=gate_gamma_e7,
                gate_gamma_e10=gamma_fit_e10_m["gamma"],
                split_seed=seed,
            )
            if men_out is not None:
                _, men_stats, men_records = men_out
                brier_results.append({"season": season, "gender": "M", **men_stats})
                all_game_records.extend(men_records)

            # Women
            women_out = predict_season_gender(
                "W", season, season_sub_filt, ds,
                women_feats, season_graphs_w,
                pipeline_cfg_fresh, gine_cfg, aco_cfg, s1_cfg,
                stacker_nonn=women_stacker_nonn,
                alpha_table_e1=alpha_table_e1,
                gate_gamma_e7=gate_gamma_e7,
                gate_gamma_e10=gamma_fit_e10_w["gamma"],
                split_seed=seed,
            )
            if women_out is not None:
                _, women_stats, women_records = women_out
                brier_results.append({"season": season, "gender": "W", **women_stats})
                all_game_records.extend(women_records)

        # Compute summary for this seed
        sum_e5, total_games = 0.0, 0
        sum_m_e5, total_m = 0.0, 0
        sum_w_e5, total_w = 0.0, 0
        per_fold = {}
        worst_fold_brier = 0.0
        worst_fold_label = ""

        for r in brier_results:
            ng = r.get("n_games", 0)
            be5 = r.get("variant_e5_brier", float("nan"))
            if ng > 0 and not np.isnan(be5):
                label = f"{r['gender']}_{r['season']}"
                per_fold[label] = be5
                sum_e5 += be5 * ng
                total_games += ng
                if be5 > worst_fold_brier:
                    worst_fold_brier = be5
                    worst_fold_label = label
                if r["gender"] == "M":
                    sum_m_e5 += be5 * ng; total_m += ng
                else:
                    sum_w_e5 += be5 * ng; total_w += ng

        e5_mean = sum_e5 / total_games if total_games > 0 else float("nan")
        e5_men = sum_m_e5 / total_m if total_m > 0 else float("nan")
        e5_women = sum_w_e5 / total_w if total_w > 0 else float("nan")

        seed_results.append({
            "seed": seed,
            "e5_mean": e5_mean,
            "e5_men": e5_men,
            "e5_women": e5_women,
            "worst_fold": worst_fold_brier,
            "worst_fold_label": worst_fold_label,
            "per_fold": per_fold,
            "n_games": total_games,
        })

        seed_time = time.time() - seed_t0
        logger.info("  Seed %d: E5=%.4f (M=%.4f, W=%.4f) worst=%.4f (%s) [%.1fs]",
                    seed, e5_mean, e5_men, e5_women, worst_fold_brier,
                    worst_fold_label, seed_time)

    # ═══ Cross-Seed Summary ═══
    logger.info("\n" + "═" * 80)
    logger.info("  SEED STABILITY SUMMARY — PROMETHEUS v2.28b")
    logger.info("═" * 80)

    means = np.array([r["e5_mean"] for r in seed_results])
    mens = np.array([r["e5_men"] for r in seed_results])
    womens = np.array([r["e5_women"] for r in seed_results])
    worsts = np.array([r["worst_fold"] for r in seed_results])

    # Per-seed detail table
    logger.info("\n  %-8s  %10s  %10s  %10s  %10s  %6s  %s",
                "Seed", "E5 Mean", "E5 Men", "E5 Women", "Worst Fold", "Δ vs42", "Worst Label")
    logger.info("  " + "─" * 80)
    base_mean = seed_results[0]["e5_mean"] if seed_results[0]["seed"] == 42 else means[0]
    for r in seed_results:
        delta = r["e5_mean"] - base_mean
        logger.info("  %-8d  %10.4f  %10.4f  %10.4f  %10.4f  %+6.4f  %s",
                    r["seed"], r["e5_mean"], r["e5_men"], r["e5_women"],
                    r["worst_fold"], delta, r["worst_fold_label"])

    # Summary statistics
    logger.info("\n  ── Aggregate ──")
    logger.info("  E5 Mean:  mean=%.4f  std=%.4f  min=%.4f  max=%.4f  range=%.4f",
                means.mean(), means.std(), means.min(), means.max(),
                means.max() - means.min())
    logger.info("  E5 Men:   mean=%.4f  std=%.4f  min=%.4f  max=%.4f  range=%.4f",
                mens.mean(), mens.std(), mens.min(), mens.max(),
                mens.max() - mens.min())
    logger.info("  E5 Women: mean=%.4f  std=%.4f  min=%.4f  max=%.4f  range=%.4f",
                womens.mean(), womens.std(), womens.min(), womens.max(),
                womens.max() - womens.min())
    logger.info("  Worst Fold: mean=%.4f  std=%.4f  min=%.4f  max=%.4f  swing=%.4f",
                worsts.mean(), worsts.std(), worsts.min(), worsts.max(),
                worsts.max() - worsts.min())

    # 95% CI for E5 mean (t-distribution with n-1 df)
    from scipy import stats as sp_stats
    if n_seeds >= 3:
        t_crit = sp_stats.t.ppf(0.975, df=n_seeds - 1)
        se = means.std(ddof=1) / np.sqrt(n_seeds)
        ci_low = means.mean() - t_crit * se
        ci_high = means.mean() + t_crit * se
        logger.info("\n  95%% CI for E5 mean: [%.4f, %.4f]  (t-CI, df=%d)",
                    ci_low, ci_high, n_seeds - 1)

        se_m = mens.std(ddof=1) / np.sqrt(n_seeds)
        ci_m_low = mens.mean() - t_crit * se_m
        ci_m_high = mens.mean() + t_crit * se_m
        logger.info("  95%% CI for Men E5:  [%.4f, %.4f]", ci_m_low, ci_m_high)

        se_w = womens.std(ddof=1) / np.sqrt(n_seeds)
        ci_w_low = womens.mean() - t_crit * se_w
        ci_w_high = womens.mean() + t_crit * se_w
        logger.info("  95%% CI for Women E5: [%.4f, %.4f]", ci_w_low, ci_w_high)

    # Acceptance criteria
    logger.info("\n  ── Acceptance Criteria ──")
    std_ok = means.std() <= 0.0003
    worst_swing_ok = (worsts.max() - worsts.min()) <= 0.0015
    men_range_ok = (mens.max() - mens.min()) <= 0.0005
    women_range_ok = (womens.max() - womens.min()) <= 0.0005

    logger.info("  [%s] Overall std ≤ 0.0003:     %.4f",
                "PASS" if std_ok else "FAIL", means.std())
    logger.info("  [%s] Worst-fold swing ≤ 0.0015: %.4f",
                "PASS" if worst_swing_ok else "FAIL", worsts.max() - worsts.min())
    logger.info("  [%s] Men range ≤ 0.0005:        %.4f",
                "PASS" if men_range_ok else "FAIL", mens.max() - mens.min())
    logger.info("  [%s] Women range ≤ 0.0005:      %.4f",
                "PASS" if women_range_ok else "FAIL", womens.max() - womens.min())

    all_pass = std_ok and worst_swing_ok and men_range_ok and women_range_ok
    logger.info("\n  ══ VERDICT: %s ══",
                "ALL CRITERIA PASSED ✓ — v2.28b is STABLE" if all_pass
                else "SOME CRITERIA FAILED — review needed")

    # Per-fold detail across seeds (optional deep dive)
    all_fold_labels = sorted(set(
        label for r in seed_results for label in r["per_fold"].keys()
    ))
    logger.info("\n  ── Per-Fold Detail ──")
    header = "  %-10s" + "  %8s" * n_seeds + "  %8s  %8s"
    logger.info(header, "Fold", *[f"s={s}" for s in seed_list], "Range", "Std")
    logger.info("  " + "─" * (12 + 10 * n_seeds + 20))
    for fold_label in all_fold_labels:
        vals = [r["per_fold"].get(fold_label, float("nan")) for r in seed_results]
        vals_arr = np.array([v for v in vals if not np.isnan(v)])
        if len(vals_arr) > 0:
            row = "  %-10s" + "  %8.4f" * n_seeds + "  %8.4f  %8.4f"
            logger.info(row, fold_label, *vals,
                        vals_arr.max() - vals_arr.min(), vals_arr.std())

    total_time = time.time() - total_t0
    logger.info("\n═══ Seed stability test complete in %.1fs (%.1f min) ═══",
                total_time, total_time / 60)


if __name__ == "__main__":
    import sys as _sys
    if "--stage2-seedavg" in _sys.argv:
        main_stage2_seedavg()
    elif "--stage2" in _sys.argv:
        main_stage2()
    elif "--seed-stability" in _sys.argv:
        main_seed_stability()
    else:
        main()
