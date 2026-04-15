"""
PROMETHEUS Stage 1 — v2.20 Archetype-Gated ML-Only + Residual Correction
==========================================================================
Building on v2.19's decisive finding (ML-Only Brier=0.1666 beats all),
v2.20 implements:

  1. ML-Only backbone with RESTORED calibration (v2.19 skipped cal)
  2. Per-game prediction CSV export for bin analysis
  3. Archetype-gated residual correction from Variant C (PROM-noNN)
     — only applied in (gender, seed_diff_bin) where C beats A historically
  4. Paired bootstrap CIs for statistical significance
  5. Gender-specific gating (Women may benefit from different bins)

Variants compared each fold:
  A  : ML-Only (calibrated, clipped)
  A' : ML-Only (uncalibrated, clipped) — calibration impact check
  C  : PROMETHEUS-noNN (stacker/fixed-weight, as v2.19)
  D  : ML + archetype-gated residual correction from C

Author  : Taiwo Feyijimi
Date    : March 2026
Version : 2.20 (Archetype-Gated ML-Only + Residual Correction)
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
from sklearn.model_selection import train_test_split

from config import (
    PipelineConfig, RANDOM_SEED, CURRENT_SEASON,
    DATA_DIR, SUBMISSIONS_DIR, OUTPUT_DIR,
    MEN_ID_MIN, MEN_ID_MAX, WOMEN_ID_MIN, WOMEN_ID_MAX,
)
from data_loader import DataStore, load_all_data
from feature_engine import (
    build_team_features, create_training_data, create_prediction_pairs,
)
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

    # v2.20: Archetype gating settings
    gate_min_games: int = 8        # minimum games in bin to trust gate
    gate_shrinkage: float = 0.5    # shrinkage on residual (conservative)
    gate_brier_threshold: float = 0.0  # C must beat A by this much per game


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
# v2.20: Archetype Binning & Gating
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


def build_gating_table(
    game_records: List[Dict],
    cfg: PrometheusS1Config,
) -> Dict[str, Dict]:
    """Build a gating table from historical per-game prediction records.

    For each (gender, seed_diff_bin) combination, determine whether
    Variant C beats Variant A and by how much.

    Returns
    -------
    dict: {(gender, bin_name): {"use_c": bool, "alpha": float, ...}}
    """
    bins = defaultdict(lambda: {"sq_err_a": [], "sq_err_c": []})

    for rec in game_records:
        key = (rec["gender"], rec["seed_diff_bin"])
        sq_a = (rec["pred_a"] - rec["label"]) ** 2
        sq_c = (rec["pred_c"] - rec["label"]) ** 2
        bins[key]["sq_err_a"].append(sq_a)
        bins[key]["sq_err_c"].append(sq_c)

    gate_table = {}
    for key, data in bins.items():
        n = len(data["sq_err_a"])
        brier_a = float(np.mean(data["sq_err_a"]))
        brier_c = float(np.mean(data["sq_err_c"]))
        delta = brier_c - brier_a  # negative = C is better

        use_c = (n >= cfg.gate_min_games
                 and delta < -cfg.gate_brier_threshold)

        if use_c and brier_a > 0:
            raw_alpha = min(abs(delta) / brier_a, 1.0)
            alpha = cfg.gate_shrinkage * raw_alpha
            alpha = min(alpha, 0.6)
        else:
            alpha = 0.0

        gate_table[key] = {
            "use_c": use_c,
            "alpha": float(alpha),
            "n_games": n,
            "brier_a": float(brier_a),
            "brier_c": float(brier_c),
            "delta": float(delta),
        }

    return gate_table


def apply_gating(
    ml_preds: np.ndarray,
    vc_preds: np.ndarray,
    seed_diffs: np.ndarray,
    gender: str,
    gate_table: Dict,
    cfg: PrometheusS1Config,
) -> np.ndarray:
    """Apply archetype-gated residual correction.

    p_final = p_ML + alpha * (p_C - p_ML) in bins where C wins.
    """
    result = ml_preds.copy()
    n_gated = 0

    for i in range(len(ml_preds)):
        sd_bin = compute_seed_diff_bin(seed_diffs[i])
        key = (gender, sd_bin)
        if key in gate_table and gate_table[key]["use_c"]:
            alpha = gate_table[key]["alpha"]
            result[i] = ml_preds[i] + alpha * (vc_preds[i] - ml_preds[i])
            n_gated += 1

    result = np.clip(result, cfg.clip_low, cfg.clip_high)

    if n_gated > 0:
        logger.info("    Gating applied: %d/%d matchups corrected (%.1f%%)",
                    n_gated, len(ml_preds), 100 * n_gated / len(ml_preds))
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# v2.20: Paired Bootstrap Confidence Intervals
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

    v2.20: Also returns per-game squared errors for paired bootstrap CI.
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
    aco_preds: np.ndarray,
    seed_diffs: np.ndarray,
    seeds_a: np.ndarray,
    seeds_b: np.ndarray,
) -> List[Dict]:
    """Collect per-game prediction records for tournament games only.

    v2.20: Returns list of dicts for gating analysis and CSV export.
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
                "team_a": team_a,
                "team_b": team_b,
                "label": label,
                "pred_a": float(ml_preds[idx]),
                "pred_c": float(vc_preds[idx]),
                "pred_aco": float(aco_preds[idx]),
                "seed_a": float(seeds_a[idx]),
                "seed_b": float(seeds_b[idx]),
                "seed_diff": float(seed_diffs[idx]),
                "seed_diff_bin": compute_seed_diff_bin(seed_diffs[idx]),
                "confidence_bin": compute_confidence_bin(ml_preds[idx]),
            })

    return records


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
    gate_table: Optional[Dict] = None,
) -> Optional[Tuple[pd.DataFrame, Dict, List[Dict]]]:
    """Generate predictions for one gender in one season.

    v2.20: ML-Only (calibrated) as backbone + gated residual from C.
    Returns (result_df, stats_dict, game_records_list).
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

    # ╔════════════════════════════════════════════════╗
    # ║  Pipeline 1: ML Ensemble (with calibration)    ║
    # ╚════════════════════════════════════════════════╝
    X_train, y_train, train_seasons, _mids = create_training_data(
        ds, team_features, gender,
        seasons=list(range(train_start, season)),
    )

    ml_preds = np.full(n_pairs, 0.5, dtype=np.float32)
    ml_preds_uncal = np.full(n_pairs, 0.5, dtype=np.float32)
    individual_aligned = {}

    if not X_train.empty:
        # v2.20 FIX: Split 80/20 to restore calibration (v2.19 passed no val data)
        X_tr, X_cal, y_tr, y_cal = train_test_split(
            X_train, y_train, test_size=0.20, random_state=RANDOM_SEED,
        )

        ensemble = MarchMadnessEnsemble(pipeline_cfg, gender=gender)
        ensemble.train(X_tr, y_tr, X_cal, y_cal)

        X_pred, pred_template = create_prediction_pairs(
            team_features, gender_sub, season=season,
        )

        if not X_pred.empty:
            if ensemble.feature_names_:
                for col in ensemble.feature_names_:
                    if col not in X_pred.columns:
                        X_pred[col] = 0.0
                X_pred = X_pred[ensemble.feature_names_]

            # Stage A: raw weighted blend (no calibration)
            raw_blend = ensemble._raw_predict(X_pred)
            # Stage B: post-calibration
            if ensemble.calibrator is not None:
                post_cal = ensemble.calibrator.predict(raw_blend)
            else:
                post_cal = raw_blend
            # Stage C: clipped
            post_clip = np.clip(
                post_cal,
                pipeline_cfg.ensemble.clip_low,
                pipeline_cfg.ensemble.clip_high,
            )

            # Align calibrated to full template
            cal_lookup = dict(zip(pred_template["ID"].values, post_clip))
            ml_preds = np.array(
                [cal_lookup.get(mid, 0.5) for mid in template["ID"].values],
                dtype=np.float32,
            )

            # Also store uncalibrated for impact check
            uncal_clip = np.clip(raw_blend,
                                 pipeline_cfg.ensemble.clip_low,
                                 pipeline_cfg.ensemble.clip_high)
            uncal_lookup = dict(zip(pred_template["ID"].values, uncal_clip))
            ml_preds_uncal = np.array(
                [uncal_lookup.get(mid, 0.5) for mid in template["ID"].values],
                dtype=np.float32,
            )

            # Per-model predictions for ablation
            individual_preds = ensemble.predict_individual(X_pred)
            for mname, mpreds in individual_preds.items():
                m_lookup = dict(zip(pred_template["ID"].values, mpreds))
                individual_aligned[mname] = np.array(
                    [m_lookup.get(mid, 0.5) for mid in template["ID"].values],
                    dtype=np.float32,
                )

            cal_T_str = ""
            if ensemble.calibrator is not None and hasattr(ensemble.calibrator, '_T'):
                cal_T_str = f", T={ensemble.calibrator._T:.4f}"
            logger.info("    ML: %d preds (mean=%.4f, cal=%s%s)",
                        len(post_clip), post_clip.mean(),
                        ensemble._calibration_method, cal_T_str)
    else:
        logger.warning("    ML: No training data for %s < %d", gender, season)

    # ╔════════════════════════════════════╗
    # ║  v2.20: NN Eliminated              ║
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
    # ║  v2.20: Compute Variant C (PROMETHEUS-noNN) for gating        ║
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
    # ║  v2.20: Collect per-game records for CSV & gating              ║
    # ╚════════════════════════════════════════════════════════════════╝
    game_records = collect_tournament_game_records(
        template, ds, gender, season,
        ml_preds, vc_preds, aco_preds,
        seed_diffs, seeds_a, seeds_b,
    )

    # ╔════════════════════════════════════════════════════════════════╗
    # ║  v2.20: Apply Gating (if gate_table from earlier folds)        ║
    # ╚════════════════════════════════════════════════════════════════╝
    if gate_table is not None:
        gated_preds = apply_gating(
            ml_preds, vc_preds, seed_diffs, gender, gate_table, s1_cfg,
        )
    else:
        gated_preds = ml_preds.copy()

    gated_clipped = np.clip(gated_preds, s1_cfg.clip_low, s1_cfg.clip_high)
    elapsed = time.time() - t0

    # ╔════════════════════════════════════════════════════════════════╗
    # ║  Brier Comparison: A (cal) vs A' (uncal) vs C vs D (Gated)    ║
    # ╚════════════════════════════════════════════════════════════════╝
    va_result = template.copy()
    va_result["Pred"] = np.clip(ml_preds, s1_cfg.clip_low, s1_cfg.clip_high)
    va_stats = compute_brier_on_tourney(va_result, ds, gender, season)

    va_uncal_result = template.copy()
    va_uncal_result["Pred"] = ml_preds_uncal
    va_uncal_stats = compute_brier_on_tourney(va_uncal_result, ds, gender, season)

    vc_result = template.copy()
    vc_result["Pred"] = np.clip(vc_preds, s1_cfg.clip_low, s1_cfg.clip_high)
    vc_stats = compute_brier_on_tourney(vc_result, ds, gender, season)

    vd_result = template.copy()
    vd_result["Pred"] = gated_clipped
    vd_stats = compute_brier_on_tourney(vd_result, ds, gender, season)

    # ── Log Comparison Table ──
    logger.info("")
    logger.info("  ╔══════════════════════════════════════════════════════════════╗")
    logger.info("  ║  v2.20 Brier Comparison: %s %d                               ║", gender, season)
    logger.info("  ╠══════════════════════════════════════════════════════════════╣")
    logger.info("  ║  %-24s  %8s  %6s  %8s  ║", "Variant", "Brier", "Games", "Acc")
    logger.info("  ║  ──────────────────────────────────────────────────────    ║")

    for vname, vstats in [
        ("A: ML-Only (cal)", va_stats),
        ("A': ML-Only (uncal)", va_uncal_stats),
        ("C: PROM-noNN", vc_stats),
        ("D: ML+Gated", vd_stats),
    ]:
        if vstats["n_games"] > 0:
            logger.info("  ║  %-24s  %8.4f  %6d  %6.1f%%    ║",
                        vname, vstats["brier"], vstats["n_games"],
                        vstats["accuracy"] * 100)

    if va_stats["n_games"] > 0:
        logger.info("  ║  ──────────────────────────────────────────────────────    ║")
        logger.info("  ║  Deltas vs A (ML-cal):                                    ║")
        if va_uncal_stats["n_games"] > 0:
            d_cal = va_uncal_stats["brier"] - va_stats["brier"]
            logger.info("  ║    Cal effect (A'-A):          %+.4f                    ║", d_cal)
        if vc_stats["n_games"] > 0:
            d_c = vc_stats["brier"] - va_stats["brier"]
            logger.info("  ║    C vs A:                     %+.4f                    ║", d_c)
        if vd_stats["n_games"] > 0:
            d_d = vd_stats["brier"] - va_stats["brier"]
            logger.info("  ║    D vs A (Gated):             %+.4f                    ║", d_d)

    logger.info("  ╚══════════════════════════════════════════════════════════════╝")
    logger.info("  %s %d completed in %.1fs", gender, season, elapsed)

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
            logger.info("      %-18s Brier=%.4f  Acc=%.1f%%  (vs A %+.4f)",
                        mname, mbrier, macc * 100, delta)

    # Return D (gated) as primary submission, include all stats
    combined_stats = {
        **vd_stats,
        "variant_a_brier": va_stats.get("brier", float("nan")),
        "variant_a_uncal_brier": va_uncal_stats.get("brier", float("nan")),
        "variant_c_brier": vc_stats.get("brier", float("nan")),
        "variant_d_brier": vd_stats.get("brier", float("nan")),
    }
    return vd_result, combined_stats, game_records


def main():
    """Generate Stage 1 submission with archetype-gated ML-Only backbone."""
    logger.info("╔═══════════════════════════════════════════════════════════════╗")
    logger.info("║  PROMETHEUS v2.20 — Archetype-Gated ML-Only + Residual       ║")
    logger.info("║  ML backbone + calibration restored + gated C corrections    ║")
    logger.info("║  Seasons 2022-2025, Gender-Specific, Bootstrap CI            ║")
    logger.info("╚═══════════════════════════════════════════════════════════════╝")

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
    # ║  v2.20: Expanding-Window Gated Prediction                        ║
    # ║  For each season S: build gate from records of seasons < S,      ║
    # ║  then predict S with gating applied.                             ║
    # ╚═══════════════════════════════════════════════════════════════════╝

    logger.info("\n═══ Step 4: Expanding-Window Gated Predictions ═══")
    all_game_records = []
    all_men_preds = []
    all_women_preds = []
    brier_results = []

    for season in s1_cfg.stage1_seasons:
        logger.info("\n╔══════════════════════════════════════════╗")
        logger.info("║  Season %d — v2.20 Gated Prediction       ║", season)
        logger.info("╚══════════════════════════════════════════╝")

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

        # v2.20: Build gate table from all game records from prior seasons
        prior_records = [r for r in all_game_records if r["season"] < season]
        if len(prior_records) >= s1_cfg.gate_min_games:
            gate_table = build_gating_table(prior_records, s1_cfg)
            active_gates = sum(1 for v in gate_table.values() if v["use_c"])
            logger.info("  Gate table: %d bins, %d active (from %d prior games)",
                        len(gate_table), active_gates, len(prior_records))
        else:
            gate_table = None
            logger.info("  Gate table: not enough prior games (%d < %d)",
                        len(prior_records), s1_cfg.gate_min_games)

        # Men
        men_out = predict_season_gender(
            "M", season, season_sub, ds,
            men_feats, season_graphs_m,
            pipeline_cfg, gine_cfg, aco_cfg, s1_cfg,
            stacker_nonn=men_stacker_nonn,
            gate_table=gate_table,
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
            gate_table=gate_table,
        )
        if women_out is not None:
            women_result, women_stats, women_records = women_out
            all_women_preds.append(women_result)
            brier_results.append({"season": season, "gender": "W", **women_stats})
            all_game_records.extend(women_records)

    # ╔═══════════════════════════════════════════════════════════════════╗
    # ║  v2.20: Export Per-Game Predictions CSV                          ║
    # ╚═══════════════════════════════════════════════════════════════════╝
    if all_game_records:
        csv_path = OUTPUT_DIR / "v2.20_per_game_predictions.csv"
        csv_df = pd.DataFrame(all_game_records)
        csv_df.to_csv(csv_path, index=False, float_format="%.6f")
        logger.info("\nPer-game predictions saved: %s (%d games)", csv_path, len(csv_df))

        # Save final gate table (from all seasons)
        final_gate = build_gating_table(all_game_records, s1_cfg)
        gate_path = OUTPUT_DIR / "v2.20_gate_table.json"
        gate_json = {f"{k[0]}_{k[1]}": v for k, v in final_gate.items()}
        with open(gate_path, "w") as f:
            json.dump(gate_json, f, indent=2)
        logger.info("Gate table saved: %s", gate_path)

    # ╔═══════════════════════════════════════════════════════════════════╗
    # ║  v2.20: Paired Bootstrap CIs                                     ║
    # ╚═══════════════════════════════════════════════════════════════════╝
    if all_game_records:
        logger.info("\n═══ Paired Bootstrap Confidence Intervals ═══")

        sq_a_all = np.array([(r["pred_a"] - r["label"]) ** 2 for r in all_game_records])
        sq_c_all = np.array([(r["pred_c"] - r["label"]) ** 2 for r in all_game_records])

        # A vs C overall: is PROM-noNN different from ML-Only?
        ci_ac = paired_bootstrap_ci(sq_a_all, sq_c_all)
        logger.info("  A vs C (C-A):  delta=%.4f  95%%CI=[%.4f, %.4f]  p=%.4f  n=%d",
                    ci_ac["mean_delta"], ci_ac["ci_low"], ci_ac["ci_high"],
                    ci_ac["p_value"], ci_ac["n_games"])

        # Per-gender bootstrap
        for g in ["M", "W"]:
            g_recs = [r for r in all_game_records if r["gender"] == g]
            if len(g_recs) >= 20:
                g_sq_a = np.array([(r["pred_a"] - r["label"]) ** 2 for r in g_recs])
                g_sq_c = np.array([(r["pred_c"] - r["label"]) ** 2 for r in g_recs])
                ci_g = paired_bootstrap_ci(g_sq_a, g_sq_c)
                logger.info("  %s A vs C: delta=%.4f  95%%CI=[%.4f, %.4f]  p=%.4f  n=%d",
                            g, ci_g["mean_delta"], ci_g["ci_low"], ci_g["ci_high"],
                            ci_g["p_value"], ci_g["n_games"])

    # ╔═══════════════════════════════════════════════════════════════════╗
    # ║  v2.20: Brier Summary Report                                     ║
    # ╚═══════════════════════════════════════════════════════════════════╝
    if brier_results:
        logger.info("\n╔═══════════════════════════════════════════════════════════════════════════╗")
        logger.info("║           PROMETHEUS v2.20 — Brier Summary Report                        ║")
        logger.info("╠═══════════════════════════════════════════════════════════════════════════╣")
        logger.info("║  %-10s  %10s  %10s  %10s  %10s  %6s  ║",
                     "Fold", "A:ML-cal", "A':ML-uncal", "C:PROM-noNN", "D:Gated", "Games")
        logger.info("║  ─────────────────────────────────────────────────────────────────────   ║")

        sum_a, sum_au, sum_c, sum_d = 0.0, 0.0, 0.0, 0.0
        total_games = 0

        for r in brier_results:
            label = f"{r['gender']}_{r['season']}"
            ng = r.get("n_games", 0)
            ba = r.get("variant_a_brier", float("nan"))
            bau = r.get("variant_a_uncal_brier", float("nan"))
            bc = r.get("variant_c_brier", float("nan"))
            bd = r.get("variant_d_brier", float("nan"))
            if ng > 0:
                logger.info("║  %-10s  %10.4f  %10.4f  %10.4f  %10.4f  %6d  ║",
                             label, ba, bau, bc, bd, ng)
                sum_a += ba * ng
                sum_au += bau * ng
                sum_c += bc * ng
                sum_d += bd * ng
                total_games += ng

        if total_games > 0:
            mean_a = sum_a / total_games
            mean_au = sum_au / total_games
            mean_c = sum_c / total_games
            mean_d = sum_d / total_games
            logger.info("║  ─────────────────────────────────────────────────────────────────────   ║")
            logger.info("║  %-10s  %10.4f  %10.4f  %10.4f  %10.4f  %6d  ║",
                         "MEAN", mean_a, mean_au, mean_c, mean_d, total_games)
            logger.info("║  ─────────────────────────────────────────────────────────────────────   ║")

            best_name, best_val = min(
                [("A:ML-cal", mean_a), ("A':ML-uncal", mean_au),
                 ("C:PROM-noNN", mean_c), ("D:Gated", mean_d)],
                key=lambda x: x[1],
            )
            logger.info("║  Best: %s (%.4f)                                                     ║",
                         best_name, best_val)
            logger.info("║  Cal effect (A'-A) = %+.4f  |  Gate effect (D-A) = %+.4f              ║",
                         mean_au - mean_a, mean_d - mean_a)

        logger.info("╚═══════════════════════════════════════════════════════════════════════════╝")

    # ╔═══════════════════════════════════════════════════════════════════╗
    # ║  v2.20: Gate Table Analysis                                      ║
    # ╚═══════════════════════════════════════════════════════════════════╝
    if all_game_records:
        final_gate = build_gating_table(all_game_records, s1_cfg)
        logger.info("\n═══ Archetype Gate Table (all %d games) ═══", len(all_game_records))
        logger.info("  %-6s  %-14s  %6s  %8s  %8s  %8s  %6s",
                    "Gender", "Bin", "Games", "Brier_A", "Brier_C", "Delta", "Gate?")
        logger.info("  " + "─" * 70)
        for key in sorted(final_gate.keys()):
            g = final_gate[key]
            logger.info("  %-6s  %-14s  %6d  %8.4f  %8.4f  %+8.4f  %6s",
                        key[0], key[1], g["n_games"],
                        g["brier_a"], g["brier_c"], g["delta"],
                        "YES" if g["use_c"] else "no")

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
    logger.info("\n═══ PROMETHEUS v2.20 Stage 1 complete in %.1fs (%.1f min) ═══",
                total_time, total_time / 60)


if __name__ == "__main__":
    main()
