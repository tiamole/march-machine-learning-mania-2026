#!/usr/bin/env python3
"""
generate_stage2_v318.py — v3.18 Stage 2 Submission Generator
=============================================================
Lock: v3.18 champion (Combined v2 = 0.161609 on new data)

Architecture:
  v3.0.3 (strength-pillar ML) + v3.5 (GNN margin) blended with
  disagreement-gated routing using locked v3.18 parameters.

Pipeline:
  Phase 1 — v3.0.3 predictions + backtesting (deterministic, once)
  Phase 2 — Replicate loop: v3.5 GNN historical + 2026 deploy + blend
  Phase 3 — Rank replicates by backtest Brier, select top-K
  Phase 4 — Average top-K predictions → final submission CSV

Usage:
    py generate_stage2_v318.py                     # 5 reps, avg top-3
    py generate_stage2_v318.py -K 3 --top-k 2     # 3 reps, avg top-2
    py generate_stage2_v318.py -K 1 --top-k 1     # single run (legacy)
"""

import argparse
import json
import logging
import sys
import time
import types
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

warnings.filterwarnings("ignore", category=FutureWarning)

# ─── torch._dynamo workaround ────────────────────────────────────────────────
if not hasattr(sys.modules.get("torch", None), "_dynamo"):
    _stub = types.ModuleType("torch._dynamo")
    _stub.config = types.SimpleNamespace(suppress_errors=True)
    _stub.disable = lambda fn=None, recursive=True, wrapping=False: (
        fn if fn is not None else (lambda f: f)
    )
    _stub.is_compiling = lambda: False
    _stub.graph_break = lambda: None
    _stub.allow_in_graph = lambda fn: fn
    _stub.assume_constant_result = lambda fn: fn
    _stub.mark_dynamic = lambda *a, **kw: None
    _stub.mark_static = lambda *a, **kw: None
    sys.modules.setdefault("torch._dynamo", _stub)
    sys.modules.setdefault("torch._dynamo.config", _stub.config)

import torch

import v3_strength_first as v30
import v35_gnn_topo as v35

# ═══════════════════════════════════════════════════════════════════════════════
# Configuration — locked v3.18 parameters
# ═══════════════════════════════════════════════════════════════════════════════

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

CLIP_LO, CLIP_HI = 0.02, 0.98
EVAL_START_SEASON = 2008

# Men
MEN_SEEDS = [7, 42, 314, 137, 2026, 555, 999]
MEN_LATE_DAY_CUTOFF = 110
MEN_PATIENCE = 8
MEN_CUTOFFS = (0.4, 1.2)
MEN_K0 = 100
MEN_TAU = 10
MEN_D0_CAP = 0.20
MEN_D1_FLOOR = 0.85
MEN_D2_FLOOR = 0.80

# Women
WOMEN_SEEDS = [7, 42, 314]
WOMEN_PATIENCE = 8
WOMEN_CUTOFFS = (0.4, 1.2)
WOMEN_K0 = 100
WOMEN_TAU = 6
WOMEN_D2_CEIL = 0.20

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("v318_deploy")


# ═══════════════════════════════════════════════════════════════════════════════
# Blend Helpers (from v318_conservative.py — locked, do not modify)
# ═══════════════════════════════════════════════════════════════════════════════

def logit_blend(p1, p2, alpha):
    l1 = logit(np.clip(p1, 0.001, 0.999))
    l2 = logit(np.clip(p2, 0.001, 0.999))
    return expit(alpha * l1 + (1 - alpha) * l2)


def _fit_alpha_weighted(p30_arr, p35_arr, labels, weights):
    best_a, best_b = 1.0, 1e9
    w_sum = weights.sum()
    if w_sum < 1e-12:
        return 0.5
    for a in np.arange(0.0, 1.01, 0.02):
        bp = logit_blend(p30_arr, p35_arr, a)
        b = np.sum(weights * (bp - labels) ** 2) / w_sum
        if b < best_b:
            best_b = b
            best_a = a
    return best_a


def _disagreement_bin(d, cutoffs):
    for i, c in enumerate(cutoffs):
        if d <= c:
            return i
    return len(cutoffs)


def _time_weights(seasons_arr, season_max, tau):
    return np.exp((seasons_arr - season_max) / tau)


# ═══════════════════════════════════════════════════════════════════════════════
# v3.5 Deploy: Historical Backtesting + 2026 Predictions
# ═══════════════════════════════════════════════════════════════════════════════

def run_v35_deploy(v35_data, gender, matchup_pairs, season=2026,
                   seeds=None, patience=8, deterministic=True,
                   late_day_cutoff=None, tourney_reweight=False):
    """Run v3.5 GNN pipeline: historical backtesting + 2026 deployment.

    Returns:
        v35_results: dict w/ "results" key (LOOCV-calibrated per-season preds)
        global_s: float, fitted margin→prob scale for deployment
        deploy_probs: ndarray, 2026 matchup probabilities
        deploy_valid: bool ndarray, True if GNN prediction available
    """
    prefix = "m" if gender == "M" else "w"
    reg_compact = v35_data[f"{prefix}_reg"]
    tourney_compact = v35_data[f"{prefix}_tourney"]

    if seeds is None:
        seeds = [7, 42, 314]

    tourney_seasons = sorted(tourney_compact["Season"].unique())
    eval_seasons = [s for s in tourney_seasons
                    if s >= EVAL_START_SEASON and s != 2020]

    log.info("  %s v3.5: %d seeds, patience=%d, cutoff=%s, reweight=%s",
             gender, len(seeds), patience, late_day_cutoff, tourney_reweight)

    # ── Phase 1: Historical GNN training ─────────────────────────────
    season_data = {}
    n_done = 0
    n_total = len([s for s in tourney_seasons if s != 2020])

    for s in tourney_seasons:
        if s == 2020:
            continue

        graph_data, t2i, i2t, e_margins, e_days = v35.build_season_graph(
            reg_compact, s)
        if graph_data is None:
            continue

        s_seeds = seeds if s in eval_seasons else [42]

        all_m = []
        for sd in s_seeds:
            model = v35.train_gnn_margin(
                graph_data.clone(), e_margins, e_days, seed=sd,
                hidden_dim=v35.HIDDEN_DIM, n_layers=v35.N_LAYERS,
                dropout=v35.DROPOUT, patience=patience,
                deterministic=deterministic,
                late_day_cutoff=late_day_cutoff,
                tourney_reweight=tourney_reweight)
            m_pred, labels, gids = v35.predict_tournament_margin(
                model, graph_data, t2i,
                tourney_compact[tourney_compact["Season"] == s])
            all_m.append(m_pred)
            del model

        if not all_m or len(all_m[0]) == 0:
            continue

        avg_margins = np.mean(all_m, axis=0)
        season_data[s] = {
            "margins": avg_margins,
            "labels": labels,
            "game_ids": gids,
        }
        n_done += 1
        if n_done % 10 == 0:
            log.info("    Phase 1: %d/%d seasons done", n_done, n_total)

    log.info("    Phase 1 complete: %d seasons", len(season_data))

    # ── Compute global_s ─────────────────────────────────────────────
    all_seasons_sorted = sorted(season_data.keys())
    all_m_flat = np.concatenate([season_data[s]["margins"]
                                 for s in all_seasons_sorted])
    all_l_flat = np.concatenate([season_data[s]["labels"]
                                 for s in all_seasons_sorted])
    global_s = v35.fit_margin_scale(all_m_flat, all_l_flat)
    log.info("    %s global_s (deploy): %.4f", gender, global_s)

    # ── Phase 2: LOOCV-calibrated results (for alpha fitting) ────────
    results = []
    for val_s in eval_seasons:
        if val_s not in season_data:
            continue

        other_m, other_l = [], []
        for s in all_seasons_sorted:
            if s == val_s:
                continue
            other_m.extend(season_data[s]["margins"].tolist())
            other_l.extend(season_data[s]["labels"].tolist())

        if len(other_m) < 30:
            s_cal = 8.0
        else:
            s_cal = v35.fit_margin_scale(
                np.array(other_m), np.array(other_l))

        raw_margins = season_data[val_s]["margins"]
        probs = expit(raw_margins / max(s_cal, 0.1))
        probs = np.clip(probs, CLIP_LO, CLIP_HI)

        results.append({
            "season": val_s,
            "preds": probs,
            "labels": season_data[val_s]["labels"],
            "game_ids": season_data[val_s]["game_ids"],
            "n": len(probs),
        })

    v35_results = {"results": results}

    # ── Phase 3: 2026 deployment ─────────────────────────────────────
    log.info("    Training 2026 GNN models (%d seeds)...", len(seeds))

    graph_data_2026, t2i_2026, _, e_margins_2026, e_days_2026 = \
        v35.build_season_graph(reg_compact, season)

    if graph_data_2026 is None:
        log.warning("    No 2026 graph data — falling back to 0.5")
        n = len(matchup_pairs)
        return v35_results, global_s, np.full(n, 0.5), np.zeros(n, dtype=bool)

    log.info("    2026 graph: %d teams, %d edges",
             graph_data_2026.x.shape[0], graph_data_2026.edge_index.shape[1])

    # Train GNN models on 2026 season
    models = []
    for sd in seeds:
        model = v35.train_gnn_margin(
            graph_data_2026.clone(), e_margins_2026, e_days_2026, seed=sd,
            hidden_dim=v35.HIDDEN_DIM, n_layers=v35.N_LAYERS,
            dropout=v35.DROPOUT, patience=patience,
            deterministic=deterministic,
            late_day_cutoff=late_day_cutoff,
            tourney_reweight=tourney_reweight)
        models.append(model)

    # Encode once per model for efficiency
    all_embeddings = []
    for model in models:
        model.eval()
        with torch.no_grad():
            emb = model.encode(graph_data_2026)
        all_embeddings.append(emb)

    # Predict all submission matchups
    deploy_margins = np.zeros(len(matchup_pairs))
    deploy_valid = np.ones(len(matchup_pairs), dtype=bool)
    n_missing = 0

    for i, (team_a, team_b) in enumerate(matchup_pairs):
        if team_a not in t2i_2026 or team_b not in t2i_2026:
            deploy_valid[i] = False
            n_missing += 1
            continue

        model_margins = []
        for model, emb in zip(models, all_embeddings):
            h_a = emb[t2i_2026[team_a]]
            h_b = emb[t2i_2026[team_b]]
            with torch.no_grad():
                cat_ab = torch.cat([h_a, h_b]).unsqueeze(0)
                cat_ba = torch.cat([h_b, h_a]).unsqueeze(0)
                m_ab = model.margin_head(cat_ab).item()
                m_ba = model.margin_head(cat_ba).item()
            m = (m_ab - m_ba) / 2.0
            model_margins.append(m)

        deploy_margins[i] = np.mean(model_margins)

    if n_missing > 0:
        log.info("    %d matchups missing from GNN graph (will use v30 only)",
                 n_missing)

    deploy_probs = np.where(
        deploy_valid,
        expit(deploy_margins / max(global_s, 0.1)),
        0.5
    )
    deploy_probs = np.clip(deploy_probs, CLIP_LO, CLIP_HI)

    # Cleanup
    for model in models:
        del model
    for emb in all_embeddings:
        del emb

    return v35_results, global_s, deploy_probs, deploy_valid


# ═══════════════════════════════════════════════════════════════════════════════
# Deployment Blend Alpha Fitting
# ═══════════════════════════════════════════════════════════════════════════════

def fit_deploy_alphas(matched, gender):
    """Fit deployment blend alphas on ALL matched historical predictions.

    Unlike LOOCV (which holds out one season), this fits on the entire
    dataset for forward deployment. Uses time-weighted fitting +
    disagreement binning + locked v3.18 caps/floors.
    """
    if gender == "M":
        cutoffs = list(MEN_CUTOFFS)
        k0 = MEN_K0
        tau = MEN_TAU
    else:
        cutoffs = list(WOMEN_CUTOFFS)
        k0 = WOMEN_K0
        tau = WOMEN_TAU

    n_bins = len(cutoffs) + 1

    # Augment with disagreement bins
    augmented = []
    for m in matched:
        season, p30, p35, lab, gid = m
        z30 = logit(np.clip(p30, 0.001, 0.999))
        z35 = logit(np.clip(p35, 0.001, 0.999))
        d = abs(z30 - z35)
        bi = _disagreement_bin(d, cutoffs)
        augmented.append((season, p30, p35, lab, gid, bi, d))

    all_seasons = np.array([a[0] for a in augmented], dtype=float)
    season_max = float(max(all_seasons))
    tw = _time_weights(all_seasons, season_max, tau)

    p30_all = np.array([a[1] for a in augmented])
    p35_all = np.array([a[2] for a in augmented])
    lab_all = np.array([a[3] for a in augmented])

    alpha_global = _fit_alpha_weighted(p30_all, p35_all, lab_all, tw)

    alpha_bins = {}
    bin_labels = []
    for bi in range(n_bins):
        if bi == 0:
            bl = f"D0(≤{cutoffs[0]:.2f})"
        elif bi < len(cutoffs):
            bl = f"D{bi}({cutoffs[bi-1]:.2f}-{cutoffs[bi]:.2f})"
        else:
            bl = f"D{bi}(>{cutoffs[-1]:.2f})"
        bin_labels.append(bl)

        idx = np.array([j for j, a in enumerate(augmented) if a[5] == bi])
        n_bin = len(idx)

        if n_bin >= 15:
            p30_b = p30_all[idx]
            p35_b = p35_all[idx]
            lab_b = lab_all[idx]
            tw_b = tw[idx]
            alpha_hat = _fit_alpha_weighted(p30_b, p35_b, lab_b, tw_b)
            lam = n_bin / (n_bin + k0)
            a_bin = lam * alpha_hat + (1 - lam) * alpha_global
        else:
            a_bin = alpha_global

        # Apply locked caps/floors
        if gender == "M":
            if bi == 0:
                a_bin = min(a_bin, MEN_D0_CAP)
            if bi == 1:
                a_bin = max(a_bin, MEN_D1_FLOOR)
            if bi == 2:
                a_bin = max(a_bin, MEN_D2_FLOOR)
        if gender == "W" and bi == n_bins - 1:
            a_bin = min(a_bin, WOMEN_D2_CEIL)

        alpha_bins[bi] = a_bin

    log.info("    Deploy alphas: global=%.3f | %s",
             alpha_global,
             " | ".join(f"{bin_labels[bi]}={alpha_bins[bi]:.3f}"
                        for bi in range(n_bins)))

    return alpha_bins


# ═══════════════════════════════════════════════════════════════════════════════
# Apply Blend to 2026 Predictions
# ═══════════════════════════════════════════════════════════════════════════════

def apply_deploy_blend(v30_probs, v35_probs, v35_valid, alpha_bins, gender):
    """Apply disagreement-gated blend to 2026 predictions.

    For matchups where v35 is unavailable, use v30-only (alpha=1.0).
    """
    cutoffs = list(MEN_CUTOFFS if gender == "M" else WOMEN_CUTOFFS)

    blended = np.empty_like(v30_probs)

    for i in range(len(v30_probs)):
        if not v35_valid[i]:
            blended[i] = v30_probs[i]
            continue

        p30 = v30_probs[i]
        p35 = v35_probs[i]

        z30 = logit(np.clip(p30, 0.001, 0.999))
        z35 = logit(np.clip(p35, 0.001, 0.999))
        d = abs(z30 - z35)
        bi = _disagreement_bin(d, cutoffs)
        alpha = alpha_bins[bi]

        blended[i] = expit(alpha * z30 + (1 - alpha) * z35)

    blended = np.clip(blended, CLIP_LO, CLIP_HI)
    return blended


# ═══════════════════════════════════════════════════════════════════════════════
# Backtest Brier Helper (for replicate ranking)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_backtest_brier(matched, alpha_bins, gender):
    """Compute blended Brier score on historical matched data for ranking."""
    cutoffs = list(MEN_CUTOFFS if gender == "M" else WOMEN_CUTOFFS)
    total_brier = 0.0
    n = 0
    for season, p30, p35, label, gid in matched:
        z30 = logit(np.clip(p30, 0.001, 0.999))
        z35 = logit(np.clip(p35, 0.001, 0.999))
        d = abs(z30 - z35)
        bi = _disagreement_bin(d, cutoffs)
        alpha = alpha_bins[bi]
        blended = expit(alpha * z30 + (1 - alpha) * z35)
        blended = np.clip(blended, CLIP_LO, CLIP_HI)
        total_brier += (blended - label) ** 2
        n += 1
    return total_brier / n if n > 0 else 1.0


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="v3.18 Stage 2 Submission Generator")
    parser.add_argument("--replicates", "-K", type=int, default=5,
                        help="Number of replicates to run (default: 5)")
    parser.add_argument("--top-k", type=int, default=3,
                        help="Average top-K replicates by backtest Brier "
                             "(default: 3)")
    args = parser.parse_args()

    N_REPS = args.replicates
    TOP_K = min(args.top_k, N_REPS)

    t0 = time.time()

    log.info("=" * 70)
    log.info("  v3.18 Stage 2 Submission Generator")
    log.info("  Architecture: v3.0.3 + v3.5 GNN + disagreement-gated blend")
    log.info("  Replicates: %d | Top-K averaging: %d", N_REPS, TOP_K)
    log.info("=" * 70)

    # ── Load data (once) ──────────────────────────────────────────────
    log.info("Loading data...")
    v30_data = v30.load_data()
    v35_data = v35.load_data()

    stage2_sub = pd.read_csv(DATA_DIR / "SampleSubmissionStage2.csv")
    log.info("Stage 2 template: %d matchups", len(stage2_sub))

    # Parse matchups
    ids = stage2_sub["ID"].str.split("_", expand=True)
    sub_df = pd.DataFrame({
        "ID": stage2_sub["ID"],
        "Season": ids[0].astype(int),
        "TeamA": ids[1].astype(int),
        "TeamB": ids[2].astype(int),
    })
    sub_df["Gender"] = np.where(sub_df["TeamA"] < 2000, "M", "W")

    for g in ["M", "W"]:
        n = (sub_df["Gender"] == g).sum()
        log.info("  %s matchups: %d", g, n)

    # ══════════════════════════════════════════════════════════════════
    # v3.0.3 — deterministic, run once
    # ══════════════════════════════════════════════════════════════════
    log.info("")
    log.info("Phase 1: v3.0.3 predictions + backtesting (deterministic)...")

    v30_deploy_data = {k: v for k, v in v30_data.items()}
    v30_deploy_data["sample_sub"] = stage2_sub

    v30_sub_path = OUTPUT_DIR / "v30_stage2_raw.csv"
    v30_sub_df = v30.generate_submission(v30_deploy_data,
                                         output_path=v30_sub_path)
    v30_preds_map = dict(zip(v30_sub_df["ID"], v30_sub_df["Pred"]))
    log.info("  v3.0.3 deploy predictions: %d matchups", len(v30_preds_map))

    # v30 historical backtesting (deterministic, once per gender)
    v30_hist_cache = {}
    for gender in ["M", "W"]:
        log.info("  [%s] v3.0.3 backtesting...", gender)
        v30_hist_cache[gender] = v30.evaluate_expanding_window(v30_data, gender)

    # ══════════════════════════════════════════════════════════════════
    # Per-gender setup (once)
    # ══════════════════════════════════════════════════════════════════
    gender_setup = {}
    for gender in ["M", "W"]:
        gender_sub = sub_df[sub_df["Gender"] == gender]
        matchup_pairs = list(zip(
            gender_sub["TeamA"].values.tolist(),
            gender_sub["TeamB"].values.tolist()))
        matchup_ids = gender_sub["ID"].values
        v30_deploy_probs = np.array(
            [v30_preds_map.get(sid, 0.5) for sid in matchup_ids])
        gender_setup[gender] = {
            "matchup_pairs": matchup_pairs,
            "matchup_ids": matchup_ids,
            "v30_deploy_probs": v30_deploy_probs,
        }

    # ══════════════════════════════════════════════════════════════════
    # Replicate loop — v3.5 GNN (stochastic) + blend
    # ══════════════════════════════════════════════════════════════════
    replicate_data = []

    for rep in range(N_REPS):
        log.info("")
        log.info("=" * 70)
        log.info("  REPLICATE %d / %d", rep + 1, N_REPS)
        log.info("=" * 70)

        rep_predictions = {}
        rep_brier = {}
        rep_metadata = {}

        for gender in ["M", "W"]:
            log.info("")
            log.info("  [%s] Rep %d — v3.5 GNN + blend", gender, rep + 1)

            setup = gender_setup[gender]

            # Run v3.5 (stochastic — varies per replicate)
            if gender == "M":
                v35_results, global_s, v35_deploy_probs, v35_valid = \
                    run_v35_deploy(
                        v35_data, gender, setup["matchup_pairs"],
                        season=2026,
                        seeds=MEN_SEEDS, patience=MEN_PATIENCE,
                        deterministic=True,
                        late_day_cutoff=MEN_LATE_DAY_CUTOFF,
                        tourney_reweight=True)
            else:
                v35_results, global_s, v35_deploy_probs, v35_valid = \
                    run_v35_deploy(
                        v35_data, gender, setup["matchup_pairs"],
                        season=2026,
                        seeds=WOMEN_SEEDS, patience=WOMEN_PATIENCE,
                        deterministic=True)

            # Match historical + fit deploy alphas
            matched = v35.match_predictions(
                v30_hist_cache[gender], v35_results)
            alpha_bins = fit_deploy_alphas(matched, gender)

            # Backtest Brier for replicate ranking
            brier = compute_backtest_brier(matched, alpha_bins, gender)
            rep_brier[gender] = brier
            log.info("    [%s] Rep %d backtest Brier: %.6f (%d games)",
                     gender, rep + 1, brier, len(matched))

            # Blend 2026 predictions
            blended = apply_deploy_blend(
                setup["v30_deploy_probs"], v35_deploy_probs, v35_valid,
                alpha_bins, gender)

            for sid, prob in zip(setup["matchup_ids"], blended):
                rep_predictions[sid] = float(prob)

            # Stats
            bp = np.array([rep_predictions[sid]
                           for sid in setup["matchup_ids"]])
            log.info("    [%s] Pred stats: mean=%.4f std=%.4f",
                     gender, bp.mean(), bp.std())
            log.info("    [%s] GNN coverage: %d / %d (%.1f%%)",
                     gender, v35_valid.sum(), len(v35_valid),
                     100.0 * v35_valid.sum() / len(v35_valid))

            rep_metadata[gender] = {
                "global_s": float(global_s),
                "deploy_alphas": {str(k): float(v)
                                  for k, v in alpha_bins.items()},
                "backtest_brier": float(brier),
                "n_gnn_valid": int(v35_valid.sum()),
            }

        combined_brier = (rep_brier["M"] + rep_brier["W"]) / 2.0
        log.info("")
        log.info("  Rep %d combined Brier: %.6f (M=%.6f, W=%.6f)",
                 rep + 1, combined_brier, rep_brier["M"], rep_brier["W"])

        replicate_data.append({
            "predictions": rep_predictions,
            "brier_m": rep_brier["M"],
            "brier_w": rep_brier["W"],
            "combined_brier": combined_brier,
            "metadata": rep_metadata,
        })

    # ══════════════════════════════════════════════════════════════════
    # Rank replicates + select top-K
    # ══════════════════════════════════════════════════════════════════
    log.info("")
    log.info("=" * 70)
    log.info("  REPLICATE RANKING")
    log.info("=" * 70)

    ranked_indices = sorted(range(N_REPS),
                            key=lambda i: replicate_data[i]["combined_brier"])

    for rank, idx in enumerate(ranked_indices):
        rd = replicate_data[idx]
        marker = " <-- selected" if rank < TOP_K else ""
        log.info("  Rank %d: Rep %d — combined=%.6f "
                 "(M=%.6f W=%.6f)%s",
                 rank + 1, idx + 1, rd["combined_brier"],
                 rd["brier_m"], rd["brier_w"], marker)

    top_k_indices = ranked_indices[:TOP_K]

    # ══════════════════════════════════════════════════════════════════
    # Average top-K predictions
    # ══════════════════════════════════════════════════════════════════
    log.info("")
    if TOP_K == 1:
        log.info("  Strategy: best single replicate (Rep %d)",
                 top_k_indices[0] + 1)
    else:
        log.info("  Strategy: average top-%d replicates (%s)",
                 TOP_K,
                 ", ".join(f"Rep {i+1}" for i in top_k_indices))

    final_predictions = {}
    all_ids = stage2_sub["ID"].values
    for sid in all_ids:
        vals = [replicate_data[i]["predictions"][sid]
                for i in top_k_indices]
        final_predictions[sid] = float(
            np.clip(np.mean(vals), CLIP_LO, CLIP_HI))

    # ══════════════════════════════════════════════════════════════════
    # Write final submission
    # ══════════════════════════════════════════════════════════════════
    result = stage2_sub.copy()
    result["Pred"] = result["ID"].map(final_predictions)

    # Validate
    n_rows = len(result)
    assert n_rows == len(stage2_sub), \
        f"Row count mismatch: {n_rows} vs {len(stage2_sub)}"
    assert result["Pred"].between(0, 1).all(), "Predictions out of range"
    assert not result["Pred"].isna().any(), "NaN predictions found"
    assert (result["Pred"] >= CLIP_LO).all(), \
        f"Predictions below clip floor {CLIP_LO}"
    assert (result["Pred"] <= CLIP_HI).all(), \
        f"Predictions above clip ceiling {CLIP_HI}"

    if TOP_K == 1:
        tag = f"rep{top_k_indices[0]+1}"
    else:
        tag = f"avgTop{TOP_K}"
    output_path = OUTPUT_DIR / f"submission_v318_{tag}.csv"
    result.to_csv(output_path, index=False)

    elapsed = time.time() - t0

    log.info("")
    log.info("=" * 70)
    log.info("  SUBMISSION SAVED: %s", output_path)
    log.info("  Strategy: %s (from %d replicates)",
             f"avg-top-{TOP_K}" if TOP_K > 1 else "best-single", N_REPS)
    log.info("  Selected: %s",
             ", ".join(f"Rep {i+1}" for i in top_k_indices))
    log.info("  Rows: %d", n_rows)
    log.info("  Pred: mean=%.4f std=%.4f min=%.4f max=%.4f",
             result["Pred"].mean(), result["Pred"].std(),
             result["Pred"].min(), result["Pred"].max())
    log.info("  Time: %.1f min (%.0f sec)", elapsed / 60, elapsed)
    log.info("=" * 70)

    # Save metadata
    meta_path = OUTPUT_DIR / f"submission_v318_{tag}_meta.json"
    with open(meta_path, "w") as f:
        json.dump({
            "version": "v3.18",
            "strategy": f"avg-top-{TOP_K}" if TOP_K > 1 else "best-single",
            "n_replicates": N_REPS,
            "top_k": TOP_K,
            "selected_replicates": [i + 1 for i in top_k_indices],
            "replicate_scores": [
                {"rep": i + 1,
                 "combined_brier":
                     replicate_data[i]["combined_brier"],
                 "M_brier": replicate_data[i]["brier_m"],
                 "W_brier": replicate_data[i]["brier_w"]}
                for i in range(N_REPS)
            ],
            "architecture":
                "v3.0.3 + v3.5 GNN + disagreement-gated blend",
            "men_seeds": MEN_SEEDS,
            "women_seeds": WOMEN_SEEDS,
            "clipping": [CLIP_LO, CLIP_HI],
            "n_rows": n_rows,
            "elapsed_seconds": round(elapsed, 1),
        }, f, indent=2)
    log.info("  Metadata: %s", meta_path)


if __name__ == "__main__":
    main()
