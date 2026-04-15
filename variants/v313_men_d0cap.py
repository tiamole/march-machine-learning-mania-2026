"""
v3.13 — Men D0 Cap + D1 Floor (Combined Asymmetric Routing)
=============================================================
Based on v3.12 diagnostics (combined=0.1629, wash vs v3.9=0.1627).

v3.12 proved:
  1. Men v2 is dominated by D0 (139/268 = 52% of games).
  2. In D0, v35 beats v30: 0.2178 vs 0.2200 (GNN edge = 0.0022).
  3. v3.12 D0 α ≈ 0.308 → still 31% v30, not enough v35.
  4. D1 floor works (blend ≈ v30 there), D2 is irrelevant (8 games).

v3.13 strategy:
  A. Men D0 CAP (ceiling): α ≤ cap forces MORE GNN in agreement bin.
     Grid: {0.20, 0.25, 0.30}.
     Applied AFTER shrinkage via min() so it truly clamps.
  B. Men D1 FLOOR: α ≥ 0.85 in mid-disagreement (keep v30 advantage).
     Fixed, not gridded.
  C. Men D2: α ≥ 0.80 (irrelevant for v2 but keeps it sensible).
  D. Men: cuts=(0.4,1.2), k0=100, τ=10 all fixed.
  E. Women frozen exactly as v3.9.

Primary metric: Men v2 Brier (2022-2025).
Success criterion: M v2 ≤ 0.1880 (≥0.0005 vs v3.9 0.1886).

Usage:
  py v313_men_d0cap.py --eval-only
"""

import argparse
import logging
import sys
import types
import warnings
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize_scalar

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

# ─── Project ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"

CLIP_LO, CLIP_HI = 0.02, 0.98
EVAL_START_SEASON = 2008

# ─── v3.13 hyperparameters ───────────────────────────────────────────────────
# Women: frozen as v3.9
TAU_W = 6
WOMEN_D2_ALPHA_CEIL = 0.20
WOMEN_CUTOFF_GRID = [(0.4, 1.2), (0.5, 1.5)]
WOMEN_K0_GRID = [100, 150, 250]

# Men: fixed D1 floor + D2 floor, grid D0 cap only
MEN_TAU = 10
MEN_K0 = 100
MEN_CUTOFFS = (0.4, 1.2)
MEN_D0_CAP_GRID = [0.20, 0.25, 0.30]  # cap α from above in D0
MEN_D1_FLOOR = 0.85                     # fixed from v3.12 best
MEN_D2_FLOOR = 0.80                     # fixed (irrelevant for v2)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("v313")


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def logit_blend(p1, p2, alpha):
    l1 = logit(np.clip(p1, 0.001, 0.999))
    l2 = logit(np.clip(p2, 0.001, 0.999))
    return expit(alpha * l1 + (1 - alpha) * l2)


def _fit_alpha_weighted(p30_arr, p35_arr, labels, weights):
    """Grid-search α minimising WEIGHTED Brier on given data."""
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


def _manual_log_loss(y_true, y_pred):
    p = np.clip(y_pred, 1e-15, 1 - 1e-15)
    return -np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))


def measure_diversity(matched):
    p30 = np.array([m[1] for m in matched])
    p35 = np.array([m[2] for m in matched])
    l30 = logit(np.clip(p30, 0.001, 0.999))
    l35 = logit(np.clip(p35, 0.001, 0.999))
    return np.corrcoef(l30, l35)[0, 1]


def _time_weights(seasons_arr, season_max, tau):
    """Exponential decay weights: recent seasons matter more."""
    return np.exp((seasons_arr - season_max) / tau)


# ═══════════════════════════════════════════════════════════════════════════════
# Disagreement-Gated α with Recency Weighting
# ═══════════════════════════════════════════════════════════════════════════════

def _disagreement_bin(d, cutoffs):
    """Map absolute logit disagreement to bin index."""
    for i, c in enumerate(cutoffs):
        if d <= c:
            return i
    return len(cutoffs)


def evaluate_blend(matched, gender, cutoffs, k0, tau, d0_cap_m=None):
    """LOOCV disagreement-gated α with recency weighting + raw-N shrinkage.

    v3.13 Men routing:
      - D0 CAP: α ≤ d0_cap_m (force more GNN where it wins)
      - D1 FLOOR: α ≥ 0.85 (keep v30 where it wins)
      - D2 FLOOR: α ≥ 0.80
    All applied AFTER shrinkage so they truly clamp.
    Women D2 ceiling kept.
    """
    n_bins = len(cutoffs) + 1
    bin_labels = []
    for i in range(n_bins):
        if i == 0:
            bin_labels.append(f"D0(≤{cutoffs[0]:.2f})")
        elif i < len(cutoffs):
            bin_labels.append(f"D{i}({cutoffs[i-1]:.2f}-{cutoffs[i]:.2f})")
        else:
            bin_labels.append(f"D{i}(>{cutoffs[-1]:.2f})")

    seasons = sorted(set(m[0] for m in matched))
    season_results = []

    # Precompute per-game disagreement + bin
    augmented = []
    for m in matched:
        season, p30, p35, lab, gid = m
        z30 = logit(np.clip(p30, 0.001, 0.999))
        z35 = logit(np.clip(p35, 0.001, 0.999))
        d = abs(z30 - z35)
        bi = _disagreement_bin(d, cutoffs)
        augmented.append((season, p30, p35, lab, gid, bi, d))

    for val_s in seasons:
        other = [a for a in augmented if a[0] != val_s]
        val_games = [a for a in augmented if a[0] == val_s]

        if not val_games or len(other) < 60:
            alpha_fallback = 0.90 if gender == "M" else 0.95
            p30 = np.array([g[1] for g in val_games])
            p35 = np.array([g[2] for g in val_games])
            lab = np.array([g[3] for g in val_games])
            bp = logit_blend(p30, p35, alpha_fallback)
            bp = np.clip(bp, CLIP_LO, CLIP_HI)
            season_results.append({
                "season": val_s,
                "blend_brier": np.mean((bp - lab) ** 2),
                "v30_brier": np.mean((p30 - lab) ** 2),
                "v35_brier": np.mean((p35 - lab) ** 2),
                "ll": _manual_log_loss(lab, bp),
                "n": len(val_games),
                "alpha_global": alpha_fallback,
                "alpha_bins": {bl: alpha_fallback for bl in bin_labels},
            })
            continue

        # Compute time-decay weights for fitting data
        other_seasons = np.array([o[0] for o in other], dtype=float)
        season_max = float(max(s for s in seasons if s != val_s))
        tw = _time_weights(other_seasons, season_max, tau)

        # Step 1: α_global with time-decay weighting
        p30_all = np.array([o[1] for o in other])
        p35_all = np.array([o[2] for o in other])
        lab_all = np.array([o[3] for o in other])
        alpha_global = _fit_alpha_weighted(p30_all, p35_all, lab_all, tw)

        # Step 2: α̂(bin) with time-decay weighting + shrinkage
        alpha_bins = {}
        for bi in range(n_bins):
            idx = [j for j, o in enumerate(other) if o[5] == bi]
            n_bin = len(idx)
            if n_bin >= 15:
                p30_b = np.array([other[j][1] for j in idx])
                p35_b = np.array([other[j][2] for j in idx])
                lab_b = np.array([other[j][3] for j in idx])
                tw_b = tw[idx]
                alpha_hat = _fit_alpha_weighted(p30_b, p35_b, lab_b, tw_b)
                # Raw-N shrinkage (not n_eff — avoids bin collapse)
                lam = n_bin / (n_bin + k0)
                a_bin = lam * alpha_hat + (1 - lam) * alpha_global
            else:
                a_bin = alpha_global

            # ── Men asymmetric routing (all AFTER shrinkage) ────────
            if gender == "M":
                # D0 CAP: force more GNN (lower α) where v35 wins
                if bi == 0 and d0_cap_m is not None:
                    a_bin = min(a_bin, d0_cap_m)
                # D1 FLOOR: keep v30 dominance in mid-disagreement
                if bi == 1:
                    a_bin = max(a_bin, MEN_D1_FLOOR)
                # D2 FLOOR: keep v30 in high-disagreement (small n)
                if bi == 2:
                    a_bin = max(a_bin, MEN_D2_FLOOR)

            # Women D2 hard ceiling: lock GNN advantage
            if gender == "W" and bi == n_bins - 1:
                a_bin = min(a_bin, WOMEN_D2_ALPHA_CEIL)

            alpha_bins[bin_labels[bi]] = a_bin

        # Step 3: Apply per-game α
        p30_arr = np.array([g[1] for g in val_games])
        p35_arr = np.array([g[2] for g in val_games])
        lab_arr = np.array([g[3] for g in val_games])
        bin_arr = np.array([g[5] for g in val_games])

        alpha_per_game = np.array([alpha_bins[bin_labels[b]] for b in bin_arr])

        # Vectorised logit blend
        l30 = logit(np.clip(p30_arr, 0.001, 0.999))
        l35 = logit(np.clip(p35_arr, 0.001, 0.999))
        bp = expit(alpha_per_game * l30 + (1 - alpha_per_game) * l35)
        bp = np.clip(bp, CLIP_LO, CLIP_HI)

        brier_blend = np.mean((bp - lab_arr) ** 2)
        brier_v30 = np.mean((p30_arr - lab_arr) ** 2)
        brier_v35 = np.mean((p35_arr - lab_arr) ** 2)
        ll_blend = _manual_log_loss(lab_arr, bp)

        season_results.append({
            "season": val_s, "blend_brier": brier_blend,
            "v30_brier": brier_v30, "v35_brier": brier_v35,
            "ll": ll_blend, "n": len(val_games),
            "alpha_global": alpha_global,
            "alpha_bins": alpha_bins,
        })

    return season_results


def _score_config(season_results):
    """Return (v2_brier, full_brier, recent_brier) from season results."""
    def _window(lo, hi):
        sub = [r for r in season_results if lo <= r["season"] <= hi]
        if not sub:
            return 1.0
        n = sum(r["n"] for r in sub)
        return sum(r["blend_brier"] * r["n"] for r in sub) / n

    return _window(2022, 2025), _window(2008, 2025), _window(2015, 2025)


# ═══════════════════════════════════════════════════════════════════════════════
# Grid Search — Gender-Specific
# ═══════════════════════════════════════════════════════════════════════════════

def grid_search_men(matched):
    """Men grid: D0_cap (3 configs).
    D1 floor=0.85 and D2 floor=0.80 fixed. Sorted by v2 Brier.
    """
    cutoffs = list(MEN_CUTOFFS)
    configs = MEN_D0_CAP_GRID
    log.info("  M grid search: %d configs (D0_cap), "
             "τ=%d k0=%d cuts=%s D1_floor=%.2f D2_floor=%.2f",
             len(configs), MEN_TAU, MEN_K0, MEN_CUTOFFS,
             MEN_D1_FLOOR, MEN_D2_FLOOR)

    results_list = []
    for d0_cap in configs:
        sr = evaluate_blend(matched, "M", cutoffs, MEN_K0, MEN_TAU,
                            d0_cap_m=d0_cap)
        v2, full, recent = _score_config(sr)
        results_list.append({
            "d0_cap": d0_cap,
            "cutoffs": tuple(cutoffs),
            "v2_brier": v2, "full_brier": full,
            "recent_brier": recent, "sr": sr,
        })

    results_list.sort(key=lambda x: x["v2_brier"])
    best = results_list[0]

    log.info("  M grid search results (all %d by v2 window):", len(configs))
    for r in results_list:
        log.info("    D0_cap=%.2f => v2=%.4f recent=%.4f full=%.4f",
                 r["d0_cap"],
                 r["v2_brier"], r["recent_brier"], r["full_brier"])

    return best, results_list


def grid_search_women(matched):
    """Women grid: cutoffs × k0 (frozen as v3.9). Sorted by v2 Brier."""
    configs = list(product(WOMEN_CUTOFF_GRID, WOMEN_K0_GRID))
    log.info("  W grid search: %d configs (cutoffs × k0)", len(configs))

    results_list = []
    for cutoffs, k0 in configs:
        sr = evaluate_blend(matched, "W", list(cutoffs), k0, TAU_W)
        v2, full, recent = _score_config(sr)
        results_list.append({
            "cutoffs": cutoffs, "k0": k0,
            "v2_brier": v2, "full_brier": full,
            "recent_brier": recent, "sr": sr,
        })

    results_list.sort(key=lambda x: x["v2_brier"])
    best = results_list[0]

    log.info("  W grid search results (top 5 by v2 window):")
    for r in results_list[:5]:
        log.info("    cuts=%s k0=%d => v2=%.4f recent=%.4f full=%.4f",
                 r["cutoffs"], r["k0"],
                 r["v2_brier"], r["recent_brier"], r["full_brier"])

    return best, results_list


# ═══════════════════════════════════════════════════════════════════════════════
# Diagnostic Reporting
# ═══════════════════════════════════════════════════════════════════════════════

def report_window(season_results, label, lo_year, hi_year, gender):
    subset = [r for r in season_results if lo_year <= r["season"] <= hi_year]
    if not subset:
        return None, None
    n = sum(r["n"] for r in subset)
    blend = sum(r["blend_brier"] * r["n"] for r in subset) / n
    v30 = sum(r["v30_brier"] * r["n"] for r in subset) / n
    log.info("  %s %s: blend=%.4f v30=%.4f delta=%+.4f (n=%d)",
             gender, label, blend, v30, blend - v30, n)
    return blend, v30


def report_disagree_bins(matched, cutoffs, gender, lo_year=None, hi_year=None):
    """Report v30 vs v35 Brier by disagreement bin, optionally filtered."""
    n_bins = len(cutoffs) + 1
    for bi in range(n_bins):
        games = []
        for m in matched:
            season, p30, p35, lab, _ = m
            if lo_year and season < lo_year:
                continue
            if hi_year and season > hi_year:
                continue
            z30 = logit(np.clip(p30, 0.001, 0.999))
            z35 = logit(np.clip(p35, 0.001, 0.999))
            d = abs(z30 - z35)
            if _disagreement_bin(d, cutoffs) == bi:
                games.append((p30, p35, lab))
        if not games:
            continue
        p30 = np.array([g[0] for g in games])
        p35 = np.array([g[1] for g in games])
        lab = np.array([g[2] for g in games])
        b30 = np.mean((p30 - lab) ** 2)
        b35 = np.mean((p35 - lab) ** 2)
        if bi == 0:
            tag = f"D0(≤{cutoffs[0]:.2f})"
        elif bi < len(cutoffs):
            tag = f"D{bi}({cutoffs[bi-1]:.2f}-{cutoffs[bi]:.2f})"
        else:
            tag = f"D{bi}(>{cutoffs[-1]:.2f})"
        yr_tag = ""
        if lo_year or hi_year:
            yr_tag = f" [{lo_year or '?'}-{hi_year or '?'}]"
        log.info("    %s %s%s: v30=%.4f v35=%.4f n=%d delta=%+.4f",
                 gender, tag, yr_tag, b30, b35, len(games), b35 - b30)


def report_blend_per_bin_v2(best_sr, matched, cutoffs, gender):
    """Sanity check: per-bin blended Brier + mean α for v2 window (Men)."""
    if gender != "M":
        return
    log.info("  === Men v2-window per-bin sanity check ===")
    n_bins = len(cutoffs) + 1
    bin_labels = []
    for i in range(n_bins):
        if i == 0:
            bin_labels.append(f"D0(≤{cutoffs[0]:.2f})")
        elif i < len(cutoffs):
            bin_labels.append(f"D{i}({cutoffs[i-1]:.2f}-{cutoffs[i]:.2f})")
        else:
            bin_labels.append(f"D{i}(>{cutoffs[-1]:.2f})")

    v2_sr = [r for r in best_sr if 2022 <= r["season"] <= 2025]
    if not v2_sr:
        return

    for bi, bl in enumerate(bin_labels):
        vals = [r["alpha_bins"].get(bl) for r in v2_sr if bl in r["alpha_bins"]]
        avg_a = np.mean(vals) if vals else float("nan")

        bin_games = []
        for m in matched:
            season, p30, p35, lab, _ = m
            if not (2022 <= season <= 2025):
                continue
            z30 = logit(np.clip(p30, 0.001, 0.999))
            z35 = logit(np.clip(p35, 0.001, 0.999))
            d = abs(z30 - z35)
            if _disagreement_bin(d, cutoffs) == bi:
                bp = logit_blend(np.array([p30]), np.array([p35]), avg_a)[0]
                bp = np.clip(bp, CLIP_LO, CLIP_HI)
                bin_games.append((p30, p35, lab, bp))

        if not bin_games:
            continue
        p30a = np.array([g[0] for g in bin_games])
        p35a = np.array([g[1] for g in bin_games])
        laba = np.array([g[2] for g in bin_games])
        bpa = np.array([g[3] for g in bin_games])
        b30 = np.mean((p30a - laba) ** 2)
        b35 = np.mean((p35a - laba) ** 2)
        b_blend = np.mean((bpa - laba) ** 2)
        log.info("    %s: n=%d avg_α=%.3f | v30=%.4f v35=%.4f blend=%.4f",
                 bl, len(bin_games), avg_a, b30, b35, b_blend)


def report_alpha_by_era(season_results, gender, cutoffs):
    """Report per-bin α in old vs recent eras."""
    n_bins = len(cutoffs) + 1
    bin_labels = []
    for i in range(n_bins):
        if i == 0:
            bin_labels.append(f"D0(≤{cutoffs[0]:.2f})")
        elif i < len(cutoffs):
            bin_labels.append(f"D{i}({cutoffs[i-1]:.2f}-{cutoffs[i]:.2f})")
        else:
            bin_labels.append(f"D{i}(>{cutoffs[-1]:.2f})")

    for label, lo, hi in [("old (2008-2019)", 2008, 2019),
                           ("recent (2021-2025)", 2021, 2025)]:
        sub = [r for r in season_results if lo <= r["season"] <= hi]
        if not sub:
            continue
        for bl in bin_labels:
            vals = [r["alpha_bins"].get(bl) for r in sub
                    if bl in r["alpha_bins"]]
            if vals:
                avg = np.mean(vals)
                log.info("    %s %s %s: avg_α=%.3f (n_seasons=%d)",
                         gender, label, bl, avg, len(vals))


def log_season_detail(season_results, gender):
    for r in season_results:
        alpha_str = " ".join(f"{k}:{v:.2f}" for k, v in r["alpha_bins"].items())
        log.info("  %s %d: blend=%.4f | v30=%.4f | v35=%.4f | "
                 "glob_a=%.2f | %s | n=%d",
                 gender, r["season"], r["blend_brier"],
                 r["v30_brier"], r["v35_brier"],
                 r["alpha_global"], alpha_str, r["n"])


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    import v3_strength_first as v30
    import v35_gnn_topo as v35

    log.info("Loading data...")
    v35_data = v35.load_data()
    v30_data = v30.load_data()
    log.info("Data loaded.")
    log.info("v3.13 config: Men D0_cap grid=%s, D1_floor=%.2f, D2_floor=%.2f, "
             "τ=%d, k0=%d, cuts=%s",
             MEN_D0_CAP_GRID, MEN_D1_FLOOR, MEN_D2_FLOOR,
             MEN_TAU, MEN_K0, MEN_CUTOFFS)
    log.info("  Women frozen: τ_W=%d, D2_ceil=%.2f, cuts=%s, k0=%s",
             TAU_W, WOMEN_D2_ALPHA_CEIL, WOMEN_CUTOFF_GRID, WOMEN_K0_GRID)

    combined_v313_sum, combined_v35_sum, combined_v30_sum = 0.0, 0.0, 0.0
    combined_games = 0

    for gender in ["M", "W"]:
        log.info("=" * 60)
        log.info("[%s] Running v3.0.3...", gender)
        v30_results = v30.evaluate_expanding_window(v30_data, gender)
        log.info("[%s] v3.0.3 done.", gender)

        log.info("[%s] Running v3.5 (GNN margin + topo)...", gender)
        v35_results = v35.evaluate_v35(v35_data, gender)
        log.info("[%s] v3.5 done.", gender)

        # Match predictions
        v30_map = {}
        for sr in v30_results["season_results"]:
            for i, gid in enumerate(sr["game_ids"]):
                v30_map[gid] = (sr["preds"][i], sr["labels"][i], sr["season"])

        matched = []
        for sr in v35_results["results"]:
            for i, gid in enumerate(sr["game_ids"]):
                if gid in v30_map:
                    p30, lab, season = v30_map[gid]
                    p35 = sr["preds"][i]
                    matched.append((season, p30, p35, lab, gid))

        log.info("  Matched %d games across %d seasons",
                 len(matched), len(set(m[0] for m in matched)))

        if not matched:
            continue

        corr = measure_diversity(matched)
        log.info("  Logit correlation v30 vs v35: %.4f", corr)

        # ── v3.5 pooled-α reference ─────────────────────────────────
        log.info("[%s] v3.5 pooled-α blend (reference)...", gender)
        v35_pooled = v35.evaluate_blend_pooled(matched, gender)
        v35_pool_brier = None
        if v35_pooled:
            total_p = sum(r["n"] for r in v35_pooled)
            v35_pool_brier = sum(r["blend_brier"] * r["n"]
                                  for r in v35_pooled) / total_p
            log.info("  %s v3.5 pooled blend: %.4f (n=%d)",
                     gender, v35_pool_brier, total_p)

        # ── v3.13 grid search (gender-specific) ─────────────────────
        if gender == "M":
            log.info("[M] v3.13 Men grid search (D0_cap)...")
            best, all_configs = grid_search_men(matched)
            best_cuts = list(best["cutoffs"])
            log.info("[M] Best config: D0_cap=%.2f cuts=%s",
                     best["d0_cap"], best["cutoffs"])
        else:
            log.info("[W] v3.13 Women grid search (frozen as v3.9)...")
            best, all_configs = grid_search_women(matched)
            best_cuts = list(best["cutoffs"])
            log.info("[W] Best config: cuts=%s k0=%d",
                     best["cutoffs"], best["k0"])

        best_sr = best["sr"]

        # Per-season detail for best
        log.info("[%s] v3.13 best per-season detail:", gender)
        log_season_detail(best_sr, gender)

        # Aggregate
        total = sum(r["n"] for r in best_sr)
        v313_brier = sum(r["blend_brier"] * r["n"] for r in best_sr) / total
        v30_brier = sum(r["v30_brier"] * r["n"] for r in best_sr) / total

        log.info("  %s OVERALL: v313_blend=%.4f | v30=%.4f | games=%d",
                 gender, v313_brier, v30_brier, total)

        combined_games += total
        combined_v313_sum += v313_brier * total
        combined_v30_sum += v30_brier * total
        if v35_pool_brier is not None:
            combined_v35_sum += v35_pool_brier * total

        # Eval windows
        report_window(best_sr, "full (2008-2025)", 2008, 2025, gender)
        report_window(best_sr, "recent (2015-2025)", 2015, 2025, gender)
        report_window(best_sr, "v2 window (2022-2025)", 2022, 2025, gender)

        # ── Per-bin sanity check (Men v2 only) ───────────────────────
        report_blend_per_bin_v2(best_sr, matched, best_cuts, gender)

        # ── Slice diagnostics ────────────────────────────────────────
        log.info("  %s disagree-bin Brier (best config, all years):", gender)
        report_disagree_bins(matched, best_cuts, gender)

        log.info("  %s disagree-bin Brier (2016-2025 only):", gender)
        report_disagree_bins(matched, best_cuts, gender,
                             lo_year=2016, hi_year=2025)

        log.info("  %s disagree-bin Brier (2022-2025 only):", gender)
        report_disagree_bins(matched, best_cuts, gender,
                             lo_year=2022, hi_year=2025)

        # Per-bin α by era
        log.info("  %s per-bin α by era:", gender)
        report_alpha_by_era(best_sr, gender, best_cuts)

        log.info("[%s] Done.", gender)

    # ── Combined summary ──────────────────────────────────────────────
    log.info("")
    log.info("=" * 60)
    log.info("       v3.13 MEN D0 CAP + D1 FLOOR RESULTS")
    log.info("=" * 60)
    if combined_games > 0:
        combined_v313 = combined_v313_sum / combined_games
        combined_v30 = combined_v30_sum / combined_games
        combined_v35 = combined_v35_sum / combined_games
        log.info("  v3.13 combined Brier: %.4f", combined_v313)
        log.info("  v3.5 combined Brier: %.4f  (pooled α reference)",
                 combined_v35)
        log.info("  v3.0.3 combined Brier: %.4f", combined_v30)
        log.info("")
        log.info("  v3.13 vs v3.0.3: %+.4f", combined_v313 - combined_v30)
        log.info("  v3.13 vs v3.5:   %+.4f", combined_v313 - combined_v35)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
