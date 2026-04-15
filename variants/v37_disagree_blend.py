"""
v3.7 — Disagreement-Gated α Blending + Grid Search
====================================================
Keeps v3.0.3 + v3.5 GNN entirely unchanged.
Only changes the blending layer from v3.5's pooled α:

  1. Compute per-game logit disagreement d = |logit(p30) - logit(p35)|
  2. Bin into D0/D1/D2 (low/mid/high disagreement)
  3. Fit α per bin with STRONG shrinkage (k₀=250) toward α_global
  4. Optional: only activate bin-shift when v3.0.3 is uncertain (p∈[0.40,0.60])
  5. Grid search over cutoffs × k₀ × uncertainty_threshold

Primary metric: 2022-2025 Brier (v2 window).
No era split. No seed-diff bins.

Usage:
  py v37_disagree_blend.py --eval-only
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("v37")


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def logit_blend(p1, p2, alpha):
    l1 = logit(np.clip(p1, 0.001, 0.999))
    l2 = logit(np.clip(p2, 0.001, 0.999))
    return expit(alpha * l1 + (1 - alpha) * l2)


def _fit_alpha(p30_arr, p35_arr, labels):
    """Grid-search α minimising Brier on given data."""
    best_a, best_b = 1.0, 1e9
    for a in np.arange(0.0, 1.01, 0.02):
        bp = logit_blend(p30_arr, p35_arr, a)
        b = np.mean((bp - labels) ** 2)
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


# ═══════════════════════════════════════════════════════════════════════════════
# Disagreement-Gated α with Shrinkage
# ═══════════════════════════════════════════════════════════════════════════════

def _disagreement_bin(d, cutoffs):
    """Map absolute logit disagreement to bin index."""
    for i, c in enumerate(cutoffs):
        if d <= c:
            return i
    return len(cutoffs)  # last bin


def evaluate_blend_v37(matched, gender, cutoffs, k0, unc_thresh=None):
    """LOOCV disagreement-gated α with strong shrinkage.

    For each eval season:
      1. Fit α_global on all OTHER season games.
      2. For each disagreement bin, fit α̂(bin) on all OTHER season games
         in that bin (optionally only games where v3.0.3 is uncertain).
      3. Shrink: α(bin) = λ·α̂(bin) + (1-λ)·α_global
         where λ = n_bin / (n_bin + k0).
      4. Apply per-game α based on its disagreement bin.
         If unc_thresh set, only apply bin α when v3.0.3 is uncertain;
         otherwise use α_global.

    Returns per-season results.
    """
    n_bins = len(cutoffs) + 1
    bin_labels = []
    for i in range(n_bins):
        if i == 0:
            bin_labels.append(f"D0(≤{cutoffs[0]:.1f})")
        elif i < len(cutoffs):
            bin_labels.append(f"D{i}({cutoffs[i-1]:.1f}-{cutoffs[i]:.1f})")
        else:
            bin_labels.append(f"D{i}(>{cutoffs[-1]:.1f})")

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
        unc = min(p30, 1 - p30)  # v3.0.3 uncertainty
        augmented.append((season, p30, p35, lab, gid, bi, d, unc))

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

        # Step 1: α_global on all other seasons
        p30_all = np.array([o[1] for o in other])
        p35_all = np.array([o[2] for o in other])
        lab_all = np.array([o[3] for o in other])
        alpha_global = _fit_alpha(p30_all, p35_all, lab_all)

        # Step 2: α̂(bin) with shrinkage
        alpha_bins = {}
        for bi in range(n_bins):
            if unc_thresh is not None:
                # Only use uncertain games for bin fitting
                other_bin = [o for o in other
                             if o[5] == bi and o[7] >= unc_thresh]
            else:
                other_bin = [o for o in other if o[5] == bi]

            n_bin = len(other_bin)
            if n_bin >= 15:
                p30_b = np.array([o[1] for o in other_bin])
                p35_b = np.array([o[2] for o in other_bin])
                lab_b = np.array([o[3] for o in other_bin])
                alpha_hat = _fit_alpha(p30_b, p35_b, lab_b)
                lam = n_bin / (n_bin + k0)
                alpha_bins[bin_labels[bi]] = (
                    lam * alpha_hat + (1 - lam) * alpha_global
                )
            else:
                alpha_bins[bin_labels[bi]] = alpha_global

        # Step 3: Apply per-game α
        p30_arr = np.array([g[1] for g in val_games])
        p35_arr = np.array([g[2] for g in val_games])
        lab_arr = np.array([g[3] for g in val_games])
        bin_arr = np.array([g[5] for g in val_games])
        unc_arr = np.array([g[7] for g in val_games])

        alpha_per_game = np.empty(len(val_games))
        for i in range(len(val_games)):
            bl = bin_labels[bin_arr[i]]
            if unc_thresh is not None and unc_arr[i] < unc_thresh:
                # v3.0.3 is confident → use global α (no bin shift)
                alpha_per_game[i] = alpha_global
            else:
                alpha_per_game[i] = alpha_bins[bl]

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
# Grid Search
# ═══════════════════════════════════════════════════════════════════════════════

# Grid configs
CUTOFF_GRID = [
    (0.4, 1.2),
    (0.5, 1.5),
    (0.6, 1.8),
]
K0_GRID = [150, 250, 400]
UNC_GRID = [None, 0.40, 0.45]


def grid_search(matched, gender):
    """Run grid search over cutoffs × k₀ × unc_thresh.

    Returns: (best_config, best_results, all_configs_scored)
    """
    configs = list(product(CUTOFF_GRID, K0_GRID, UNC_GRID))
    log.info("  %s grid search: %d configs", gender, len(configs))

    results_list = []
    for i, (cutoffs, k0, unc) in enumerate(configs):
        sr = evaluate_blend_v37(matched, gender, list(cutoffs), k0, unc)
        v2, full, recent = _score_config(sr)
        results_list.append({
            "cutoffs": cutoffs, "k0": k0, "unc": unc,
            "v2_brier": v2, "full_brier": full,
            "recent_brier": recent, "sr": sr,
        })

    # Sort by primary metric (v2 window)
    results_list.sort(key=lambda x: x["v2_brier"])
    best = results_list[0]

    log.info("  %s grid search results (top 5 by v2 window):", gender)
    for r in results_list[:5]:
        unc_str = f"unc={r['unc']}" if r["unc"] is not None else "unc=None"
        log.info("    cuts=%s k0=%d %s => v2=%.4f recent=%.4f full=%.4f",
                 r["cutoffs"], r["k0"], unc_str,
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


def report_disagree_bins(matched, cutoffs, gender):
    """Report v30 vs v35 Brier by disagreement bin."""
    n_bins = len(cutoffs) + 1
    for bi in range(n_bins):
        games = []
        for m in matched:
            _, p30, p35, lab, _ = m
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
            tag = f"D0(≤{cutoffs[0]:.1f})"
        elif bi < len(cutoffs):
            tag = f"D{bi}({cutoffs[bi-1]:.1f}-{cutoffs[bi]:.1f})"
        else:
            tag = f"D{bi}(>{cutoffs[-1]:.1f})"
        log.info("    %s %s: v30=%.4f v35=%.4f n=%d delta=%+.4f",
                 gender, tag, b30, b35, len(games), b35 - b30)


def report_uncertainty_split(matched, gender):
    """Report v30 vs v35 Brier for uncertain vs confident v3.0.3 games."""
    for label, lo, hi in [("confident (p outside [0.40,0.60])", 0, 0.40),
                           ("uncertain (p in [0.40,0.60])", 0.40, 0.50)]:
        games = []
        for m in matched:
            _, p30, p35, lab, _ = m
            unc = min(p30, 1 - p30)
            if lo <= unc < hi or (hi == 0.50 and unc == 0.50):
                games.append((p30, p35, lab))
        if not games:
            continue
        p30 = np.array([g[0] for g in games])
        p35 = np.array([g[1] for g in games])
        lab = np.array([g[2] for g in games])
        b30 = np.mean((p30 - lab) ** 2)
        b35 = np.mean((p35 - lab) ** 2)
        log.info("    %s %s: v30=%.4f v35=%.4f n=%d",
                 gender, label, b30, b35, len(games))


def log_season_detail(season_results, gender):
    """Log per-season detail for the best config."""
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

    combined_v37_sum, combined_v35_sum, combined_v30_sum = 0.0, 0.0, 0.0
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

        # ── Diagnostic: disagreement + uncertainty distribution ──────
        log.info("[%s] Diagnostics...", gender)
        report_disagree_bins(matched, [0.5, 1.5], gender)
        report_uncertainty_split(matched, gender)

        # ── v3.7 grid search ────────────────────────────────────────
        log.info("[%s] v3.7 grid search...", gender)
        best, all_configs = grid_search(matched, gender)

        best_sr = best["sr"]
        log.info("[%s] Best config: cuts=%s k0=%d unc=%s",
                 gender, best["cutoffs"], best["k0"], best["unc"])

        # Per-season detail for best
        log.info("[%s] v3.7 best per-season detail:", gender)
        log_season_detail(best_sr, gender)

        # Aggregate
        total = sum(r["n"] for r in best_sr)
        v37_brier = sum(r["blend_brier"] * r["n"] for r in best_sr) / total
        v30_brier = sum(r["v30_brier"] * r["n"] for r in best_sr) / total

        log.info("  %s OVERALL: v37_blend=%.4f | v30=%.4f | games=%d",
                 gender, v37_brier, v30_brier, total)

        combined_games += total
        combined_v37_sum += v37_brier * total
        combined_v30_sum += v30_brier * total
        if v35_pool_brier is not None:
            combined_v35_sum += v35_pool_brier * total

        # Eval windows
        report_window(best_sr, "full (2008-2025)", 2008, 2025, gender)
        report_window(best_sr, "recent (2015-2025)", 2015, 2025, gender)
        report_window(best_sr, "v2 window (2022-2025)", 2022, 2025, gender)

        # Disagree bins for best config
        log.info("  %s disagree-bin Brier (best config):", gender)
        report_disagree_bins(matched, list(best["cutoffs"]), gender)

        log.info("[%s] Done.", gender)

    # ── Combined summary ──────────────────────────────────────────────
    log.info("")
    log.info("=" * 60)
    log.info("       v3.7 DISAGREEMENT-GATED α BLEND RESULTS")
    log.info("=" * 60)
    if combined_games > 0:
        combined_v37 = combined_v37_sum / combined_games
        combined_v30 = combined_v30_sum / combined_games
        combined_v35 = combined_v35_sum / combined_games
        log.info("  v3.7 combined Brier: %.4f", combined_v37)
        log.info("  v3.5 combined Brier: %.4f  (pooled α reference)",
                 combined_v35)
        log.info("  v3.0.3 combined Brier: %.4f", combined_v30)
        log.info("")
        log.info("  v3.7 vs v3.0.3: %+.4f", combined_v37 - combined_v30)
        log.info("  v3.7 vs v3.5:   %+.4f", combined_v37 - combined_v35)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
