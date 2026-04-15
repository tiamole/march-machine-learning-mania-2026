"""
v3.6 — Shrunken Archetype-Bin α Blending
=========================================
Keeps v3.0.3 + v3.5 GNN entirely unchanged.

Only changes the blending layer:
  1. Seed-diff bins (0-1, 2-3, 4-7, 8+) with Bayesian shrinkage α
  2. Era-aware global α (Era1: ≤2019, Era2: ≥2021) as shrinkage target
  3. New eval windows: 2015-2025, 2022-2025, by seed-bin

α(g,b) = λ·α̂(g,b) + (1-λ)·α_global(g,era)
λ = n_bin / (n_bin + k),   k ≈ 100

Usage:
  py v36_blend_upgrade.py --eval-only
"""

import argparse
import logging
import sys
import types
import warnings
from pathlib import Path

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

# Shrinkage constant for bin α
SHRINKAGE_K = 100

# Seed-diff bins: (label, lo_inclusive, hi_inclusive)
SEED_BINS = [
    ("sd0-1", 0, 1),
    ("sd2-3", 2, 3),
    ("sd4-7", 4, 7),
    ("sd8+",  8, 16),
]

# Era split
ERA_BOUNDARY = 2021  # Era1: <2021, Era2: >=2021

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("v36")


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def parse_seed(s):
    return int(s[1:3])


def build_seed_lookup(seeds_df):
    if seeds_df is None:
        return {}
    return {(r["Season"], r["TeamID"]): parse_seed(r["Seed"])
            for _, r in seeds_df.iterrows()}


def get_seed_diff(season, team_a, team_b, seed_lookup):
    """Return absolute seed diff for a (season, team_a, team_b) game.
    team_a < team_b by convention.
    """
    sa = seed_lookup.get((season, team_a))
    sb = seed_lookup.get((season, team_b))
    if sa is None or sb is None:
        return None
    return abs(sa - sb)


def seed_diff_to_bin(sd):
    """Map seed diff to bin index (0-3)."""
    if sd is None:
        return None
    for i, (_, lo, hi) in enumerate(SEED_BINS):
        if lo <= sd <= hi:
            return i
    return len(SEED_BINS) - 1  # fallback to last bin


def get_era(season):
    return 1 if season < ERA_BOUNDARY else 2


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


# ═══════════════════════════════════════════════════════════════════════════════
# Shrunken Archetype-Bin α Blending
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_blend_v36(matched, gender, seed_lookup, k=SHRINKAGE_K):
    """LOOCV with shrunken bin α + era-aware global α.

    For each eval season:
      1. Compute α_global(era) on all OTHER season games in the same era.
         If too few, fall back to α_global across all other seasons.
      2. For each seed-diff bin, compute α̂(bin) on all OTHER season
         games in that bin.
      3. Shrink: α(bin) = λ·α̂(bin) + (1-λ)·α_global(era)
         where λ = n_bin / (n_bin + k).
      4. Apply per-game α based on its bin.

    Returns per-season results plus bin-level diagnostics.
    """
    seasons = sorted(set(m[0] for m in matched))
    season_results = []

    # Augment matched with bin info: (season, p30, p35, label, gid, bin_idx)
    augmented = []
    n_missing_seed = 0
    for m in matched:
        season, p30, p35, lab, gid = m
        _, team_a, team_b = gid
        sd = get_seed_diff(season, team_a, team_b, seed_lookup)
        b_idx = seed_diff_to_bin(sd)
        if b_idx is None:
            b_idx = 0  # fallback: treat as close seed game
            n_missing_seed += 1
        augmented.append((season, p30, p35, lab, gid, b_idx))

    if n_missing_seed > 0:
        log.info("    (%d games missing seed info, defaulted to bin 0)",
                 n_missing_seed)

    for val_s in seasons:
        other = [a for a in augmented if a[0] != val_s]
        val_games = [a for a in augmented if a[0] == val_s]

        if not val_games or len(other) < 60:
            # Fallback: no shrinkage, conservative α
            alpha_fallback = 0.90 if gender == "M" else 0.95
            p30 = np.array([g[1] for g in val_games])
            p35 = np.array([g[2] for g in val_games])
            lab = np.array([g[3] for g in val_games])
            bp = logit_blend(p30, p35, alpha_fallback)
            bp = np.clip(bp, CLIP_LO, CLIP_HI)
            brier_blend = np.mean((bp - lab) ** 2)
            brier_v30 = np.mean((p30 - lab) ** 2)
            brier_v35 = np.mean((p35 - lab) ** 2)
            ll_blend = _manual_log_loss(lab, bp)
            season_results.append({
                "season": val_s, "blend_brier": brier_blend,
                "v30_brier": brier_v30, "v35_brier": brier_v35,
                "ll": ll_blend, "n": len(val_games),
                "alpha_bins": {bn: alpha_fallback for bn, _, _ in SEED_BINS},
                "alpha_global": alpha_fallback,
                "era": get_era(val_s),
            })
            continue

        val_era = get_era(val_s)

        # Step 1: α_global(era) — fit on other seasons in same era
        other_era = [o for o in other if get_era(o[0]) == val_era]
        if len(other_era) >= 100:
            p30_e = np.array([o[1] for o in other_era])
            p35_e = np.array([o[2] for o in other_era])
            lab_e = np.array([o[3] for o in other_era])
            alpha_era = _fit_alpha(p30_e, p35_e, lab_e)
        else:
            # Fallback: all other seasons (ignoring era)
            p30_all = np.array([o[1] for o in other])
            p35_all = np.array([o[2] for o in other])
            lab_all = np.array([o[3] for o in other])
            alpha_era = _fit_alpha(p30_all, p35_all, lab_all)

        # Step 2: α̂(bin) + shrinkage toward α_era
        alpha_bins = {}
        for bi, (bname, _, _) in enumerate(SEED_BINS):
            other_bin = [o for o in other if o[5] == bi]
            n_bin = len(other_bin)
            if n_bin >= 15:
                p30_b = np.array([o[1] for o in other_bin])
                p35_b = np.array([o[2] for o in other_bin])
                lab_b = np.array([o[3] for o in other_bin])
                alpha_hat = _fit_alpha(p30_b, p35_b, lab_b)
                lam = n_bin / (n_bin + k)
                alpha_bins[bname] = lam * alpha_hat + (1 - lam) * alpha_era
            else:
                alpha_bins[bname] = alpha_era

        # Step 3: Apply per-game α
        p30_arr = np.array([g[1] for g in val_games])
        p35_arr = np.array([g[2] for g in val_games])
        lab_arr = np.array([g[3] for g in val_games])
        bin_arr = np.array([g[5] for g in val_games])

        alpha_per_game = np.array([
            alpha_bins[SEED_BINS[bi][0]] for bi in bin_arr
        ])

        # Vectorised logit blend with per-game α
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
            "alpha_bins": alpha_bins,
            "alpha_global": alpha_era,
            "era": val_era,
        })

        alpha_str = " ".join(f"{bn}:{alpha_bins[bn]:.2f}"
                             for bn, _, _ in SEED_BINS)
        log.info("  %s %d: blend=%.4f | v30=%.4f | v35=%.4f | "
                 "era_a=%.2f | %s | n=%d",
                 gender, val_s, brier_blend, brier_v30, brier_v35,
                 alpha_era, alpha_str, len(val_games))

    return season_results


def measure_diversity(matched):
    p30 = np.array([m[1] for m in matched])
    p35 = np.array([m[2] for m in matched])
    l30 = logit(np.clip(p30, 0.001, 0.999))
    l35 = logit(np.clip(p35, 0.001, 0.999))
    return np.corrcoef(l30, l35)[0, 1]


# ═══════════════════════════════════════════════════════════════════════════════
# Reporting
# ═══════════════════════════════════════════════════════════════════════════════

def report_window(season_results, label, lo_year, hi_year, gender):
    """Report blend vs v3.0.3 Brier for a year window."""
    subset = [r for r in season_results
              if lo_year <= r["season"] <= hi_year]
    if not subset:
        return None, None
    n = sum(r["n"] for r in subset)
    blend = sum(r["blend_brier"] * r["n"] for r in subset) / n
    v30 = sum(r["v30_brier"] * r["n"] for r in subset) / n
    log.info("  %s %s: blend=%.4f v30=%.4f delta=%+.4f (n=%d)",
             gender, label, blend, v30, blend - v30, n)
    return blend, v30


def report_by_bin(augmented, alpha_bins_all, gender):
    """Report Brier by seed-diff bin across all games (overall)."""
    for bi, (bname, _, _) in enumerate(SEED_BINS):
        games = [a for a in augmented if a[5] == bi]
        if not games:
            continue
        lab = np.array([g[3] for g in games])
        p30 = np.array([g[1] for g in games])
        p35 = np.array([g[2] for g in games])
        brier_v30 = np.mean((p30 - lab) ** 2)
        brier_v35 = np.mean((p35 - lab) ** 2)
        log.info("    %s bin %s: v30=%.4f v35=%.4f n=%d",
                 gender, bname, brier_v30, brier_v35, len(games))


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    # Import v3.0.3 and v3.5
    import v3_strength_first as v30
    import v35_gnn_topo as v35

    log.info("Loading data...")
    v35_data = v35.load_data()
    v30_data = v30.load_data()
    log.info("Data loaded.")

    # Build seed lookups
    m_seed_lookup = build_seed_lookup(v35_data.get("m_seeds"))
    w_seed_lookup = build_seed_lookup(v35_data.get("w_seeds"))
    seed_lookups = {"M": m_seed_lookup, "W": w_seed_lookup}

    combined_blend_sum, combined_v30_sum = 0.0, 0.0
    combined_v35_blend_sum = 0.0  # v3.5's pooled α blend for comparison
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
            log.info("[%s] No matched games, skipping.", gender)
            continue

        corr = measure_diversity(matched)
        log.info("  Logit correlation v30 vs v35: %.4f", corr)

        # ── v3.5 pooled-α blend (for comparison) ────────────────────
        log.info("[%s] v3.5 pooled-α blend (reference)...", gender)
        v35_pooled = v35.evaluate_blend_pooled(matched, gender)
        if v35_pooled:
            total_p = sum(r["n"] for r in v35_pooled)
            v35_pool_brier = sum(r["blend_brier"] * r["n"]
                                  for r in v35_pooled) / total_p
            log.info("  %s v3.5 pooled blend: %.4f (n=%d)",
                     gender, v35_pool_brier, total_p)

        # ── v3.6 shrunken-bin blend ─────────────────────────────────
        log.info("[%s] v3.6 shrunken-bin α blend...", gender)
        season_results = evaluate_blend_v36(
            matched, gender, seed_lookups[gender])

        if not season_results:
            continue

        total = sum(r["n"] for r in season_results)
        blend_brier = sum(r["blend_brier"] * r["n"]
                          for r in season_results) / total
        v30_brier = sum(r["v30_brier"] * r["n"]
                        for r in season_results) / total
        v35_brier = sum(r["v35_brier"] * r["n"]
                        for r in season_results) / total
        blend_ll = sum(r["ll"] * r["n"] for r in season_results) / total

        log.info("  %s OVERALL: v36_blend=%.4f | v30=%.4f | v35=%.4f | "
                 "LL=%.4f | games=%d",
                 gender, blend_brier, v30_brier, v35_brier, blend_ll, total)

        combined_games += total
        combined_blend_sum += blend_brier * total
        combined_v30_sum += v30_brier * total
        if v35_pooled:
            combined_v35_blend_sum += v35_pool_brier * total

        # Eval windows
        report_window(season_results, "full (2008-2025)",
                      2008, 2025, gender)
        report_window(season_results, "recent (2015-2025)",
                      2015, 2025, gender)
        report_window(season_results, "v2 window (2022-2025)",
                      2022, 2025, gender)

        # Bin-level Brier (informational)
        augmented = []
        for m in matched:
            season, p30, p35, lab, gid = m
            _, team_a, team_b = gid
            sd = get_seed_diff(season, team_a, team_b, seed_lookups[gender])
            b_idx = seed_diff_to_bin(sd)
            if b_idx is None:
                b_idx = 0
            augmented.append((season, p30, p35, lab, gid, b_idx))
        report_by_bin(augmented, None, gender)

        # Report average per-era global α
        for era_label, era_val in [("Era1 (≤2019)", 1), ("Era2 (≥2021)", 2)]:
            era_sr = [r for r in season_results if r["era"] == era_val]
            if era_sr:
                avg_a = np.mean([r["alpha_global"] for r in era_sr])
                log.info("  %s %s avg global α: %.3f", gender,
                         era_label, avg_a)

        log.info("[%s] Done.", gender)

    # ── Combined summary ──────────────────────────────────────────────
    log.info("")
    log.info("=" * 60)
    log.info("       v3.6 SHRUNKEN-BIN α BLEND RESULTS")
    log.info("=" * 60)
    if combined_games > 0:
        combined_blend = combined_blend_sum / combined_games
        combined_v30 = combined_v30_sum / combined_games
        combined_v35_pool = combined_v35_blend_sum / combined_games
        log.info("  v3.6 combined Brier: %.4f", combined_blend)
        log.info("  v3.5 combined Brier: %.4f  (pooled α reference)",
                 combined_v35_pool)
        log.info("  v3.0.3 combined Brier: %.4f", combined_v30)
        log.info("")
        log.info("  v3.6 vs v3.0.3: %+.4f", combined_blend - combined_v30)
        log.info("  v3.6 vs v3.5:   %+.4f", combined_blend - combined_v35_pool)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
