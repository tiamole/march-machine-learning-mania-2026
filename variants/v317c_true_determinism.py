"""
v3.17c — True Determinism (Both Genders)
=========================================
v3.17b diagnosis:
  1. set_all_seeds(0) before Women put Women in a NEW RNG world,
     not the v3.14 world. Women v2=0.1359 instead of target 0.1357.
  2. Men still drifted slightly (0.1876→0.1879) because
     deterministic=True didn't fully isolate early stopping jitter.

v3.17c fixes:
  - train_gnn_margin now seeds ALL RNG sources (random/np/torch) at
    the start of EVERY call, making each training run self-contained
    and invariant to "what ran before."
  - Both genders use deterministic=True (+ torch deterministic flags).
  - No set_all_seeds(0) hack needed — each call seeds itself.
  - Men: 9 seeds (was 7), patience=10 (was 8) to reduce drift.
  - Women: [7,42,314] seeds, deterministic=True, patience=8 (default).

All routing/blend params locked to v3.14 (no grid search).

Primary metric: combined Brier (Men + Women).
Success criterion: combined < 0.1626 (beat v3.14).

Usage:
  py v317c_true_determinism.py --eval-only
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

# ═══════════════════════════════════════════════════════════════════════════════
# v3.17c LOCKED PARAMETERS — identical routing to v3.14
# ═══════════════════════════════════════════════════════════════════════════════

# Men (v3.14 routing + 9-seed + late/neutral reweight + cutoff 110 + patience 10)
MEN_CUTOFFS = (0.4, 1.2)
MEN_K0 = 100
MEN_TAU = 10
MEN_D0_CAP = 0.20       # cap α from above in D0 (force GNN)
MEN_D1_FLOOR = 0.85     # floor α from below in D1 (keep v30)
MEN_D2_FLOOR = 0.80     # floor in D2 (irrelevant mass)
MEN_SEEDS = [7, 42, 314, 137, 999, 2026, 555, 1234, 888]  # 9-seed averaging
MEN_LATE_DAY_CUTOFF = 110    # tougher val split (was 100)
MEN_PATIENCE = 10            # reduce early stopping jitter (was 8)

# Women (v3.9 best — unchanged from v3.14, but now deterministic)
WOMEN_CUTOFFS = (0.4, 1.2)
WOMEN_K0 = 100
WOMEN_TAU = 6
WOMEN_D2_CEIL = 0.20    # ceiling α in D2 (lock GNN edge)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("v317c")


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
# Disagreement-Gated α — Single Config (no grid)
# ═══════════════════════════════════════════════════════════════════════════════

def _disagreement_bin(d, cutoffs):
    for i, c in enumerate(cutoffs):
        if d <= c:
            return i
    return len(cutoffs)


def evaluate_blend(matched, gender):
    """LOOCV disagreement-gated α with locked parameters per gender.

    Men: D0 cap=0.20, D1 floor=0.85, D2 floor=0.80, k0=100, τ=10
    Women: D2 ceiling=0.20, k0=100, τ=6
    No grid search. Constants only.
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

        # Time-decay weights for fitting data
        other_seasons = np.array([o[0] for o in other], dtype=float)
        season_max = float(max(s for s in seasons if s != val_s))
        tw = _time_weights(other_seasons, season_max, tau)

        # Step 1: α_global with time-decay weighting
        p30_all = np.array([o[1] for o in other])
        p35_all = np.array([o[2] for o in other])
        lab_all = np.array([o[3] for o in other])
        alpha_global = _fit_alpha_weighted(p30_all, p35_all, lab_all, tw)

        # Step 2: α̂(bin) with time-decay weighting + raw-N shrinkage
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
                lam = n_bin / (n_bin + k0)
                a_bin = lam * alpha_hat + (1 - lam) * alpha_global
            else:
                a_bin = alpha_global

            # ── Men asymmetric routing (AFTER shrinkage) ────────────
            if gender == "M":
                if bi == 0:
                    a_bin = min(a_bin, MEN_D0_CAP)
                if bi == 1:
                    a_bin = max(a_bin, MEN_D1_FLOOR)
                if bi == 2:
                    a_bin = max(a_bin, MEN_D2_FLOOR)

            # ── Women D2 ceiling (AFTER shrinkage) ──────────────────
            if gender == "W" and bi == n_bins - 1:
                a_bin = min(a_bin, WOMEN_D2_CEIL)

            alpha_bins[bin_labels[bi]] = a_bin

        # Step 3: Apply per-game α
        p30_arr = np.array([g[1] for g in val_games])
        p35_arr = np.array([g[2] for g in val_games])
        lab_arr = np.array([g[3] for g in val_games])
        bin_arr = np.array([g[5] for g in val_games])

        alpha_per_game = np.array([alpha_bins[bin_labels[b]] for b in bin_arr])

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


def _score_windows(season_results):
    """Return dict of v2/full/recent Brier from season results."""
    def _window(lo, hi):
        sub = [r for r in season_results if lo <= r["season"] <= hi]
        if not sub:
            return 1.0
        n = sum(r["n"] for r in sub)
        return sum(r["blend_brier"] * r["n"] for r in sub) / n

    return {
        "v2": _window(2022, 2025),
        "full": _window(2008, 2025),
        "recent": _window(2015, 2025),
    }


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
    log.info("v3.17c config (true determinism, both genders):")
    log.info("  Men: cuts=%s k0=%d τ=%d D0_cap=%.2f D1_floor=%.2f D2_floor=%.2f",
             MEN_CUTOFFS, MEN_K0, MEN_TAU, MEN_D0_CAP, MEN_D1_FLOOR, MEN_D2_FLOOR)
    log.info("  Women: cuts=%s k0=%d τ=%d D2_ceil=%.2f",
             WOMEN_CUTOFFS, WOMEN_K0, WOMEN_TAU, WOMEN_D2_CEIL)
    log.info("  MEN:   seeds=%s (%d), deterministic=True, "
             "tourney_reweight=True, cutoff=%d, patience=%d",
             MEN_SEEDS, len(MEN_SEEDS), MEN_LATE_DAY_CUTOFF, MEN_PATIENCE)
    log.info("  WOMEN: seeds=[7,42,314], deterministic=True, "
             "tourney_reweight=False, cutoff=100 (default), patience=8")
    log.info("  Both genders: full RNG seeding per train_gnn_margin call")
    log.info("  NO GRID SEARCH for either gender.")

    combined_v317c_sum, combined_v35_sum, combined_v30_sum = 0.0, 0.0, 0.0
    combined_games = 0

    for gender in ["M", "W"]:
        log.info("=" * 60)
        log.info("[%s] Running v3.0.3...", gender)
        v30_results = v30.evaluate_expanding_window(v30_data, gender)
        log.info("[%s] v3.0.3 done.", gender)

        # ── Both genders: deterministic=True ───────────────────────────
        # Each train_gnn_margin call now seeds ALL RNG sources internally,
        # so results are invariant to what ran before.
        if gender == "M":
            log.info("[%s] Running v3.5 (GNN margin + topo, %d seeds, "
                     "tourney_reweight, cutoff=%d, patience=%d)...",
                     gender, len(MEN_SEEDS), MEN_LATE_DAY_CUTOFF, MEN_PATIENCE)
            v35_results = v35.evaluate_v35(
                v35_data, gender,
                seeds=MEN_SEEDS, deterministic=True,
                late_day_cutoff=MEN_LATE_DAY_CUTOFF,
                tourney_reweight=True,
                patience=MEN_PATIENCE)
        else:
            log.info("[%s] Running v3.5 (GNN margin + topo, "
                     "deterministic=True, default seeds/cutoff)...", gender)
            v35_results = v35.evaluate_v35(
                v35_data, gender,
                deterministic=True)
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

        # ── v3.17c: single locked evaluate_blend (NO GRID) ──────────
        log.info("[%s] v3.17c evaluate (locked params, no grid)...", gender)
        best_sr = evaluate_blend(matched, gender)
        cuts = list(MEN_CUTOFFS if gender == "M" else WOMEN_CUTOFFS)

        # Per-season detail
        log.info("[%s] v3.17c per-season detail:", gender)
        log_season_detail(best_sr, gender)

        # Aggregate
        total = sum(r["n"] for r in best_sr)
        v317c_brier = sum(r["blend_brier"] * r["n"] for r in best_sr) / total
        v30_brier = sum(r["v30_brier"] * r["n"] for r in best_sr) / total

        log.info("  %s OVERALL: v317c_blend=%.4f | v30=%.4f | games=%d",
                 gender, v317c_brier, v30_brier, total)

        combined_games += total
        combined_v317c_sum += v317c_brier * total
        combined_v30_sum += v30_brier * total
        if v35_pool_brier is not None:
            combined_v35_sum += v35_pool_brier * total

        # Eval windows
        wins = _score_windows(best_sr)
        log.info("  %s v2=%.4f recent=%.4f full=%.4f",
                 gender, wins["v2"], wins["recent"], wins["full"])
        report_window(best_sr, "full (2008-2025)", 2008, 2025, gender)
        report_window(best_sr, "recent (2015-2025)", 2015, 2025, gender)
        report_window(best_sr, "v2 window (2022-2025)", 2022, 2025, gender)

        # ── Per-bin sanity (Men v2 only) ─────────────────────────────
        report_blend_per_bin_v2(best_sr, matched, cuts, gender)

        # ── Slice diagnostics ────────────────────────────────────────
        log.info("  %s disagree-bin Brier (all years):", gender)
        report_disagree_bins(matched, cuts, gender)

        log.info("  %s disagree-bin Brier (2016-2025):", gender)
        report_disagree_bins(matched, cuts, gender,
                             lo_year=2016, hi_year=2025)

        log.info("  %s disagree-bin Brier (2022-2025):", gender)
        report_disagree_bins(matched, cuts, gender,
                             lo_year=2022, hi_year=2025)

        # Per-bin α by era
        log.info("  %s per-bin α by era:", gender)
        report_alpha_by_era(best_sr, gender, cuts)

        log.info("[%s] Done.", gender)

    # ── Combined summary ──────────────────────────────────────────────
    log.info("")
    log.info("=" * 60)
    log.info("       v3.17c TRUE DETERMINISM RESULTS")
    log.info("=" * 60)
    if combined_games > 0:
        combined_v317c = combined_v317c_sum / combined_games
        combined_v30 = combined_v30_sum / combined_games
        combined_v35 = combined_v35_sum / combined_games
        log.info("  v3.17c combined Brier: %.4f", combined_v317c)
        log.info("  v3.5 combined Brier: %.4f  (pooled α reference)",
                 combined_v35)
        log.info("  v3.0.3 combined Brier: %.4f", combined_v30)
        log.info("")
        log.info("  v3.17c vs v3.0.3: %+.4f", combined_v317c - combined_v30)
        log.info("  v3.17c vs v3.5:   %+.4f", combined_v317c - combined_v35)
        log.info("")
        log.info("  Target: combined < 0.1626 (v3.14 champion)")
        log.info("  v3.14 ref: M v2=0.1883  W v2=0.1357  combined=0.1626")
        log.info("  v3.16 ref: M v2=0.1879  W v2=0.1356  combined=0.1628")
        log.info("  v3.17 ref: M v2=0.1876  W v2=0.1359  combined=0.1627")
        log.info("  v3.17b ref: M v2=0.1879  W v2=0.1359  combined=0.1628")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
