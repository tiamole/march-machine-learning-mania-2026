"""
v3.1.2a — Ensemble: v3.0.3 (strength-first) + v3.1.1 (game-level)
via expanding-window logit-space blending.

Key idea:  p_blend = sigmoid( alpha * logit(p_v30) + (1-alpha) * logit(p_v31) )
Alpha is fit per-gender on an expanding window of past tournament games,
minimising Brier score.  Low variance, hard to overfit.

Usage:
  py v312_ensemble.py                      # Full eval + submission
  py v312_ensemble.py --eval-only          # Evaluation only
  py v312_ensemble.py --submit-only        # Submission only (uses default alpha)
  py v312_ensemble.py --v2-compare         # Also show 2022-2025 window
"""

import argparse
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

# ── Setup ─────────────────────────────────────────────────────────────
warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("ensemble")

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import v3_strength_first as v30
import v31_game_level as v31

CLIP_LO, CLIP_HI = 0.02, 0.98
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


# ──────────────────────────────────────────────────────────────────────
# Blending Utilities
# ──────────────────────────────────────────────────────────────────────
def logit(p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def blend_logit(p0, p1, alpha):
    """Blend two probability arrays in logit space.
    alpha weights p0 (v3.0.3), (1-alpha) weights p1 (v3.1.1).
    """
    return sigmoid(alpha * logit(p0) + (1.0 - alpha) * logit(p1))


def fit_alpha(p0, p1, labels):
    """Fit blending weight alpha ∈ [0,1] minimising Brier score."""
    def objective(alpha):
        blended = np.clip(blend_logit(p0, p1, alpha), CLIP_LO, CLIP_HI)
        return np.mean((labels - blended) ** 2)
    result = minimize_scalar(objective, bounds=(0.0, 1.0), method="bounded")
    return result.x


def compute_ll(labels, preds):
    p = np.clip(preds, 1e-15, 1 - 1e-15)
    return -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))


def compute_brier(labels, preds):
    return np.mean((labels - preds) ** 2)


# ──────────────────────────────────────────────────────────────────────
# Collect & Match Per-Game Predictions
# ──────────────────────────────────────────────────────────────────────
def collect_predictions(r30, r31):
    """
    Extract per-game predictions from both models and match by game ID.
    Returns dict: season → {p30, p31, labels} (numpy arrays).
    """
    # v3.0.3: preds are already calibrated (temperature-scaled per season)
    v30_preds = {}
    v30_labels = {}
    for sr in r30["season_results"]:
        for i, gid in enumerate(sr["game_ids"]):
            v30_preds[gid] = sr["preds"][i]
            v30_labels[gid] = sr["labels"][i]

    # v3.1.1: preds are raw → apply global temperature
    T = r31["temperature"]
    v31_preds = {}
    for sr in r31["results"]:
        cal = np.clip(v31.temperature_scale(sr["preds"], T), CLIP_LO, CLIP_HI)
        for i, gid in enumerate(sr["game_ids"]):
            v31_preds[gid] = cal[i]

    common = sorted(set(v30_preds) & set(v31_preds))
    log.info("    Matched %d games (v30=%d, v31=%d)", len(common),
             len(v30_preds), len(v31_preds))

    by_season = {}
    for gid in common:
        s = gid[0]
        if s not in by_season:
            by_season[s] = {"p30": [], "p31": [], "labels": []}
        by_season[s]["p30"].append(v30_preds[gid])
        by_season[s]["p31"].append(v31_preds[gid])
        by_season[s]["labels"].append(v30_labels[gid])

    for s in by_season:
        for k in ("p30", "p31", "labels"):
            by_season[s][k] = np.array(by_season[s][k])

    return by_season


# ──────────────────────────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────────────────────────
def evaluate_ensemble(data_v30, data_v31, gender,
                      eval_start=2008, eval_end=2025):
    """Run both models and blend with expanding-window alpha."""

    if gender == "W":
        eval_start = max(eval_start, 2010)

    eval_seasons = [s for s in range(eval_start, eval_end + 1) if s != 2020]

    # ── v3.0.3 ──
    log.info("=" * 60)
    log.info("Running v3.0.3 %s evaluation (%d-%d)...", gender,
             eval_start, eval_end)
    t0 = time.time()
    r30 = v30.evaluate_expanding_window(data_v30, gender,
                                        eval_seasons=eval_seasons)
    log.info("  v3.0.3 %s done in %.0fs", gender, time.time() - t0)

    if not r30 or not r30.get("season_results"):
        log.warning("No v3.0.3 results for %s", gender)
        return None

    # ── v3.1.1 ──
    log.info("Running v3.1.1 %s evaluation (%d-%d)...", gender,
             eval_start, eval_end)
    t0 = time.time()
    r31 = v31.evaluate_expanding_window(
        data_v31, gender,
        eval_start=eval_start, eval_end=eval_end,
        weight_neutral=2.0, weight_recency=1.5,
    )
    log.info("  v3.1.1 %s done in %.0fs", gender, time.time() - t0)

    if r31 is None:
        log.warning("No v3.1.1 results for %s", gender)
        return None

    # ── Match predictions ──
    log.info("Matching %s predictions...", gender)
    by_season = collect_predictions(r30, r31)
    sorted_seasons = sorted(by_season)

    # ── Expanding-window alpha fitting + blending ──
    log.info("Blending %s predictions (expanding-window alpha)...", gender)
    season_results = []

    for i, vs in enumerate(sorted_seasons):
        # Train alpha on all prior seasons
        prior = sorted_seasons[:i]
        if len(prior) >= 2:
            tp0 = np.concatenate([by_season[s]["p30"] for s in prior])
            tp1 = np.concatenate([by_season[s]["p31"] for s in prior])
            tl  = np.concatenate([by_season[s]["labels"] for s in prior])
            alpha = fit_alpha(tp0, tp1, tl)
        else:
            alpha = 0.5

        p30 = by_season[vs]["p30"]
        p31 = by_season[vs]["p31"]
        lab = by_season[vs]["labels"]

        blended = np.clip(blend_logit(p30, p31, alpha), CLIP_LO, CLIP_HI)

        ll  = compute_ll(lab, blended)
        br  = compute_brier(lab, blended)
        acc = np.mean((blended > 0.5) == lab)

        br30 = compute_brier(lab, np.clip(p30, CLIP_LO, CLIP_HI))
        br31 = compute_brier(lab, np.clip(p31, CLIP_LO, CLIP_HI))

        season_results.append({
            "season": vs, "n": len(lab),
            "ll": ll, "brier": br, "acc": acc, "alpha": alpha,
            "brier_v30": br30, "brier_v31": br31,
        })

        log.info("  %s %d: Brier=%.4f (v30=%.4f v31=%.4f) | LL=%.4f | "
                 "α=%.3f | Acc=%.1f%% | n=%d",
                 gender, vs, br, br30, br31, ll, alpha, acc * 100, len(lab))

    # ── Overall metrics ──
    total_n = sum(r["n"] for r in season_results)
    ov_ll  = sum(r["ll"]  * r["n"] for r in season_results) / total_n
    ov_br  = sum(r["brier"]  * r["n"] for r in season_results) / total_n
    ov_br30 = sum(r["brier_v30"] * r["n"] for r in season_results) / total_n
    ov_br31 = sum(r["brier_v31"] * r["n"] for r in season_results) / total_n

    log.info("  %s OVERALL: Brier=%.4f (v30=%.4f v31=%.4f) | LL=%.4f | games=%d",
             gender, ov_br, ov_br30, ov_br31, ov_ll, total_n)

    # ── Final alpha on ALL data (for submission) ──
    all_p0 = np.concatenate([by_season[s]["p30"] for s in sorted_seasons])
    all_p1 = np.concatenate([by_season[s]["p31"] for s in sorted_seasons])
    all_y  = np.concatenate([by_season[s]["labels"] for s in sorted_seasons])
    final_alpha = fit_alpha(all_p0, all_p1, all_y)
    log.info("  %s Final α (all data): %.4f  (v30 weight)", gender, final_alpha)

    return {
        "gender": gender,
        "season_results": season_results,
        "overall_ll": ov_ll,
        "overall_brier": ov_br,
        "total_games": total_n,
        "final_alpha": final_alpha,
    }


# ──────────────────────────────────────────────────────────────────────
# Submission
# ──────────────────────────────────────────────────────────────────────
def generate_ensemble_submission(data_v30, data_v31, alpha_m, alpha_w):
    """Generate blended submission CSV."""
    log.info("=" * 60)
    log.info("Generating v3.0.3 submission...")
    sub_30 = v30.generate_submission(data_v30)

    log.info("Generating v3.1.1 submission...")
    sub_31 = v31.generate_submission(data_v31,
                                     weight_neutral=2.0, weight_recency=1.5)

    if sub_30 is None or sub_31 is None:
        log.error("Failed to generate submissions from one or both models")
        return None

    merged = sub_30[["ID", "Pred"]].merge(
        sub_31[["ID", "Pred"]], on="ID", suffixes=("_v30", "_v31"),
    )
    log.info("Merged %d/%d submission rows", len(merged), len(sub_30))

    # Gender-specific alpha
    team_a = merged["ID"].str.split("_").str[1].astype(int)
    alpha = np.where(team_a < 2000, alpha_m, alpha_w)

    merged["Pred"] = np.clip(
        blend_logit(merged["Pred_v30"].values,
                    merged["Pred_v31"].values, alpha),
        CLIP_LO, CLIP_HI,
    )

    out = merged[["ID", "Pred"]]
    out_path = OUTPUT_DIR / "submission_v312_ensemble.csv"
    out.to_csv(out_path, index=False)
    log.info("Saved: %s  (%d rows)", out_path, len(out))
    return out


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="v3.1.2a Ensemble")
    parser.add_argument("--eval-only",   action="store_true")
    parser.add_argument("--submit-only", action="store_true")
    parser.add_argument("--v2-compare",  action="store_true")
    args = parser.parse_args()

    log.info("Loading data for v3.0.3...")
    data_v30 = v30.load_data()
    log.info("Loading data for v3.1.1...")
    data_v31 = v31.load_data()

    results = {}

    if not args.submit_only:
        for gender in ["M", "W"]:
            r = evaluate_ensemble(data_v30, data_v31, gender)
            if r:
                results[gender] = r

        # Combined
        if "M" in results and "W" in results:
            tm = results["M"]["total_games"]
            tw = results["W"]["total_games"]
            t = tm + tw
            cll = (results["M"]["overall_ll"] * tm +
                   results["W"]["overall_ll"] * tw) / t
            cbr = (results["M"]["overall_brier"] * tm +
                   results["W"]["overall_brier"] * tw) / t
            log.info("COMBINED (M+W): LL=%.4f | Brier=%.4f | games=%d",
                     cll, cbr, t)

        # v2 comparison window
        if args.v2_compare and results:
            log.info("=" * 60)
            log.info("v2 COMPARISON WINDOW (2022-2025)")
            v2_total_ll = 0; v2_total_br = 0; v2_total_n = 0
            for gender in ["M", "W"]:
                if gender not in results:
                    continue
                w = [r for r in results[gender]["season_results"]
                     if 2022 <= r["season"] <= 2025]
                if w:
                    wn = sum(r["n"] for r in w)
                    wll = sum(r["ll"] * r["n"] for r in w) / wn
                    wbr = sum(r["brier"] * r["n"] for r in w) / wn
                    log.info("  %s v2 window: LL=%.4f | Brier=%.4f | games=%d",
                             gender, wll, wbr, wn)
                    v2_total_ll += sum(r["ll"] * r["n"] for r in w)
                    v2_total_br += sum(r["brier"] * r["n"] for r in w)
                    v2_total_n += wn
            if v2_total_n > 0:
                log.info("  v2 COMBINED: LL=%.4f | Brier=%.4f | games=%d",
                         v2_total_ll / v2_total_n,
                         v2_total_br / v2_total_n, v2_total_n)

    if not args.eval_only:
        alpha_m = results.get("M", {}).get("final_alpha", 0.6)
        alpha_w = results.get("W", {}).get("final_alpha", 0.6)
        log.info("Submission alphas: M=%.4f  W=%.4f", alpha_m, alpha_w)
        generate_ensemble_submission(data_v30, data_v31, alpha_m, alpha_w)

    log.info("Done.")


if __name__ == "__main__":
    main()
