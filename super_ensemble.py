"""
Super-Ensemble: Multi-System Stacking for March Madness 2026
=============================================================

Architecture:
  Level 0 — Base systems (each produces calibrated P(lower-ID wins)):
    • v3.0.3  — BT-Elo + MarginRating + AdjEff + Ridge Logistic
    • v3.1.1  — Game-level LightGBM on 100K+ regular-season games
    (future: • PROMETHEUS — 10-model ML + TAN + GINE + ACO meta-learner)

  Level 1 — Super meta-learner (Ridge Logistic on stacked features):
    • logit(p_v30), logit(p_v31)
    • cross-system disagreement features
    • seed-diff archetype
    → Expands beyond v3.1.2a's single alpha parameter

Evaluation: Expanding-window temporal CV (train on seasons < Y, predict Y)

Target: Brier < 0.1100

Usage:
  py super_ensemble.py                    # Full eval + submission
  py super_ensemble.py --eval-only        # Evaluation only
  py super_ensemble.py --v2-compare       # Also show 2022-2025 window
"""

import argparse
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar, minimize
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

# ── Setup ─────────────────────────────────────────────────────────────
warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("super_ensemble")

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import v3_strength_first as v30
import v31_game_level as v31

CLIP_LO, CLIP_HI = 0.02, 0.98
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


# ──────────────────────────────────────────────────────────────────────
# Math Utilities
# ──────────────────────────────────────────────────────────────────────
def logit(p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def compute_ll(labels, preds):
    p = np.clip(preds, 1e-15, 1 - 1e-15)
    return -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))


def compute_brier(labels, preds):
    return float(np.mean((labels - preds) ** 2))


# ──────────────────────────────────────────────────────────────────────
# Data Collection: Run Both Models & Match Predictions
# ──────────────────────────────────────────────────────────────────────
def collect_predictions(r30, r31):
    """Match per-game predictions from v3.0.3 and v3.1.1 by game ID.
    
    Returns:
      by_season: {season: {"p30", "p31", "labels", "game_ids"}}
    """
    # v3.0.3: preds already temperature-calibrated per season
    v30_preds, v30_labels = {}, {}
    for sr in r30["season_results"]:
        for i, gid in enumerate(sr["game_ids"]):
            v30_preds[gid] = sr["preds"][i]
            v30_labels[gid] = sr["labels"][i]

    # v3.1.1: raw preds → apply global temperature
    T = r31["temperature"]
    v31_preds = {}
    for sr in r31["results"]:
        cal = np.clip(v31.temperature_scale(sr["preds"], T), CLIP_LO, CLIP_HI)
        for i, gid in enumerate(sr["game_ids"]):
            v31_preds[gid] = cal[i]

    common = sorted(set(v30_preds) & set(v31_preds))
    log.info("    Matched %d games (v30=%d, v31=%d)",
             len(common), len(v30_preds), len(v31_preds))

    by_season = {}
    for gid in common:
        s = gid[0]
        if s not in by_season:
            by_season[s] = {"p30": [], "p31": [], "labels": [], "game_ids": []}
        by_season[s]["p30"].append(v30_preds[gid])
        by_season[s]["p31"].append(v31_preds[gid])
        by_season[s]["labels"].append(v30_labels[gid])
        by_season[s]["game_ids"].append(gid)

    for s in by_season:
        for k in ("p30", "p31", "labels"):
            by_season[s][k] = np.array(by_season[s][k])

    return by_season


def load_seed_lookup(data, gender):
    """Build a seed lookup: (season, team_id) → seed_num (1-16)."""
    # v30 uses keys like "m_seeds", "w_seeds"
    key = "m_seeds" if gender == "M" else "w_seeds"
    seeds_df = data[key]
    lookup = {}
    for _, row in seeds_df.iterrows():
        s = row["Season"]
        team = row["TeamID"]
        seed_str = str(row["Seed"])
        # Parse e.g. "W01" or "X16a" → 1 or 16
        num = int("".join(c for c in seed_str[1:] if c.isdigit()))
        lookup[(s, team)] = num
    return lookup


def get_seed_diff(game_id, seed_lookup):
    """Get seed difference for a game. Positive = lower-ID team has lower (better) seed."""
    s, a, b = game_id
    seed_a = seed_lookup.get((s, a), 8)
    seed_b = seed_lookup.get((s, b), 8)
    return seed_b - seed_a  # Positive if team A has better seed


# ──────────────────────────────────────────────────────────────────────
# Super Meta-Learner: Ridge Logistic with Expanded Features
# ──────────────────────────────────────────────────────────────────────
def build_super_features(p30, p31, seed_diffs=None):
    """Build feature matrix for super meta-learner.
    
    Features:
      0: logit(p30) — v3.0.3 strength-first prediction
      1: logit(p31) — v3.1.1 game-level prediction 
      2: |p30 - p31| — cross-system disagreement
      3: logit(p30) * logit(p31) — interaction term (agreement amplifier)
      4: seed_diff (optional) — matchup archetype
    """
    l30 = logit(p30)
    l31 = logit(p31)
    disagree = np.abs(p30 - p31)
    interaction = l30 * l31
    
    cols = [l30, l31, disagree, interaction]
    
    if seed_diffs is not None:
        cols.append(np.asarray(seed_diffs, dtype=np.float64))
    
    X = np.column_stack(cols)
    np.nan_to_num(X, nan=0.0, posinf=5.0, neginf=-5.0, copy=False)
    return X


def fit_super_meta(X_train, y_train, C_values=None):
    """Fit Ridge logistic meta-learner with C-selection via LOO approximation.
    
    Uses logistic regression with L2 penalty. C is selected from candidates
    that minimize training Brier (proxy for LOO on small data).
    """
    if C_values is None:
        C_values = [0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0]
    
    best_brier = 1.0
    best_C = 0.5
    best_model = None
    
    for C in C_values:
        model = LogisticRegression(C=C, solver="lbfgs", max_iter=2000,
                                   random_state=42)
        model.fit(X_train, y_train.astype(int))
        probs = model.predict_proba(X_train)[:, 1]
        brier = compute_brier(y_train, probs)
        
        if brier < best_brier:
            best_brier = brier
            best_C = C
            best_model = model
    
    return best_model, best_C


def fit_v312a_alpha(p30, p31, labels):
    """Fit v3.1.2a-style single-alpha blend for comparison."""
    def objective(alpha):
        blended = np.clip(sigmoid(alpha * logit(p30) + (1 - alpha) * logit(p31)),
                          CLIP_LO, CLIP_HI)
        return compute_brier(labels, blended)
    result = minimize_scalar(objective, bounds=(0.0, 1.0), method="bounded")
    return result.x


# ──────────────────────────────────────────────────────────────────────
# Approach 2: Constrained Isotonic-Like Calibration
# ──────────────────────────────────────────────────────────────────────
def fit_temperature_post(preds, labels):
    """Fit a single temperature parameter T to minimize Brier on given data.
    
    p_calibrated = sigmoid(logit(p) / T)
    """
    def objective(T):
        cal = np.clip(sigmoid(logit(preds) / T), CLIP_LO, CLIP_HI)
        return compute_brier(labels, cal)
    result = minimize_scalar(objective, bounds=(0.5, 3.0), method="bounded")
    return result.x


# ──────────────────────────────────────────────────────────────────────
# Evaluation: Expanding-Window with Super Meta-Learner
# ──────────────────────────────────────────────────────────────────────
def evaluate_super_ensemble(data_v30, data_v31, gender,
                            eval_start=2008, eval_end=2025):
    """Run both models, collect predictions, and evaluate with super meta-learner.
    
    Expanding window: for each val_season, train meta-learner on all prior.
    """
    if gender == "W":
        eval_start = max(eval_start, 2010)

    eval_seasons = [s for s in range(eval_start, eval_end + 1) if s != 2020]

    # ── Run base models ──
    log.info("=" * 60)
    log.info("Running v3.0.3 %s evaluation (%d-%d)...", gender, eval_start, eval_end)
    t0 = time.time()
    r30 = v30.evaluate_expanding_window(data_v30, gender, eval_seasons=eval_seasons)
    log.info("  v3.0.3 %s done in %.0fs", gender, time.time() - t0)

    if not r30 or not r30.get("season_results"):
        log.warning("No v3.0.3 results for %s", gender)
        return None

    log.info("Running v3.1.1 %s evaluation (%d-%d)...", gender, eval_start, eval_end)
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

    # ── Match predictions & load seeds ──
    log.info("Matching %s predictions...", gender)
    by_season = collect_predictions(r30, r31)
    sorted_seasons = sorted(by_season)

    seed_lookup = load_seed_lookup(data_v30, gender)

    # Add seed diffs to each season
    for s in by_season:
        gids = by_season[s]["game_ids"]
        by_season[s]["seed_diffs"] = np.array([
            get_seed_diff(gid, seed_lookup) for gid in gids
        ])

    # ── Expanding-window evaluation ──
    log.info("Evaluating %s super-ensemble (expanding-window)...", gender)
    season_results = []

    for i, vs in enumerate(sorted_seasons):
        prior = sorted_seasons[:i]

        p30 = by_season[vs]["p30"]
        p31 = by_season[vs]["p31"]
        lab = by_season[vs]["labels"]
        sd  = by_season[vs]["seed_diffs"]

        # Baselines
        br30 = compute_brier(lab, np.clip(p30, CLIP_LO, CLIP_HI))
        br31 = compute_brier(lab, np.clip(p31, CLIP_LO, CLIP_HI))

        # v3.1.2a-style alpha blend (1-param baseline)
        if len(prior) >= 2:
            tp0 = np.concatenate([by_season[s]["p30"] for s in prior])
            tp1 = np.concatenate([by_season[s]["p31"] for s in prior])
            tl  = np.concatenate([by_season[s]["labels"] for s in prior])
            alpha_312a = fit_v312a_alpha(tp0, tp1, tl)
            blended_312a = np.clip(
                sigmoid(alpha_312a * logit(p30) + (1 - alpha_312a) * logit(p31)),
                CLIP_LO, CLIP_HI
            )
        else:
            alpha_312a = 0.5
            blended_312a = np.clip(0.5 * p30 + 0.5 * p31, CLIP_LO, CLIP_HI)
        br_312a = compute_brier(lab, blended_312a)

        # Super meta-learner (multi-feature)
        if len(prior) >= 3:
            tp0 = np.concatenate([by_season[s]["p30"] for s in prior])
            tp1 = np.concatenate([by_season[s]["p31"] for s in prior])
            tl  = np.concatenate([by_season[s]["labels"] for s in prior])
            tsd = np.concatenate([by_season[s]["seed_diffs"] for s in prior])

            X_train = build_super_features(tp0, tp1, tsd)
            model, best_C = fit_super_meta(X_train, tl)

            X_val = build_super_features(p30, p31, sd)
            super_preds = np.clip(model.predict_proba(X_val)[:, 1],
                                  CLIP_LO, CLIP_HI)
        elif len(prior) >= 2:
            # Fall back to alpha blend with limited data
            super_preds = blended_312a
            best_C = None
        else:
            super_preds = np.clip(0.5 * p30 + 0.5 * p31, CLIP_LO, CLIP_HI)
            best_C = None

        br_super = compute_brier(lab, super_preds)
        ll_super = compute_ll(lab, super_preds)
        acc_super = np.mean((super_preds > 0.5) == lab)

        season_results.append({
            "season": vs, "n": len(lab),
            "brier_v30": br30, "brier_v31": br31,
            "brier_312a": br_312a, "alpha_312a": alpha_312a,
            "brier_super": br_super, "ll_super": ll_super,
            "acc_super": acc_super,
            "best_C": best_C,
            "p30": p30, "p31": p31, "super_preds": super_preds,
            "labels": lab, "seed_diffs": sd,
        })

        c_str = f"C={best_C:.2f}" if best_C is not None else "fallback"
        log.info("  %s %d: Super=%.4f | 312a=%.4f | v30=%.4f | v31=%.4f | "
                 "LL=%.4f | %s | n=%d",
                 gender, vs, br_super, br_312a, br30, br31,
                 ll_super, c_str, len(lab))

    # ── Overall metrics ──
    total_n = sum(r["n"] for r in season_results)
    ov_super = sum(r["brier_super"] * r["n"] for r in season_results) / total_n
    ov_312a  = sum(r["brier_312a"]  * r["n"] for r in season_results) / total_n
    ov_v30   = sum(r["brier_v30"]   * r["n"] for r in season_results) / total_n
    ov_v31   = sum(r["brier_v31"]   * r["n"] for r in season_results) / total_n
    ov_ll    = sum(r["ll_super"]    * r["n"] for r in season_results) / total_n

    log.info("  %s OVERALL: Super=%.4f | 312a=%.4f | v30=%.4f | v31=%.4f | "
             "LL=%.4f | games=%d",
             gender, ov_super, ov_312a, ov_v30, ov_v31, ov_ll, total_n)

    # ── Post-hoc temperature calibration (fitted on all OOF) ──
    all_super = np.concatenate([r["super_preds"] for r in season_results])
    all_labels = np.concatenate([r["labels"] for r in season_results])
    T_post = fit_temperature_post(all_super, all_labels)
    cal_preds = np.clip(sigmoid(logit(all_super) / T_post), CLIP_LO, CLIP_HI)
    cal_brier = compute_brier(all_labels, cal_preds)
    log.info("  %s Post-temperature: T=%.3f → Brier=%.4f (was %.4f)",
             gender, T_post, cal_brier, ov_super)

    # ── Train final model on ALL data ──
    all_p0 = np.concatenate([by_season[s]["p30"] for s in sorted_seasons])
    all_p1 = np.concatenate([by_season[s]["p31"] for s in sorted_seasons])
    all_y  = np.concatenate([by_season[s]["labels"] for s in sorted_seasons])
    all_sd = np.concatenate([by_season[s]["seed_diffs"] for s in sorted_seasons])

    X_all = build_super_features(all_p0, all_p1, all_sd)
    final_model, final_C = fit_super_meta(X_all, all_y)
    final_alpha = fit_v312a_alpha(all_p0, all_p1, all_y)

    coefs = final_model.coef_[0]
    feat_names = ["logit_v30", "logit_v31", "disagree", "interaction", "seed_diff"]
    log.info("  %s Final model (C=%.2f):", gender, final_C)
    for fname, c in zip(feat_names, coefs):
        log.info("    %s: %.4f", fname, c)
    log.info("    intercept: %.4f", final_model.intercept_[0])

    return {
        "gender": gender,
        "season_results": season_results,
        "overall_brier_super": ov_super,
        "overall_brier_312a": ov_312a,
        "overall_brier_v30": ov_v30,
        "overall_brier_v31": ov_v31,
        "overall_ll": ov_ll,
        "total_games": total_n,
        "final_model": final_model,
        "final_alpha": final_alpha,
        "post_temperature": T_post,
        "by_season": by_season,
    }


# ──────────────────────────────────────────────────────────────────────
# Submission
# ──────────────────────────────────────────────────────────────────────
def generate_submission(data_v30, data_v31, result_m, result_w):
    """Generate submission using trained super meta-learners."""
    log.info("=" * 60)
    log.info("Generating super-ensemble submission...")

    # v3.0.3 submission
    log.info("  Running v3.0.3 submission generation...")
    sub_30 = v30.generate_submission(data_v30)

    # v3.1.1 submission
    log.info("  Running v3.1.1 submission generation...")
    sub_31 = v31.generate_submission(data_v31,
                                     weight_neutral=2.0, weight_recency=1.5)

    # Merge
    merged = sub_30.merge(sub_31, on="ID", suffixes=("_v30", "_v31"))

    # Parse season, teamA, teamB from ID
    parts = merged["ID"].str.split("_", expand=True)
    merged["Season"] = parts[0].astype(int)
    merged["TeamA"] = parts[1].astype(int)
    merged["TeamB"] = parts[2].astype(int)

    # Load seeds for 2026
    seed_lookup_m = load_seed_lookup(data_v30, "M")
    seed_lookup_w = load_seed_lookup(data_v30, "W")

    preds = []
    for _, row in merged.iterrows():
        p30 = row["Pred_v30"]
        p31 = row["Pred_v31"]
        s, a, b = row["Season"], row["TeamA"], row["TeamB"]

        # Determine gender
        is_men = 1000 <= a <= 1999
        gender = "M" if is_men else "W"
        result = result_m if is_men else result_w
        sl = seed_lookup_m if is_men else seed_lookup_w

        if result is not None and result["final_model"] is not None:
            sd = get_seed_diff((s, a, b), sl)
            X = build_super_features(
                np.array([p30]), np.array([p31]),
                np.array([sd])
            )
            p = result["final_model"].predict_proba(X)[0, 1]
            # Apply post-temperature
            T = result["post_temperature"]
            p = float(sigmoid(logit(np.array([p])) / T)[0])
        else:
            # Fallback to alpha blend
            alpha = result["final_alpha"] if result else 0.5
            p = float(sigmoid(alpha * logit(np.array([p30]))
                              + (1 - alpha) * logit(np.array([p31])))[0])

        preds.append(np.clip(p, CLIP_LO, CLIP_HI))

    merged["Pred"] = preds
    submission = merged[["ID", "Pred"]].copy()

    out_path = OUTPUT_DIR / "submission_super_ensemble.csv"
    submission.to_csv(out_path, index=False)
    log.info("  Submission written: %s (%d rows)", out_path, len(submission))
    log.info("  Pred stats: mean=%.4f median=%.4f std=%.4f",
             submission["Pred"].mean(), submission["Pred"].median(),
             submission["Pred"].std())

    return submission


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Super-Ensemble v4.0")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--submit-only", action="store_true")
    parser.add_argument("--v2-compare", action="store_true",
                        help="Also show 2022-2025 window")
    args = parser.parse_args()

    t_start = time.time()

    # ── Load data ──
    log.info("Loading data...")
    data_v30 = v30.load_data()
    data_v31 = v31.load_data()
    log.info("Data loaded.")

    # ── Evaluate ──
    if not args.submit_only:
        result_m = evaluate_super_ensemble(data_v30, data_v31, "M")
        result_w = evaluate_super_ensemble(data_v30, data_v31, "W")

        if result_m and result_w:
            # Combined metrics
            total = result_m["total_games"] + result_w["total_games"]
            comb_super = (result_m["overall_brier_super"] * result_m["total_games"]
                          + result_w["overall_brier_super"] * result_w["total_games"]) / total
            comb_312a = (result_m["overall_brier_312a"] * result_m["total_games"]
                         + result_w["overall_brier_312a"] * result_w["total_games"]) / total
            comb_v30 = (result_m["overall_brier_v30"] * result_m["total_games"]
                        + result_w["overall_brier_v30"] * result_w["total_games"]) / total
            comb_v31 = (result_m["overall_brier_v31"] * result_m["total_games"]
                        + result_w["overall_brier_v31"] * result_w["total_games"]) / total
            comb_ll = (result_m["overall_ll"] * result_m["total_games"]
                       + result_w["overall_ll"] * result_w["total_games"]) / total

            log.info("")
            log.info("╔══════════════════════════════════════════════════════╗")
            log.info("║         SUPER-ENSEMBLE COMBINED RESULTS             ║")
            log.info("╠══════════════════════════════════════════════════════╣")
            log.info("║  Super-Ensemble Brier:  %.4f                      ║", comb_super)
            log.info("║  v3.1.2a Blend Brier:   %.4f                      ║", comb_312a)
            log.info("║  v3.0.3 Brier:          %.4f                      ║", comb_v30)
            log.info("║  v3.1.1 Brier:          %.4f                      ║", comb_v31)
            log.info("║  Combined LL:           %.4f                      ║", comb_ll)
            log.info("║  Total games:           %d                         ║", total)
            log.info("╠══════════════════════════════════════════════════════╣")
            log.info("║  Improvement vs 312a:   %+.4f                     ║",
                     comb_super - comb_312a)
            log.info("║  Improvement vs v3.0.3: %+.4f                     ║",
                     comb_super - comb_v30)
            log.info("╚══════════════════════════════════════════════════════╝")

            # v2 window comparison (2022-2025)
            if args.v2_compare:
                for gend, res in [("M", result_m), ("W", result_w)]:
                    v2_results = [r for r in res["season_results"]
                                  if r["season"] >= 2022]
                    if v2_results:
                        v2_n = sum(r["n"] for r in v2_results)
                        v2_super = sum(r["brier_super"] * r["n"]
                                       for r in v2_results) / v2_n
                        v2_312a = sum(r["brier_312a"] * r["n"]
                                      for r in v2_results) / v2_n
                        log.info("  v2 window %s: Super=%.4f 312a=%.4f (n=%d)",
                                 gend, v2_super, v2_312a, v2_n)

                # Combined v2
                v2_all = []
                for res in [result_m, result_w]:
                    v2_all.extend([r for r in res["season_results"]
                                   if r["season"] >= 2022])
                if v2_all:
                    v2_n = sum(r["n"] for r in v2_all)
                    v2_comb_s = sum(r["brier_super"] * r["n"]
                                    for r in v2_all) / v2_n
                    v2_comb_a = sum(r["brier_312a"] * r["n"]
                                    for r in v2_all) / v2_n
                    v2_ll = sum(r["ll_super"] * r["n"]
                                for r in v2_all) / v2_n
                    log.info("  v2 COMBINED: Super=%.4f 312a=%.4f LL=%.4f (n=%d)",
                             v2_comb_s, v2_comb_a, v2_ll, v2_n)

    # ── Submission ──
    if not args.eval_only:
        if args.submit_only:
            # Re-run with default parameters
            result_m = evaluate_super_ensemble(data_v30, data_v31, "M")
            result_w = evaluate_super_ensemble(data_v30, data_v31, "W")

        generate_submission(data_v30, data_v31, result_m, result_w)

    elapsed = time.time() - t_start
    log.info("Total time: %.0fs (%.1f min)", elapsed, elapsed / 60)


if __name__ == "__main__":
    main()
