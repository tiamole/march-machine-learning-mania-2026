"""
HELIX v1.0 — Hierarchical Ensemble Learning with Information eXchange
=====================================================================
Cross-representation stacker for March Machine Learning Mania 2026.

Representations (4 active + 1 baseline):
  R2: v3.0.3  — BT + Margin + AdjEff → Ridge logistic (strength-first)
  R3: v3.1.1  — Game-level LightGBM on 100K+ regular-season games
  R4: v3.5    — GINE GNN margin regression + topo features
  R5: Seed    — Logistic on seed_diff (historical baseline)

Stacker: Ridge LogisticRegression on 11 logit-space meta-features.
Calibration: LOOCV temperature scaling per gender.
Post-processing: E5-style inverse-confidence power gate.

Usage:
  python helix.py                    # Eval + submission
  python helix.py --eval-only        # Eval only
  python helix.py --no-r4            # Skip GNN (faster)
  python helix.py --no-power-gate    # Disable power gate
  python helix.py --stacker-C 0.05   # Override stacker regularisation
"""

import argparse
import gc
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression

# ── v3.x system imports ──
import v3_strength_first as v30
import v31_game_level as v31

try:
    import v35_gnn_topo as v35
    V35_OK = True
except Exception:
    V35_OK = False

log = logging.getLogger("HELIX")
OUTPUT_DIR = Path("output")

# ── Constants ──
CLIP_LO = 0.025
CLIP_HI = 0.975
STACKER_C = 0.1
POWER_GAMMA = 1.0
POWER_CLIP_LO = 0.2
POWER_CLIP_HI = 1.0

META_FEATURE_NAMES = [
    "logit_R2", "logit_R3", "logit_R4", "logit_R5",
    "dis_R2R3", "dis_R2R4", "dis_R3R4",
    "spread", "seed_diff", "entropy", "gender",
]


# ═══════════════════════════════════════════════════════════════════════
# Utilities
# ═══════════════════════════════════════════════════════════════════════

def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(x):
    x = np.clip(np.asarray(x, dtype=np.float64), -30, 30)
    return 1.0 / (1.0 + np.exp(-x))


def compute_brier(y_true, y_pred):
    return float(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2))


def compute_ll(y_true, y_pred):
    p = np.clip(np.asarray(y_pred), 1e-15, 1 - 1e-15)
    y = np.asarray(y_true)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def gid_key(gid):
    """Normalise game_id to canonical (season, low_team, high_team) tuple."""
    if isinstance(gid, str):
        parts = gid.split("_")
        s, a, b = int(parts[0]), int(parts[1]), int(parts[2])
    else:
        s, a, b = int(gid[0]), int(gid[1]), int(gid[2])
    return (s, min(a, b), max(a, b))


# ═══════════════════════════════════════════════════════════════════════
# Seed Utilities
# ═══════════════════════════════════════════════════════════════════════

def load_seed_lookup(data, gender):
    """Build (season, team) → seed_num mapping (1–16)."""
    key = "m_seeds" if gender == "M" else "w_seeds"
    seeds_df = data[key]
    lookup = {}
    for _, row in seeds_df.iterrows():
        num = int("".join(c for c in str(row["Seed"])[1:] if c.isdigit()))
        lookup[(row["Season"], row["TeamID"])] = num
    return lookup


def get_seed_diff(game_id, sl):
    """Positive → lower-ID team has better (lower) seed."""
    s, a, b = game_id
    return sl.get((s, b), 8) - sl.get((s, a), 8)


# ═══════════════════════════════════════════════════════════════════════
# R5: Seed Baseline Model
# ═══════════════════════════════════════════════════════════════════════

def fit_seed_model(seed_diffs, labels):
    """Fit logistic on seed_diff → P(lower-ID team wins)."""
    X = np.asarray(seed_diffs, dtype=np.float64).reshape(-1, 1)
    y = np.asarray(labels, dtype=int)
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500,
                               random_state=42)
    model.fit(X, y)
    return model


def predict_r5(seed_model, seed_diffs):
    """Predict P(lower-ID team wins) from seed_diff."""
    X = np.asarray(seed_diffs, dtype=np.float64).reshape(-1, 1)
    return np.clip(seed_model.predict_proba(X)[:, 1], CLIP_LO, CLIP_HI)


# ═══════════════════════════════════════════════════════════════════════
# Data Collection — Run Representations & Match by Game ID
# ═══════════════════════════════════════════════════════════════════════

def _index_season_results(raw, key="season_results", apply_temp=None):
    """Convert a list of per-season result dicts into {gid: pred} and {gid: label}."""
    preds, labels = {}, {}
    for sr in raw.get(key, []):
        p = sr["preds"]
        if apply_temp is not None:
            p = np.clip(apply_temp(p), CLIP_LO, CLIP_HI)
        for i, gid in enumerate(sr["game_ids"]):
            k = gid_key(gid)
            preds[k] = float(p[i])
            labels[k] = float(sr["labels"][i])
    return preds, labels


def collect_all_oof(data_v30, data_v31, data_v35, gender,
                    eval_start=2008, eval_end=2025, use_r4=True):
    """Run R2, R3, R4 evaluations and organise by season.

    Returns
    -------
    by_season : dict  {season: {r2, r3, r4, labels, game_ids, seed_diffs}}
        All arrays aligned by game_id.
    """
    if gender == "W":
        eval_start = max(eval_start, 2010)
    eval_seasons = [s for s in range(eval_start, eval_end + 1) if s != 2020]

    # ── R2: v3.0.3 ──
    log.info("  R2: v3.0.3 %s ...", gender)
    t0 = time.time()
    r2_raw = v30.evaluate_expanding_window(data_v30, gender,
                                           eval_seasons=eval_seasons)
    log.info("    Done in %.0fs", time.time() - t0)

    r2_preds, r2_labels = {}, {}
    if r2_raw and r2_raw.get("season_results"):
        r2_preds, r2_labels = _index_season_results(r2_raw)
    del r2_raw; gc.collect()

    # ── R3: v3.1.1 ──
    log.info("  R3: v3.1.1 %s ...", gender)
    t0 = time.time()
    r3_raw = v31.evaluate_expanding_window(
        data_v31, gender,
        eval_start=eval_start, eval_end=eval_end,
        weight_neutral=2.0, weight_recency=1.5,
    )
    log.info("    Done in %.0fs", time.time() - t0)

    r3_preds = {}
    if r3_raw is not None:
        T31 = r3_raw["temperature"]
        cal_fn = lambda p: np.clip(v31.temperature_scale(p, T31),  # noqa: E731
                                   CLIP_LO, CLIP_HI)
        r3_preds, _ = _index_season_results(r3_raw, key="results",
                                            apply_temp=cal_fn)
    del r3_raw; gc.collect()

    # ── R4: v3.5 GNN ──
    r4_preds = {}
    gnn_cache = OUTPUT_DIR / f"gnn_cache_{gender}.npz"
    if use_r4 and gnn_cache.exists():
        log.info("  R4: Loading cached GNN %s from %s", gender, gnn_cache)
        cached = np.load(gnn_cache, allow_pickle=True)
        for gid_str, pred in zip(cached["game_ids"], cached["preds"]):
            r4_preds[gid_key(str(gid_str))] = float(pred)
        log.info("    Loaded %d cached GNN predictions", len(r4_preds))
        del cached; gc.collect()
    elif use_r4 and V35_OK and data_v35 is not None:
        log.info("  R4: v3.5 GNN %s ...", gender)
        t0 = time.time()
        r4_raw = v35.evaluate_v35(data_v35, gender)
        log.info("    Done in %.0fs", time.time() - t0)
        if r4_raw and r4_raw.get("results"):
            r4_preds, _ = _index_season_results(r4_raw, key="results")
        del r4_raw; gc.collect()
    else:
        log.info("  R4: Skipped (V35 unavailable or --no-r4)")

    # ── Match game IDs ──
    common = sorted(set(r2_preds) & set(r3_preds))
    log.info("  Matched games: R2=%d  R3=%d  R4=%d  common(R2&R3)=%d",
             len(r2_preds), len(r3_preds), len(r4_preds), len(common))

    seed_lookup = load_seed_lookup(data_v30, gender)

    by_season = {}
    for gid in common:
        s = gid[0]
        if s not in by_season:
            by_season[s] = {"r2": [], "r3": [], "r4": [],
                            "labels": [], "game_ids": [], "seed_diffs": []}
        by_season[s]["r2"].append(r2_preds[gid])
        by_season[s]["r3"].append(r3_preds[gid])
        by_season[s]["r4"].append(r4_preds.get(gid, np.nan))
        by_season[s]["labels"].append(r2_labels[gid])
        by_season[s]["game_ids"].append(gid)
        by_season[s]["seed_diffs"].append(get_seed_diff(gid, seed_lookup))

    # Convert to arrays; fill missing R4 with mean of R2/R3
    for s in by_season:
        for k in ("r2", "r3", "r4", "labels", "seed_diffs"):
            by_season[s][k] = np.asarray(by_season[s][k], dtype=np.float64)
        mask = np.isnan(by_season[s]["r4"])
        if mask.any():
            by_season[s]["r4"][mask] = 0.5 * (
                by_season[s]["r2"][mask] + by_season[s]["r3"][mask]
            )

    return by_season


# ═══════════════════════════════════════════════════════════════════════
# Meta-Feature Construction
# ═══════════════════════════════════════════════════════════════════════

def build_meta_features(r2, r3, r4, r5, seed_diffs, gender_code,
                        has_r4=True, feature_set="full"):
    """Build meta-features from representation predictions.

    feature_set options:
      "full"    — all 11 features (with R4) or 7 (without)
      "core"    — logits + seed_diff (5 with R4, 4 without)
      "minimal" — logits only (4 with R4, 3 without)
    """
    l2 = logit(r2)
    l3 = logit(r3)
    l5 = logit(r5)

    if has_r4:
        l4 = logit(r4)
        if feature_set == "minimal":
            X = np.column_stack([l2, l3, l4])
        elif feature_set == "core":
            X = np.column_stack([
                l2, l3, l4,
                np.asarray(seed_diffs, dtype=np.float64),
            ])
        else:  # full
            all_p = np.column_stack([r2, r3, r4, r5])
            spread = np.max(all_p, axis=1) - np.min(all_p, axis=1)
            mean_p = np.clip(np.mean(all_p, axis=1), 1e-6, 1 - 1e-6)
            entropy = -(mean_p * np.log2(mean_p) + (1 - mean_p) * np.log2(1 - mean_p))
            X = np.column_stack([
                l2, l3, l4, l5,
                np.abs(l2 - l3), np.abs(l2 - l4), np.abs(l3 - l4),
                spread,
                np.asarray(seed_diffs, dtype=np.float64),
                entropy,
                np.full(len(r2), gender_code),
            ])
    else:
        if feature_set == "minimal":
            X = np.column_stack([l2, l3])
        elif feature_set == "core":
            X = np.column_stack([
                l2, l3,
                np.asarray(seed_diffs, dtype=np.float64),
            ])
        else:  # full
            all_p = np.column_stack([r2, r3, r5])
            mean_p = np.clip(np.mean(all_p, axis=1), 1e-6, 1 - 1e-6)
            entropy = -(mean_p * np.log2(mean_p) + (1 - mean_p) * np.log2(1 - mean_p))
            X = np.column_stack([
                l2, l3, l5,
                np.abs(l2 - l3),
                np.asarray(seed_diffs, dtype=np.float64),
                entropy,
                np.full(len(r2), gender_code),
            ])

    np.nan_to_num(X, nan=0.0, posinf=5.0, neginf=-5.0, copy=False)
    return X


# ═══════════════════════════════════════════════════════════════════════
# Stacker, Calibration & Power Gate
# ═══════════════════════════════════════════════════════════════════════

def fit_stacker(X, y, C=STACKER_C):
    """Ridge logistic meta-learner."""
    model = LogisticRegression(C=C, solver="lbfgs", max_iter=2000,
                               random_state=42)
    model.fit(X, np.asarray(y, dtype=int))
    return model


def loo_best_C(X, y, candidates=None):
    """LOO-CV C selection minimising Brier score."""
    if candidates is None:
        candidates = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]
    y = np.asarray(y, dtype=int)
    n = len(y)
    best_C, best_brier = candidates[0], 1.0
    for C in candidates:
        loo_preds = np.empty(n)
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            m = LogisticRegression(C=C, solver="lbfgs", max_iter=2000,
                                   random_state=42)
            m.fit(X[mask], y[mask])
            loo_preds[i] = np.clip(m.predict_proba(X[i:i+1])[0, 1],
                                   CLIP_LO, CLIP_HI)
        brier = compute_brier(y, loo_preds)
        if brier < best_brier:
            best_brier = brier
            best_C = C
    return best_C


def fit_temperature(preds, labels):
    """Fit scalar temperature T minimising Brier on held-out data."""
    def obj(T):
        return compute_brier(labels,
                             np.clip(sigmoid(logit(preds) / T), CLIP_LO, CLIP_HI))
    res = minimize_scalar(obj, bounds=(0.5, 3.0), method="bounded")
    return res.x


def power_gate(preds, gamma=POWER_GAMMA,
               clip_lo=POWER_CLIP_LO, clip_hi=POWER_CLIP_HI):
    """E5 inverse-confidence gate: pull uncertain predictions toward 0.5."""
    confidence = np.abs(2 * preds - 1)
    weight = np.clip(confidence ** gamma, clip_lo, clip_hi)
    return 0.5 + weight * (preds - 0.5)


# ═══════════════════════════════════════════════════════════════════════
# Evaluation — Expanding-Window Temporal CV
# ═══════════════════════════════════════════════════════════════════════

def evaluate_helix(data_v30, data_v31, data_v35, gender, *,
                   eval_start=2008, eval_end=2025,
                   use_r4=True, stacker_C=STACKER_C,
                   use_power_gate=True, loo_cv=False,
                   feature_set="full"):
    """Full expanding-window evaluation for one gender.

    For each validation season, the stacker is trained on all prior
    seasons and predicts the held-out season. The seed baseline model
    (R5) is also re-fit on prior data per fold.
    """
    if gender == "W":
        eval_start = max(eval_start, 2010)

    log.info("=" * 60)
    log.info("HELIX %s evaluation (%d-%d)", gender, eval_start, eval_end)

    by_season = collect_all_oof(
        data_v30, data_v31, data_v35, gender,
        eval_start=eval_start, eval_end=eval_end, use_r4=use_r4,
    )
    sorted_seasons = sorted(by_season)

    if len(sorted_seasons) < 3:
        log.warning("Too few seasons for %s — need ≥3, got %d",
                    gender, len(sorted_seasons))
        return None

    seed_lookup = load_seed_lookup(data_v30, gender)
    gender_code = 0.0 if gender == "M" else 1.0
    has_r4 = use_r4 and (V35_OK or (OUTPUT_DIR / f"gnn_cache_{gender}.npz").exists())
    season_results = []

    for idx, vs in enumerate(sorted_seasons):
        prior = sorted_seasons[:idx]
        bs = by_season[vs]
        r2, r3, r4 = bs["r2"], bs["r3"], bs["r4"]
        lab, sd, gids = bs["labels"], bs["seed_diffs"], bs["game_ids"]

        # Individual baselines
        br2 = compute_brier(lab, np.clip(r2, CLIP_LO, CLIP_HI))
        br3 = compute_brier(lab, np.clip(r3, CLIP_LO, CLIP_HI))

        # R5 — fit seed model on prior data
        if len(prior) >= 2:
            t_sd = np.concatenate([by_season[s]["seed_diffs"] for s in prior])
            t_lab = np.concatenate([by_season[s]["labels"] for s in prior])
            seed_model = fit_seed_model(t_sd, t_lab)
            r5 = predict_r5(seed_model, sd)
        else:
            r5 = np.full(len(gids), 0.5)

        # Stacker
        if len(prior) >= 3:
            # ── training features ──
            t_r2 = np.concatenate([by_season[s]["r2"] for s in prior])
            t_r3 = np.concatenate([by_season[s]["r3"] for s in prior])
            t_r4 = np.concatenate([by_season[s]["r4"] for s in prior])
            t_lab_all = np.concatenate([by_season[s]["labels"] for s in prior])
            t_sd_all = np.concatenate([by_season[s]["seed_diffs"] for s in prior])
            # R5 for training data (fit on same pool — negligible leak for 2-param model)
            t_r5 = predict_r5(seed_model, t_sd_all)

            X_train = build_meta_features(t_r2, t_r3, t_r4, t_r5,
                                          t_sd_all, gender_code,
                                          has_r4=has_r4,
                                          feature_set=feature_set)

            if loo_cv:
                best_C = loo_best_C(X_train, t_lab_all)
            else:
                best_C = stacker_C
            stacker = fit_stacker(X_train, t_lab_all, C=best_C)

            X_val = build_meta_features(r2, r3, r4, r5, sd, gender_code,
                                        has_r4=has_r4,
                                        feature_set=feature_set)
            helix_preds = np.clip(
                stacker.predict_proba(X_val)[:, 1], CLIP_LO, CLIP_HI
            )

            if use_power_gate:
                helix_preds = np.clip(power_gate(helix_preds), CLIP_LO, CLIP_HI)
        else:
            # Fallback: average of R2 and R3
            helix_preds = np.clip(0.5 * r2 + 0.5 * r3, CLIP_LO, CLIP_HI)
            best_C = None

        br_helix = compute_brier(lab, helix_preds)
        ll_helix = compute_ll(lab, helix_preds)
        acc = float(np.mean((helix_preds > 0.5) == lab))

        season_results.append({
            "season": vs, "n": len(lab),
            "brier_helix": br_helix, "brier_r2": br2, "brier_r3": br3,
            "ll_helix": ll_helix, "acc": acc, "best_C": best_C,
            "helix_preds": helix_preds, "labels": lab,
            "r2": r2, "r3": r3, "r4": r4, "r5": r5,
            "seed_diffs": sd, "game_ids": gids,
        })

        c_str = f"C={best_C}" if best_C is not None else "fallback"
        log.info("  %s %d: HELIX=%.4f | R2=%.4f | R3=%.4f | "
                 "LL=%.4f | %s | n=%d",
                 gender, vs, br_helix, br2, br3, ll_helix, c_str, len(lab))

    # ── Overall metrics ──
    total_n = sum(r["n"] for r in season_results)
    ov = lambda k: sum(r[k] * r["n"] for r in season_results) / total_n
    ov_helix = ov("brier_helix")
    ov_r2 = ov("brier_r2")
    ov_r3 = ov("brier_r3")
    ov_ll = ov("ll_helix")

    log.info("  %s OVERALL: HELIX=%.4f | R2=%.4f | R3=%.4f | "
             "LL=%.4f | games=%d",
             gender, ov_helix, ov_r2, ov_r3, ov_ll, total_n)

    # ── Post-hoc temperature ──
    all_preds = np.concatenate([r["helix_preds"] for r in season_results])
    all_labels = np.concatenate([r["labels"] for r in season_results])
    T_post = fit_temperature(all_preds, all_labels)
    cal_preds = np.clip(sigmoid(logit(all_preds) / T_post), CLIP_LO, CLIP_HI)
    cal_brier = compute_brier(all_labels, cal_preds)
    log.info("  %s Post-temp: T=%.3f → Brier=%.4f (was %.4f)",
             gender, T_post, cal_brier, ov_helix)

    # ── Train final model on ALL data ──
    all_r2 = np.concatenate([by_season[s]["r2"] for s in sorted_seasons])
    all_r3 = np.concatenate([by_season[s]["r3"] for s in sorted_seasons])
    all_r4 = np.concatenate([by_season[s]["r4"] for s in sorted_seasons])
    all_lab = np.concatenate([by_season[s]["labels"] for s in sorted_seasons])
    all_sd = np.concatenate([by_season[s]["seed_diffs"] for s in sorted_seasons])
    final_seed_model = fit_seed_model(all_sd, all_lab)
    all_r5 = predict_r5(final_seed_model, all_sd)

    X_all = build_meta_features(all_r2, all_r3, all_r4, all_r5,
                                all_sd, gender_code, has_r4=has_r4,
                                feature_set=feature_set)
    if loo_cv:
        final_C = loo_best_C(X_all, all_lab)
    else:
        final_C = stacker_C
    final_model = fit_stacker(X_all, all_lab, C=final_C)

    coefs = final_model.coef_[0]
    log.info("  %s Final model (C=%.2f, %d features):",
             gender, final_C, X_all.shape[1])
    for i, c in enumerate(coefs):
        log.info("    feat[%d]: %.4f", i, c)
    log.info("    intercept: %.4f", final_model.intercept_[0])

    # Slim down season_results to save memory (drop large arrays)
    slim_results = []
    for r in season_results:
        slim_results.append({k: r[k] for k in
            ("season", "n", "brier_helix", "brier_r2", "brier_r3",
             "ll_helix", "acc", "best_C")})
    del by_season, season_results; gc.collect()

    return {
        "gender": gender,
        "season_results": slim_results,
        "overall_brier": ov_helix,
        "overall_r2": ov_r2, "overall_r3": ov_r3,
        "overall_ll": ov_ll,
        "total_games": total_n,
        "final_model": final_model,
        "final_seed_model": final_seed_model,
        "post_temperature": T_post,
        "seed_lookup": load_seed_lookup(data_v30, gender),
    }


# ═══════════════════════════════════════════════════════════════════════
# Submission Generation
# ═══════════════════════════════════════════════════════════════════════

def generate_submission(data_v30, data_v31, result_m, result_w, *,
                        use_power_gate=True, has_r4=False, feature_set="full"):
    """Generate submission CSV using trained HELIX stackers."""
    log.info("=" * 60)
    log.info("Generating HELIX submission...")

    # ── Base-model submissions ──
    log.info("  Running v3.0.3 submission ...")
    sub_30 = v30.generate_submission(data_v30)
    log.info("  Running v3.1.1 submission ...")
    sub_31 = v31.generate_submission(data_v31,
                                     weight_neutral=2.0, weight_recency=1.5)

    merged = sub_30.merge(sub_31, on="ID", suffixes=("_v30", "_v31"))

    parts = merged["ID"].str.split("_", expand=True)
    merged["Season"] = parts[0].astype(int)
    merged["TeamA"] = parts[1].astype(int)
    merged["TeamB"] = parts[2].astype(int)

    preds = []
    for _, row in merged.iterrows():
        p30 = row["Pred_v30"]
        p31 = row["Pred_v31"]
        s, a, b = row["Season"], row["TeamA"], row["TeamB"]

        is_men = 1000 <= a <= 1999
        gender = "M" if is_men else "W"
        result = result_m if is_men else result_w
        gender_code = 0.0 if is_men else 1.0

        if result is not None and result["final_model"] is not None:
            sl = result["seed_lookup"]
            sd = get_seed_diff((s, a, b), sl)

            # R4 not available at submission time without v35 predict mode
            # → fall back to mean of R2, R3
            r4_val = 0.5 * p30 + 0.5 * p31

            r5_val = predict_r5(result["final_seed_model"],
                                np.array([sd]))[0]

            X = build_meta_features(
                np.array([p30]), np.array([p31]),
                np.array([r4_val]), np.array([r5_val]),
                np.array([sd]), gender_code,
                has_r4=has_r4,
                feature_set=feature_set,
            )
            p = result["final_model"].predict_proba(X)[0, 1]

            # Temperature scaling
            T = result["post_temperature"]
            p = float(sigmoid(logit(np.array([p])) / T)[0])

            # Power gate
            if use_power_gate:
                p = float(power_gate(np.array([p]))[0])
        else:
            p = float(0.5 * p30 + 0.5 * p31)

        preds.append(np.clip(p, CLIP_LO, CLIP_HI))

    merged["Pred"] = preds
    submission = merged[["ID", "Pred"]].copy()

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / "submission_helix.csv"
    submission.to_csv(out_path, index=False)
    log.info("  Submission: %s (%d rows)", out_path, len(submission))
    log.info("  Pred stats: mean=%.4f  median=%.4f  std=%.4f",
             submission["Pred"].mean(), submission["Pred"].median(),
             submission["Pred"].std())
    return submission


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="HELIX v1.0 — Cross-Representation Stacker")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--submit-only", action="store_true")
    parser.add_argument("--no-r4", action="store_true",
                        help="Skip v3.5 GNN (faster evaluation)")
    parser.add_argument("--no-power-gate", action="store_true",
                        help="Disable E5 power gate")
    parser.add_argument("--stacker-C", type=float, default=STACKER_C,
                        help="Stacker regularization (default: 0.1)")
    parser.add_argument("--loo-cv", action="store_true",
                        help="Use LOO-CV to select C per fold")
    parser.add_argument("--features", choices=["full", "core", "minimal"],
                        default="full",
                        help="Feature set: full(11), core(logits+seed), minimal(3 logits)")
    parser.add_argument("--v2-compare", action="store_true",
                        help="Show 2022-2025 window metrics")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    use_r4 = not args.no_r4
    use_pg = not args.no_power_gate
    t_start = time.time()

    # ── Load data ──
    log.info("Loading data ...")
    data_v30 = v30.load_data()
    data_v31 = v31.load_data()
    data_v35 = v35.load_data() if (use_r4 and V35_OK) else None
    log.info("Data loaded.")

    # ── Evaluate ──
    result_m, result_w = None, None
    if not args.submit_only:
        result_m = evaluate_helix(
            data_v30, data_v31, data_v35, "M",
            use_r4=use_r4, stacker_C=args.stacker_C,
            use_power_gate=use_pg, loo_cv=args.loo_cv,
            feature_set=args.features,
        )
        gc.collect()
        result_w = evaluate_helix(
            data_v30, data_v31, data_v35, "W",
            use_r4=use_r4, stacker_C=args.stacker_C,
            use_power_gate=use_pg, loo_cv=args.loo_cv,
            feature_set=args.features,
        )

        if result_m and result_w:
            total = result_m["total_games"] + result_w["total_games"]
            comb = lambda k: (result_m[k] * result_m["total_games"]
                              + result_w[k] * result_w["total_games"]) / total

            log.info("")
            log.info("╔══════════════════════════════════════════════════════════╗")
            log.info("║            HELIX v1.0 COMBINED RESULTS                  ║")
            log.info("╠══════════════════════════════════════════════════════════╣")
            log.info("║  HELIX Brier:      %.4f                               ║",
                     comb("overall_brier"))
            log.info("║  R2 (v3.0.3):      %.4f                               ║",
                     comb("overall_r2"))
            log.info("║  R3 (v3.1.1):      %.4f                               ║",
                     comb("overall_r3"))
            log.info("║  Combined LL:      %.4f                               ║",
                     comb("overall_ll"))
            log.info("║  Total games:      %d                                  ║",
                     total)
            log.info("╠══════════════════════════════════════════════════════════╣")
            log.info("║  Δ vs R2 (v3.0.3): %+.4f                              ║",
                     comb("overall_brier") - comb("overall_r2"))
            log.info("║  Δ vs R3 (v3.1.1): %+.4f                              ║",
                     comb("overall_brier") - comb("overall_r3"))
            log.info("╚══════════════════════════════════════════════════════════╝")

            if args.v2_compare:
                for gnd, res in [("M", result_m), ("W", result_w)]:
                    v2w = [r for r in res["season_results"]
                           if r["season"] >= 2022]
                    if v2w:
                        n = sum(r["n"] for r in v2w)
                        bh = sum(r["brier_helix"] * r["n"] for r in v2w) / n
                        b2 = sum(r["brier_r2"] * r["n"] for r in v2w) / n
                        log.info("  v2 window %s: HELIX=%.4f R2=%.4f (n=%d)",
                                 gnd, bh, b2, n)

    # ── Submission ──
    if not args.eval_only:
        if args.submit_only:
            result_m = evaluate_helix(
                data_v30, data_v31, data_v35, "M",
                use_r4=use_r4, stacker_C=args.stacker_C,
                use_power_gate=use_pg, loo_cv=args.loo_cv,
                feature_set=args.features,
            )
            result_w = evaluate_helix(
                data_v30, data_v31, data_v35, "W",
                use_r4=use_r4, stacker_C=args.stacker_C,
                use_power_gate=use_pg, loo_cv=args.loo_cv,
                feature_set=args.features,
            )

        generate_submission(data_v30, data_v31, result_m, result_w,
                            use_power_gate=use_pg,
                            has_r4=use_r4 and V35_OK,
                            feature_set=args.features)

    elapsed = time.time() - t_start
    log.info("Total time: %.0fs (%.1f min)", elapsed, elapsed / 60)


if __name__ == "__main__":
    main()
