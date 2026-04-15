"""
v3.2 Domain-Matched Three-Part Blend
=====================================

Architecture:
  1. v3.0.3  — BT-Elo + MarginRating + AdjEff + Ridge Logistic  (stable backbone)
  2. v3.1.1  — Game-level LightGBM on all regular-season games  (broad surface)
  3. v3.1.3  — Game-level LightGBM on tournament-proxy games     (domain-matched)

Blending (low-DOF):
  Combined = sigmoid( alpha * logit(v303) + (1-alpha) * [beta*logit(v311) + (1-beta)*logit(v313)] )
  → 2 parameters per gender, fitted via expanding-window on tournament labels.

v3.1.3 Tournament-Proxy Training:
  - Neutral site games: weight 5x
  - Late-season games (DayNum >= day_max - 40): weight 2x
  - Early-season games (DayNum < 50): weight 0.3x (soft downweight)
  - Stronger regularization: min_data_in_leaf=200, lambda_l2=10, feature_fraction=0.7
  - More trees w/ slower LR: lr=0.03, n_estimators=5000, early_stop=200

Key insight from v2 history & super-ensemble failure:
  - Stacking with rich features overfits on ~60-70 games/year
  - Low-DOF logit blends are robust
  - Domain matching (AN features) was the only reliable improvement
  - v3.1.3 attacks the reg-season → tournament distribution shift

Usage:
  py v32_domain_blend.py                  # Full eval + submission
  py v32_domain_blend.py --eval-only      # Evaluation only
  py v32_domain_blend.py --v2-compare     # Also show 2022-2025 window
"""

import argparse
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

# ── Setup ─────────────────────────────────────────────────────────────
warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("v32")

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
# v3.1.3: Tournament-Proxy LightGBM
# ──────────────────────────────────────────────────────────────────────
def prepare_proxy_training_data(feat_df, min_season, max_season, has_box,
                                wt_neutral=5.0, wt_late=2.0, wt_early=0.3,
                                late_window=40, early_cutoff=50):
    """
    Prepare tournament-proxy training data with domain-matched weighting.

    Key differences from v3.1.1:
      - Neutral-site games weighted 5x (was 2x)
      - Late-season games (last 40 days) weighted 2x
      - Early-season games (first 50 days) downweighted to 0.3x
      - Weights stack multiplicatively (neutral + late = 10x)
    """
    df = feat_df[
        (feat_df["season"] >= min_season) &
        (feat_df["season"] <= max_season) &
        (feat_df["games_played"] >= v31.MIN_GAMES_FOR_FEATURES) &
        (feat_df["opp_games_played"] >= v31.MIN_GAMES_FOR_FEATURES) &
        (feat_df["team_id"] < feat_df["opp_id"])
    ].copy()

    feature_cols = v31.get_feature_cols(has_box)
    X = df[feature_cols].values.astype(np.float32)
    y = df["win"].values.astype(np.float32)

    weights = np.ones(len(df), dtype=np.float32)
    days = df["day_num"].values
    locs = df["loc"].values

    # Neutral-site upweight (tournament games are neutral)
    weights[locs == 0] *= wt_neutral

    # Late-season upweight (closer to tournament form)
    max_day = days.max()
    weights[days >= (max_day - late_window)] *= wt_late

    # Early-season downweight (noisy, rosters not settled)
    weights[days < early_cutoff] *= wt_early

    meta = df[["season", "team_id", "opp_id", "day_num"]].copy()
    return X, y, weights, meta, feature_cols


def train_proxy_lgbm(X_train, y_train, weights, feature_cols,
                     X_val=None, y_val=None, val_weights=None):
    """Train a strongly-regularized LightGBM for tournament-proxy domain."""
    import lightgbm as lgb

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.03,
        "feature_fraction": 0.7,
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "min_child_samples": 200,
        "lambda_l1": 0.5,
        "lambda_l2": 10.0,
        "verbose": -1,
        "seed": 42,
        "n_jobs": -1,
    }

    dtrain = lgb.Dataset(X_train, label=y_train, weight=weights,
                         feature_name=feature_cols, free_raw_data=False)

    callbacks = [lgb.log_evaluation(period=0)]
    if X_val is not None:
        dval = lgb.Dataset(X_val, label=y_val, weight=val_weights,
                           feature_name=feature_cols, free_raw_data=False)
        callbacks.append(lgb.early_stopping(200, verbose=False))
        model = lgb.train(params, dtrain, num_boost_round=5000,
                          valid_sets=[dval], callbacks=callbacks)
    else:
        model = lgb.train(params, dtrain, num_boost_round=800,
                          callbacks=callbacks)

    return model


def evaluate_v313_expanding_window(data, gender, eval_start=2008, eval_end=2025):
    """
    Run v3.1.3 tournament-proxy evaluation with expanding window.
    Same infrastructure as v3.1.1 but with proxy training + stronger regularization.
    Returns same structure as v31.evaluate_expanding_window().
    """
    prefix = "m" if gender == "M" else "w"
    reg_detail = data[f"{prefix}_reg_detail"]
    tourney = data[f"{prefix}_tourney"]
    seeds_df = data[f"{prefix}_seeds"]
    massey_df = data.get("m_massey") if gender == "M" else None

    if reg_detail is None or tourney is None:
        return None

    seed_lookup = v31.build_seed_lookup(seeds_df)

    # Compute Elo once
    reg_compact = data[f"{prefix}_reg_compact"]
    log.info("  [v3.1.3] Computing Elo for %s...", gender)
    elo_day, elo_snap = v31.compute_elo_ratings(reg_compact, eval_end)

    # Normalize games and build as-of features once
    log.info("  [v3.1.3] Building as-of features for %s...", gender)
    games_norm = v31._normalize_games(reg_detail)
    has_box = "FGM" in games_norm.columns
    t0 = time.time()
    feat_df = v31.build_as_of_features(games_norm, max_season=eval_end, elo_day=elo_day)
    log.info("  [v3.1.3] Features built: %d rows in %.1fs", len(feat_df), time.time() - t0)

    # Build snapshots for all seasons
    all_snapshots = {}
    for season in range(eval_start, eval_end + 1):
        all_snapshots[season] = v31.build_team_snapshots(games_norm, season,
                                                         elo_snap=elo_snap)

    feature_cols = v31.get_feature_cols(has_box)

    tourney_seasons = sorted(tourney["Season"].unique())
    eval_seasons = [s for s in tourney_seasons
                    if eval_start <= s <= eval_end and s != 2020]

    results = []

    for val_season in eval_seasons:
        min_train = reg_detail["Season"].min()
        max_train = val_season - 1

        if max_train < min_train:
            continue

        # Tournament-proxy training data
        X_train, y_train, w_train, meta_train, _ = prepare_proxy_training_data(
            feat_df, min_train, max_train, has_box,
        )

        if len(X_train) < 100:
            continue

        # Early stopping split: use last season
        val_mask = meta_train["season"].values == max_train
        if val_mask.sum() > 100 and (~val_mask).sum() > 100:
            X_es = X_train[val_mask]
            y_es = y_train[val_mask]
            w_es = w_train[val_mask]
            X_tr = X_train[~val_mask]
            y_tr = y_train[~val_mask]
            w_tr = w_train[~val_mask]
            model = train_proxy_lgbm(X_tr, y_tr, w_tr, feature_cols,
                                     X_es, y_es, w_es)
        else:
            model = train_proxy_lgbm(X_train, y_train, w_train, feature_cols)

        # Predict tournament games
        team_snaps = all_snapshots.get(val_season, {})
        if len(team_snaps) < 10:
            continue

        val_tourney = tourney[tourney["Season"] == val_season]
        if len(val_tourney) == 0:
            continue

        preds = []
        labels = []
        game_ids = []
        for _, game in val_tourney.iterrows():
            w_team = game["WTeamID"]
            l_team = game["LTeamID"]

            if w_team < l_team:
                teamA, teamB = w_team, l_team
                label = 1
            else:
                teamA, teamB = l_team, w_team
                label = 0

            snap_a = team_snaps.get(teamA, None)
            snap_b = team_snaps.get(teamB, None)

            if snap_a is None or snap_b is None:
                sa = seed_lookup.get((val_season, teamA), 8)
                sb = seed_lookup.get((val_season, teamB), 8)
                prob = 1.0 / (1.0 + 10 ** (-(sb - sa) * 0.15))
            else:
                lgbm_prob = v31.predict_tournament(
                    model, feature_cols, snap_a, snap_b, has_box)
                sa = seed_lookup.get((val_season, teamA), 8)
                sb = seed_lookup.get((val_season, teamB), 8)
                seed_prob = 1.0 / (1.0 + 10 ** ((sa - sb) * 0.15))
                prob = v31.BLEND_ALPHA * lgbm_prob + (1 - v31.BLEND_ALPHA) * seed_prob

            preds.append(prob)
            labels.append(label)
            game_ids.append((val_season, teamA, teamB))

        preds = np.array(preds)
        labels = np.array(labels)

        results.append({
            "season": val_season,
            "preds": preds,
            "labels": labels,
            "game_ids": game_ids,
            "n": len(labels),
            "n_trees": model.best_iteration,
            "brier": compute_brier(labels, np.clip(preds, CLIP_LO, CLIP_HI)),
        })

        log.info("  [v3.1.3] %s %d: Brier=%.4f | n=%d | trees=%d",
                 gender, val_season, results[-1]["brier"],
                 len(labels), model.best_iteration)

    if not results:
        return None

    # Temperature calibration
    all_preds = np.concatenate([r["preds"] for r in results])
    all_labels = np.concatenate([r["labels"] for r in results])
    all_seasons = np.concatenate([np.full(r["n"], r["season"]) for r in results])

    T = v31.fit_temperature(all_preds, all_labels, seasons=all_seasons)
    log.info("  [v3.1.3] %s Temperature (LOOCV): %.3f", gender, T)

    total_brier = 0
    total_n = 0
    for r in results:
        cal = np.clip(v31.temperature_scale(r["preds"], T), CLIP_LO, CLIP_HI)
        r["brier_cal"] = compute_brier(r["labels"], cal)
        total_brier += r["brier_cal"] * r["n"]
        total_n += r["n"]

    overall_brier = total_brier / total_n
    log.info("  [v3.1.3] %s OVERALL: Brier=%.4f (cal) | games=%d", gender, overall_brier, total_n)

    return {
        "gender": gender,
        "results": results,
        "overall_brier": overall_brier,
        "temperature": T,
        "total_games": total_n,
    }


# ──────────────────────────────────────────────────────────────────────
# Three-Part Blend: Fit alpha (v30 vs LGBM) and beta (v311 vs v313)
# ──────────────────────────────────────────────────────────────────────
def match_predictions(r30, r31, r13):
    """Match per-game predictions across all 3 models by game ID.

    Returns: {season: {p30, p31, p13, labels, game_ids}} with np arrays.
    """
    # Extract from v3.0.3
    v30_preds, v30_labels = {}, {}
    for sr in r30["season_results"]:
        for i, gid in enumerate(sr["game_ids"]):
            v30_preds[gid] = sr["preds"][i]
            v30_labels[gid] = sr["labels"][i]

    # Extract from v3.1.1 (apply temperature)
    T31 = r31["temperature"]
    v31_preds = {}
    for sr in r31["results"]:
        cal = np.clip(v31.temperature_scale(sr["preds"], T31), CLIP_LO, CLIP_HI)
        for i, gid in enumerate(sr["game_ids"]):
            v31_preds[gid] = cal[i]

    # Extract from v3.1.3 (apply temperature)
    T13 = r13["temperature"]
    v13_preds = {}
    for sr in r13["results"]:
        cal = np.clip(v31.temperature_scale(sr["preds"], T13), CLIP_LO, CLIP_HI)
        for i, gid in enumerate(sr["game_ids"]):
            v13_preds[gid] = cal[i]

    # Intersection of all three
    common = sorted(set(v30_preds) & set(v31_preds) & set(v13_preds))
    log.info("    Matched %d games (v30=%d, v31=%d, v13=%d)",
             len(common), len(v30_preds), len(v31_preds), len(v13_preds))

    by_season = {}
    for gid in common:
        s = gid[0]
        if s not in by_season:
            by_season[s] = {"p30": [], "p31": [], "p13": [], "labels": [], "game_ids": []}
        by_season[s]["p30"].append(v30_preds[gid])
        by_season[s]["p31"].append(v31_preds[gid])
        by_season[s]["p13"].append(v13_preds[gid])
        by_season[s]["labels"].append(v30_labels[gid])
        by_season[s]["game_ids"].append(gid)

    for s in by_season:
        for k in ("p30", "p31", "p13", "labels"):
            by_season[s][k] = np.array(by_season[s][k])

    return by_season


def fit_alpha_beta(p30, p31, p13, labels):
    """Fit 2-parameter logit blend: alpha (v30 vs LGBM pool) and beta (v311 vs v313).

    Combined = sigmoid(alpha * logit(v30) + (1-alpha) * [beta * logit(v31) + (1-beta) * logit(v13)])

    Returns: (alpha, beta) that minimize Brier score.
    """
    l30 = logit(p30)
    l31 = logit(p31)
    l13 = logit(p13)

    def brier_loss(params):
        a, b = params
        # Clamp [0.05, 0.95] to prevent degenerate solutions
        a = np.clip(a, 0.05, 0.95)
        b = np.clip(b, 0.05, 0.95)
        lgbm_logit = b * l31 + (1 - b) * l13
        combined_logit = a * l30 + (1 - a) * lgbm_logit
        pred = np.clip(sigmoid(combined_logit), CLIP_LO, CLIP_HI)
        return np.mean((labels - pred) ** 2)

    best_brier = 1.0
    best_params = (0.5, 0.5)

    # Grid search with fine resolution (robust to local minima)
    for a in np.arange(0.1, 0.9, 0.05):
        for b in np.arange(0.1, 0.9, 0.05):
            brier = brier_loss([a, b])
            if brier < best_brier:
                best_brier = brier
                best_params = (a, b)

    # Polish with Nelder-Mead from best grid point
    res = minimize(brier_loss, best_params, method="Nelder-Mead",
                   options={"xatol": 0.001, "fatol": 1e-8, "maxiter": 500})
    if res.fun < best_brier:
        alpha = np.clip(res.x[0], 0.05, 0.95)
        beta = np.clip(res.x[1], 0.05, 0.95)
    else:
        alpha, beta = best_params

    return float(alpha), float(beta)


def fit_single_alpha(p_a, p_b, labels):
    """Fit a single logit-alpha blend between two probability arrays."""
    la = logit(p_a)
    lb = logit(p_b)

    def brier_loss(a):
        pred = np.clip(sigmoid(a * la + (1 - a) * lb), CLIP_LO, CLIP_HI)
        return np.mean((labels - pred) ** 2)

    best = (0.5, brier_loss(0.5))
    for a in np.arange(0.05, 0.96, 0.01):
        b = brier_loss(a)
        if b < best[1]:
            best = (a, b)
    return float(best[0])


# ──────────────────────────────────────────────────────────────────────
# Evaluation: Expanding-Window Three-Part Blend
# ──────────────────────────────────────────────────────────────────────
def evaluate_three_part_blend(data_v30, data_v31, gender,
                              eval_start=2008, eval_end=2025):
    """
    Run all 3 models, match predictions, do expanding-window alpha/beta fit.

    Reports per-season: v3.2 vs v3.1.2a vs v3.0.3 vs v3.1.1 vs v3.1.3.
    """
    if gender == "W":
        eval_start = max(eval_start, 2010)

    eval_seasons = [s for s in range(eval_start, eval_end + 1) if s != 2020]

    # ── Run base models ──
    log.info("=" * 60)
    log.info("[%s] Running v3.0.3...", gender)
    t0 = time.time()
    r30 = v30.evaluate_expanding_window(data_v30, gender, eval_seasons=eval_seasons)
    log.info("[%s] v3.0.3 done in %.0fs", gender, time.time() - t0)

    log.info("[%s] Running v3.1.1...", gender)
    t0 = time.time()
    r31 = v31.evaluate_expanding_window(
        data_v31, gender,
        eval_start=eval_start, eval_end=eval_end,
        weight_neutral=2.0, weight_recency=1.5,
    )
    log.info("[%s] v3.1.1 done in %.0fs", gender, time.time() - t0)

    log.info("[%s] Running v3.1.3 (tournament-proxy)...", gender)
    t0 = time.time()
    r13 = evaluate_v313_expanding_window(data_v31, gender,
                                         eval_start=eval_start, eval_end=eval_end)
    log.info("[%s] v3.1.3 done in %.0fs", gender, time.time() - t0)

    if not r30 or not r31 or not r13:
        log.warning("[%s] Missing model results, aborting", gender)
        return None

    # ── Match predictions ──
    log.info("[%s] Matching predictions...", gender)
    by_season = match_predictions(r30, r31, r13)
    sorted_seasons = sorted(by_season)

    # ── Expanding-window blend evaluation ──
    log.info("[%s] Evaluating expanding-window blend...", gender)
    season_results = []

    for i, vs in enumerate(sorted_seasons):
        prior = sorted_seasons[:i]

        p30 = by_season[vs]["p30"]
        p31 = by_season[vs]["p31"]
        p13 = by_season[vs]["p13"]
        lab = by_season[vs]["labels"]

        # Individual Brier scores
        br30 = compute_brier(lab, np.clip(p30, CLIP_LO, CLIP_HI))
        br31 = compute_brier(lab, np.clip(p31, CLIP_LO, CLIP_HI))
        br13 = compute_brier(lab, np.clip(p13, CLIP_LO, CLIP_HI))

        # v3.1.2a-style single alpha (v30 vs v31 only — no v313)
        if len(prior) >= 2:
            tp30_12a = np.concatenate([by_season[s]["p30"] for s in prior])
            tp31_12a = np.concatenate([by_season[s]["p31"] for s in prior])
            tl_12a = np.concatenate([by_season[s]["labels"] for s in prior])
            alpha_12a = fit_single_alpha(tp30_12a, tp31_12a, tl_12a)
            blended_12a = np.clip(
                sigmoid(alpha_12a * logit(p30) + (1 - alpha_12a) * logit(p31)),
                CLIP_LO, CLIP_HI)
        else:
            alpha_12a = 0.5
            blended_12a = np.clip(sigmoid(0.5 * logit(p30) + 0.5 * logit(p31)),
                                  CLIP_LO, CLIP_HI)
        br_12a = compute_brier(lab, blended_12a)

        # v3.2 three-part blend
        if len(prior) >= 3:
            tp30 = np.concatenate([by_season[s]["p30"] for s in prior])
            tp31 = np.concatenate([by_season[s]["p31"] for s in prior])
            tp13 = np.concatenate([by_season[s]["p13"] for s in prior])
            tl = np.concatenate([by_season[s]["labels"] for s in prior])
            alpha, beta = fit_alpha_beta(tp30, tp31, tp13, tl)

            lgbm_logit = beta * logit(p31) + (1 - beta) * logit(p13)
            blended_v32 = np.clip(
                sigmoid(alpha * logit(p30) + (1 - alpha) * lgbm_logit),
                CLIP_LO, CLIP_HI)
        elif len(prior) >= 2:
            # Fall back to 3-way equal logit blend
            alpha, beta = 0.40, 0.50
            lgbm_logit = beta * logit(p31) + (1 - beta) * logit(p13)
            blended_v32 = np.clip(
                sigmoid(alpha * logit(p30) + (1 - alpha) * lgbm_logit),
                CLIP_LO, CLIP_HI)
        else:
            # Too few prior seasons, simple average
            alpha, beta = 0.33, 0.50
            blended_v32 = np.clip((p30 + p31 + p13) / 3, CLIP_LO, CLIP_HI)

        br_v32 = compute_brier(lab, blended_v32)
        ll_v32 = compute_ll(lab, blended_v32)

        status = f"a={alpha:.2f} b={beta:.2f}" if len(prior) >= 3 else "fallback"

        log.info("  %s %d: v32=%.4f | 312a=%.4f | v30=%.4f | v31=%.4f | v13=%.4f | LL=%.4f | %s | n=%d",
                 gender, vs, br_v32, br_12a, br30, br31, br13, ll_v32, status, len(lab))

        season_results.append({
            "season": vs,
            "brier_v32": br_v32,
            "brier_312a": br_12a,
            "brier_v30": br30,
            "brier_v31": br31,
            "brier_v13": br13,
            "ll_v32": ll_v32,
            "n": len(lab),
            "alpha": alpha,
            "beta": beta,
            "preds_v32": blended_v32,
            "labels": lab,
            "game_ids": by_season[vs]["game_ids"],
        })

    # Overall metrics
    total_n = sum(r["n"] for r in season_results)
    overall_v32 = sum(r["brier_v32"] * r["n"] for r in season_results) / total_n
    overall_12a = sum(r["brier_312a"] * r["n"] for r in season_results) / total_n
    overall_v30 = sum(r["brier_v30"] * r["n"] for r in season_results) / total_n
    overall_v31 = sum(r["brier_v31"] * r["n"] for r in season_results) / total_n
    overall_v13 = sum(r["brier_v13"] * r["n"] for r in season_results) / total_n
    overall_ll = sum(r["ll_v32"] * r["n"] for r in season_results) / total_n

    log.info("  %s OVERALL: v32=%.4f | 312a=%.4f | v30=%.4f | v31=%.4f | v13=%.4f | LL=%.4f | games=%d",
             gender, overall_v32, overall_12a, overall_v30, overall_v31, overall_v13,
             overall_ll, total_n)

    return {
        "season_results": season_results,
        "overall_brier_v32": overall_v32,
        "overall_brier_312a": overall_12a,
        "overall_brier_v30": overall_v30,
        "overall_brier_v31": overall_v31,
        "overall_brier_v13": overall_v13,
        "overall_ll": overall_ll,
        "total_games": total_n,
    }


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="v3.2 Domain-Matched Three-Part Blend")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--v2-compare", action="store_true",
                        help="Also show 2022-2025 window stats")
    args = parser.parse_args()

    t_start = time.time()

    log.info("Loading data...")
    data_v30 = v30.load_data()
    data_v31 = v31.load_data()
    log.info("Data loaded.")

    # ── Evaluate ──
    result_m = evaluate_three_part_blend(data_v30, data_v31, "M")
    result_w = evaluate_three_part_blend(data_v30, data_v31, "W")

    if result_m and result_w:
        # Combined metrics
        total = result_m["total_games"] + result_w["total_games"]
        comb_v32 = (result_m["overall_brier_v32"] * result_m["total_games"]
                    + result_w["overall_brier_v32"] * result_w["total_games"]) / total
        comb_12a = (result_m["overall_brier_312a"] * result_m["total_games"]
                    + result_w["overall_brier_312a"] * result_w["total_games"]) / total
        comb_v30 = (result_m["overall_brier_v30"] * result_m["total_games"]
                    + result_w["overall_brier_v30"] * result_w["total_games"]) / total
        comb_v31 = (result_m["overall_brier_v31"] * result_m["total_games"]
                    + result_w["overall_brier_v31"] * result_w["total_games"]) / total
        comb_v13 = (result_m["overall_brier_v13"] * result_m["total_games"]
                    + result_w["overall_brier_v13"] * result_w["total_games"]) / total
        comb_ll = (result_m["overall_ll"] * result_m["total_games"]
                   + result_w["overall_ll"] * result_w["total_games"]) / total

        log.info("")
        log.info("=" * 58)
        log.info("         v3.2 THREE-PART BLEND RESULTS")
        log.info("=" * 58)
        log.info("  v3.2 Blend Brier:    %.4f", comb_v32)
        log.info("  v3.1.2a Blend Brier: %.4f", comb_12a)
        log.info("  v3.0.3 Brier:        %.4f", comb_v30)
        log.info("  v3.1.1 Brier:        %.4f", comb_v31)
        log.info("  v3.1.3 Brier:        %.4f", comb_v13)
        log.info("  Combined LL:         %.4f", comb_ll)
        log.info("  Total games:         %d", total)
        log.info("-" * 58)
        log.info("  Delta vs v3.1.2a:    %+.4f", comb_v32 - comb_12a)
        log.info("  Delta vs v3.0.3:     %+.4f", comb_v32 - comb_v30)
        log.info("=" * 58)

        # v2 window comparison
        if args.v2_compare:
            v2_seasons = [2022, 2023, 2024, 2025]
            for label, res in [("M", result_m), ("W", result_w)]:
                v2_sr = [r for r in res["season_results"] if r["season"] in v2_seasons]
                if v2_sr:
                    n2 = sum(r["n"] for r in v2_sr)
                    b_v32 = sum(r["brier_v32"] * r["n"] for r in v2_sr) / n2
                    b_12a = sum(r["brier_312a"] * r["n"] for r in v2_sr) / n2
                    log.info("  v2 window %s: v32=%.4f 312a=%.4f (n=%d)", label, b_v32, b_12a, n2)

            # Combined v2 window
            all_v2 = [r for r in result_m["season_results"] + result_w["season_results"]
                      if r["season"] in v2_seasons]
            if all_v2:
                n2 = sum(r["n"] for r in all_v2)
                b_v32 = sum(r["brier_v32"] * r["n"] for r in all_v2) / n2
                b_12a = sum(r["brier_312a"] * r["n"] for r in all_v2) / n2
                ll_v32 = sum(r["ll_v32"] * r["n"] for r in all_v2) / n2
                log.info("  v2 COMBINED: v32=%.4f 312a=%.4f LL=%.4f (n=%d)",
                         b_v32, b_12a, ll_v32, n2)

    elapsed = time.time() - t_start
    log.info("Total time: %.0fs (%.1f min)", elapsed, elapsed / 60)


if __name__ == "__main__":
    main()
