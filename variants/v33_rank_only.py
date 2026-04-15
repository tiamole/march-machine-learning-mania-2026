"""
v3.3 Rank-Only Ordinal Model + v3.0.3 Logit Blend
March Machine Learning Mania 2026

Concept: Build a genuinely orthogonal model that uses ONLY:
  - Tournament seed difference
  - Massey ordinal rank differences (per-system and average)
  - Log-rank transforms for smoother mapping

NO box-score features, NO game-level rolling stats, NO Elo/BT/margin.
This creates true diversity for blending with v3.0.3.

Men: seed + Massey ordinals (POM, SAG, MOR, MAS per-system diffs + avg)
Women: seed-only logistic (no Massey available)

Blend: logit α per gender, fit via expanding-window Brier minimization.
"""

import argparse
import logging
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────
RANDOM_SEED = 42
CLIP_LO, CLIP_HI = 0.02, 0.98
DATA_DIR = Path("data")

# Massey systems to use (best historical coverage + quality)
RANK_SYSTEMS = ["POM", "SAG", "MOR", "MAS"]

# Selection Sunday cutoff
SELECTION_SUNDAY_DAY = 133

# Eval ranges
MEN_EVAL_START = 2008
WOMEN_EVAL_START = 2010

# ──────────────────────────────────────────────────────────────────────
# Data Loading
# ──────────────────────────────────────────────────────────────────────
def load_data():
    data = {}
    files = {
        "m_tourney": "MNCAATourneyCompactResults.csv",
        "w_tourney": "WNCAATourneyCompactResults.csv",
        "m_seeds": "MNCAATourneySeeds.csv",
        "w_seeds": "WNCAATourneySeeds.csv",
        "m_massey": "MMasseyOrdinals.csv",
        "m_reg_compact": "MRegularSeasonCompactResults.csv",
        "w_reg_compact": "WRegularSeasonCompactResults.csv",
        "sample_sub": "SampleSubmissionStage1.csv",
    }
    for key, fname in files.items():
        path = DATA_DIR / fname
        if path.exists():
            df = pd.read_csv(path)
            data[key] = df
            log.info("Loaded %s: %d rows", fname, len(df))
        else:
            data[key] = None
            log.warning("Missing: %s", fname)
    return data


def parse_seed(s):
    return int(s[1:3])


def build_seed_lookup(seeds_df):
    if seeds_df is None:
        return {}
    return {(r["Season"], r["TeamID"]): parse_seed(r["Seed"])
            for _, r in seeds_df.iterrows()}


# ──────────────────────────────────────────────────────────────────────
# Massey Ordinal Snapshots — per-system granularity
# ──────────────────────────────────────────────────────────────────────
def build_massey_per_system(massey_df, max_season, max_day=SELECTION_SUNDAY_DAY):
    """
    Build per-system rank snapshots.
    Returns {(season, system, team_id): ordinal_rank} and
            {(season, team_id): avg_rank across available systems}.
    Uses the latest ranking day <= max_day for each (season, system).
    """
    if massey_df is None:
        return {}, {}

    df = massey_df[
        (massey_df["Season"] <= max_season) &
        (massey_df["SystemName"].isin(RANK_SYSTEMS)) &
        (massey_df["RankingDayNum"] <= max_day)
    ].copy()

    if len(df) == 0:
        return {}, {}

    # Latest day per (season, system)
    max_days = df.groupby(["Season", "SystemName"])["RankingDayNum"].transform("max")
    latest = df[df["RankingDayNum"] == max_days].copy()

    # Per-system lookup
    per_sys = {}
    for _, row in latest.iterrows():
        per_sys[(row["Season"], row["SystemName"], row["TeamID"])] = row["OrdinalRank"]

    # Average across systems per (season, team)
    avg_rank = latest.groupby(["Season", "TeamID"])["OrdinalRank"].mean()
    avg_snap = {(s, t): r for (s, t), r in avg_rank.items()}

    return per_sys, avg_snap


# ──────────────────────────────────────────────────────────────────────
# Win PCT snapshots (for women fallback)
# ──────────────────────────────────────────────────────────────────────
def build_winpct_snapshots(reg_compact, max_season):
    df = reg_compact[reg_compact["Season"] <= max_season]
    wins = df.groupby(["Season", "WTeamID"]).size().reset_index(name="W")
    losses = df.groupby(["Season", "LTeamID"]).size().reset_index(name="L")
    wins.columns = ["Season", "TeamID", "W"]
    losses.columns = ["Season", "TeamID", "L"]
    merged = pd.merge(wins, losses, on=["Season", "TeamID"], how="outer").fillna(0)
    merged["WinPct"] = merged["W"] / (merged["W"] + merged["L"]).clip(lower=1)
    return {(int(r["Season"]), int(r["TeamID"])): r["WinPct"]
            for _, r in merged.iterrows()}


# ──────────────────────────────────────────────────────────────────────
# Feature Building — Men (rank-only)
# ──────────────────────────────────────────────────────────────────────
DEFAULT_RANK = 175.0  # mid-pack fallback


def build_rank_features_men(tourney_df, seed_lookup, per_sys_snap, avg_snap):
    """
    Build rank-only features for tournament matchups (men).

    Features:
      - seed_diff (A - B, lower = stronger)
      - avg_rank_diff (A - B, lower = stronger)
      - avg_logrank_diff (log transform for smoother mapping)
      - per-system rank diffs: pom_diff, sag_diff, mor_diff, mas_diff
      - rank_spread (std of available per-system ranks, measures consensus)
    """
    rows, labels, meta = [], [], []

    for _, g in tourney_df.iterrows():
        season = g["Season"]
        wid, lid = g["WTeamID"], g["LTeamID"]

        if wid < lid:
            teamA, teamB = wid, lid
            y = 1
        else:
            teamA, teamB = lid, wid
            y = 0

        seed_a = seed_lookup.get((season, teamA), 8)
        seed_b = seed_lookup.get((season, teamB), 8)

        avg_a = avg_snap.get((season, teamA), DEFAULT_RANK)
        avg_b = avg_snap.get((season, teamB), DEFAULT_RANK)

        row = {
            "seed_diff": seed_a - seed_b,
            "avg_rank_diff": avg_a - avg_b,
            "avg_logrank_diff": math.log(avg_a + 1) - math.log(avg_b + 1),
        }

        # Per-system rank diffs
        ranks_a, ranks_b = [], []
        for sys in RANK_SYSTEMS:
            ra = per_sys_snap.get((season, sys, teamA), DEFAULT_RANK)
            rb = per_sys_snap.get((season, sys, teamB), DEFAULT_RANK)
            row[f"{sys.lower()}_diff"] = ra - rb
            ranks_a.append(ra)
            ranks_b.append(rb)

        # Rank spread: how much do systems disagree on each team?
        # Higher spread for A relative to B might indicate uncertainty
        spread_a = np.std(ranks_a) if len(ranks_a) > 1 else 0
        spread_b = np.std(ranks_b) if len(ranks_b) > 1 else 0
        row["rank_spread_diff"] = spread_a - spread_b

        rows.append(row)
        labels.append(y)
        meta.append({"Season": season, "TeamA": teamA, "TeamB": teamB})

    X = pd.DataFrame(rows)
    y = np.array(labels)
    return X, y, pd.DataFrame(meta)


# ──────────────────────────────────────────────────────────────────────
# Feature Building — Women (seed-only, no Massey)
# ──────────────────────────────────────────────────────────────────────
def build_rank_features_women(tourney_df, seed_lookup, winpct_snap):
    """
    Women have no Massey ordinals.
    Use: seed_diff, seed_logdiff, winpct_diff.
    """
    rows, labels, meta = [], [], []

    for _, g in tourney_df.iterrows():
        season = g["Season"]
        wid, lid = g["WTeamID"], g["LTeamID"]

        if wid < lid:
            teamA, teamB = wid, lid
            y = 1
        else:
            teamA, teamB = lid, wid
            y = 0

        seed_a = seed_lookup.get((season, teamA), 8)
        seed_b = seed_lookup.get((season, teamB), 8)

        wp_a = winpct_snap.get((season, teamA), 0.5)
        wp_b = winpct_snap.get((season, teamB), 0.5)

        row = {
            "seed_diff": seed_a - seed_b,
            "seed_logdiff": math.log(seed_a + 0.5) - math.log(seed_b + 0.5),
            "winpct_diff": wp_a - wp_b,
        }

        rows.append(row)
        labels.append(y)
        meta.append({"Season": season, "TeamA": teamA, "TeamB": teamB})

    X = pd.DataFrame(rows)
    y = np.array(labels)
    return X, y, pd.DataFrame(meta)


# ──────────────────────────────────────────────────────────────────────
# Model Training
# ──────────────────────────────────────────────────────────────────────
def train_rank_model(X_train, y_train, seasons_train):
    """
    Ridge logistic regression with leave-one-season-out C selection.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    best_C, best_ll = 0.2, float("inf")
    unique_s = np.unique(seasons_train)

    if len(unique_s) >= 5:
        for C_val in [0.05, 0.1, 0.2, 0.5, 1.0]:
            ll_sum, n_sum = 0.0, 0
            for s in unique_s:
                mask = seasons_train != s
                if mask.sum() < 20 or (~mask).sum() == 0:
                    continue
                clf = LogisticRegression(C=C_val, penalty="l2", solver="lbfgs",
                                         max_iter=1000, random_state=RANDOM_SEED)
                clf.fit(X_scaled[mask], y_train[mask])
                p = clf.predict_proba(X_scaled[~mask])[:, 1]
                p = np.clip(p, CLIP_LO, CLIP_HI)
                ll_sum += _manual_log_loss(y_train[~mask], p) * (~mask).sum()
                n_sum += (~mask).sum()
            if n_sum > 0:
                avg_ll = ll_sum / n_sum
                if avg_ll < best_ll:
                    best_ll = avg_ll
                    best_C = C_val

    model = LogisticRegression(C=best_C, penalty="l2", solver="lbfgs",
                                max_iter=1000, random_state=RANDOM_SEED)
    model.fit(X_scaled, y_train)
    return model, scaler, best_C


def predict_rank_model(model, scaler, X):
    X_scaled = scaler.transform(X)
    p = model.predict_proba(X_scaled)[:, 1]
    return np.clip(p, CLIP_LO, CLIP_HI)


# ──────────────────────────────────────────────────────────────────────
# Temperature Calibration
# ──────────────────────────────────────────────────────────────────────
def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def temperature_scale(probs, T):
    return sigmoid(logit(probs) / T)


def _manual_log_loss(y_true, y_pred):
    """Compute binary log loss without sklearn."""
    p = np.clip(y_pred, 1e-15, 1 - 1e-15)
    return -np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))


def fit_temperature(probs, labels, seasons=None):
    """Fit temperature via LOOCV by season."""
    if seasons is None:
        def neg_ll(T):
            p = np.clip(temperature_scale(probs, T), CLIP_LO, CLIP_HI)
            return _manual_log_loss(labels, p)
        res = minimize_scalar(neg_ll, bounds=(0.5, 3.0), method="bounded")
        return res.x

    unique_s = np.unique(seasons)
    if len(unique_s) < 3:
        return 1.0

    def neg_ll_cv(T):
        total = 0.0
        n = 0
        for s in unique_s:
            mask = seasons == s
            cnt = mask.sum()
            if cnt == 0:
                continue
            p = np.clip(temperature_scale(probs[mask], T), CLIP_LO, CLIP_HI)
            total += _manual_log_loss(labels[mask], p) * cnt
            n += cnt
        return total / max(n, 1)

    res = minimize_scalar(neg_ll_cv, bounds=(0.5, 3.0), method="bounded")
    return res.x


# ──────────────────────────────────────────────────────────────────────
# Brier Score
# ──────────────────────────────────────────────────────────────────────
def brier_score(labels, probs):
    return np.mean((probs - labels) ** 2)


# ──────────────────────────────────────────────────────────────────────
# v3.3 Expanding-Window Evaluation
# ──────────────────────────────────────────────────────────────────────
def evaluate_v33(data, gender):
    """
    Expanding-window evaluation of the rank-only model.
    Returns per-season predictions for blending.
    """
    prefix = "m" if gender == "M" else "w"
    tourney = data[f"{prefix}_tourney"]
    seeds_df = data[f"{prefix}_seeds"]

    if tourney is None or seeds_df is None:
        return None

    seed_lookup = build_seed_lookup(seeds_df)
    is_men = gender == "M"

    # Massey snapshots (men only)
    per_sys_snap, avg_snap = {}, {}
    if is_men and data.get("m_massey") is not None:
        max_season = tourney["Season"].max()
        per_sys_snap, avg_snap = build_massey_per_system(
            data["m_massey"], max_season, SELECTION_SUNDAY_DAY
        )
        log.info("  Massey per-system: %d snapshots, avg: %d snapshots",
                 len(per_sys_snap), len(avg_snap))

    # Win PCT (for women)
    winpct_snap = {}
    if not is_men:
        reg = data.get(f"{prefix}_reg_compact")
        if reg is not None:
            max_season = tourney["Season"].max()
            winpct_snap = build_winpct_snapshots(reg, max_season)

    eval_start = MEN_EVAL_START if is_men else WOMEN_EVAL_START
    available = sorted(tourney["Season"].unique())
    eval_seasons = [s for s in available if s >= eval_start and s != 2020]

    log.info("  %s v3.3 eval: %d seasons (%d-%d)",
             gender, len(eval_seasons),
             min(eval_seasons), max(eval_seasons))

    results = []

    for val_season in eval_seasons:
        train_tourney = tourney[tourney["Season"] < val_season]

        if is_men:
            X_tr, y_tr, meta_tr = build_rank_features_men(
                train_tourney, seed_lookup, per_sys_snap, avg_snap
            )
        else:
            X_tr, y_tr, meta_tr = build_rank_features_women(
                train_tourney, seed_lookup, winpct_snap
            )

        if len(X_tr) < 30:
            continue

        seasons_tr = meta_tr["Season"].values
        model, scaler, best_C = train_rank_model(X_tr, y_tr, seasons_tr)

        # Temperature
        train_probs = predict_rank_model(model, scaler, X_tr)
        T = fit_temperature(train_probs, y_tr, seasons_tr)

        # Validate
        val_tourney = tourney[tourney["Season"] == val_season]
        if is_men:
            X_val, y_val, meta_val = build_rank_features_men(
                val_tourney, seed_lookup, per_sys_snap, avg_snap
            )
        else:
            X_val, y_val, meta_val = build_rank_features_women(
                val_tourney, seed_lookup, winpct_snap
            )

        if len(X_val) == 0:
            continue

        raw_probs = predict_rank_model(model, scaler, X_val)
        cal_probs = np.clip(temperature_scale(raw_probs, T), CLIP_LO, CLIP_HI)

        ll = log_loss(y_val, cal_probs)
        bs = brier_score(y_val, cal_probs)
        acc = np.mean((cal_probs > 0.5) == y_val)

        game_ids = list(zip(
            [val_season] * len(y_val),
            meta_val["TeamA"].values,
            meta_val["TeamB"].values,
        ))

        results.append({
            "season": val_season,
            "preds": cal_probs,
            "labels": y_val,
            "game_ids": game_ids,
            "n": len(y_val),
            "brier": bs,
            "ll": ll,
            "acc": acc,
            "temperature": T,
            "C": best_C,
        })

        log.info("  %s %d: Brier=%.4f | LL=%.4f | Acc=%.1f%% | C=%.2f | T=%.3f | n=%d",
                 gender, val_season, bs, ll, acc * 100, best_C, T, len(y_val))

    if not results:
        return None

    total = sum(r["n"] for r in results)
    overall_brier = sum(r["brier"] * r["n"] for r in results) / total
    overall_ll = sum(r["ll"] * r["n"] for r in results) / total
    log.info("  %s v3.3 OVERALL: Brier=%.4f | LL=%.4f | games=%d",
             gender, overall_brier, overall_ll, total)

    return {
        "gender": gender,
        "results": results,
        "overall_brier": overall_brier,
        "overall_ll": overall_ll,
        "total_games": total,
    }


# ──────────────────────────────────────────────────────────────────────
# v3.0.3 Loader (import its evaluate_expanding_window)
# ──────────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_strength_first as v30


def run_v30(data, gender):
    """Run v3.0.3 and return results."""
    return v30.evaluate_expanding_window(data, gender)


# ──────────────────────────────────────────────────────────────────────
# Logit-Space Alpha Blend
# ──────────────────────────────────────────────────────────────────────
def match_predictions(v30_results, v33_results):
    """
    Match predictions by game_id = (season, teamA, teamB).
    Returns aligned arrays: (labels, v30_preds, v33_preds, seasons).
    """
    # Build lookup from v30
    v30_lookup = {}
    for sr in v30_results["season_results"]:
        for i, gid in enumerate(sr["game_ids"]):
            v30_lookup[gid] = sr["preds"][i]

    labels, p30, p33, seasons = [], [], [], []
    for sr in v33_results["results"]:
        for i, gid in enumerate(sr["game_ids"]):
            if gid in v30_lookup:
                labels.append(sr["labels"][i])
                p30.append(v30_lookup[gid])
                p33.append(sr["preds"][i])
                seasons.append(sr["season"])

    return (np.array(labels), np.array(p30), np.array(p33), np.array(seasons))


def logit_blend(p1, p2, alpha):
    """Blend in logit space: sigmoid(alpha * logit(p1) + (1-alpha) * logit(p2))."""
    blended = alpha * logit(p1) + (1.0 - alpha) * logit(p2)
    return np.clip(sigmoid(blended), CLIP_LO, CLIP_HI)


def fit_alpha(labels, p30, p33, seasons, method="grid"):
    """
    Fit optimal alpha via expanding-window Brier minimization.
    Uses all data up to each season to fit alpha for that season.
    """
    unique_seasons = sorted(set(seasons))

    if method == "grid":
        best_alpha, best_brier = 0.5, float("inf")
        for a in np.arange(0.0, 1.02, 0.02):
            blended = logit_blend(p30, p33, a)
            bs = brier_score(labels, blended)
            if bs < best_brier:
                best_brier = bs
                best_alpha = a
        return best_alpha

    # Expanding-window: fit on past, evaluate on current
    return None  # Handled in the main evaluation loop


def evaluate_blend(data, gender, v30_data, v33_eval):
    """
    Run expanding-window logit blend between v3.0.3 and v3.3.
    For each season S:
      1. Use all (v30, v33) predictions for seasons < S to fit alpha
      2. Apply alpha to season S predictions
      3. Compute Brier for season S

    Also computes v3.1.2a-equivalent (v30+v31) for comparison if available.
    """
    labels_all, p30_all, p33_all, seasons_all = match_predictions(v30_data, v33_eval)

    unique_seasons = sorted(set(seasons_all))
    log.info("  Matched %d games across %d seasons", len(labels_all), len(unique_seasons))

    season_results = []
    # Need at least 3 seasons of history to fit alpha
    MIN_HISTORY = 3

    for i, val_season in enumerate(unique_seasons):
        val_mask = seasons_all == val_season
        val_labels = labels_all[val_mask]
        val_p30 = p30_all[val_mask]
        val_p33 = p33_all[val_mask]
        n = val_mask.sum()

        # History for fitting alpha
        hist_mask = seasons_all < val_season
        hist_count = len(set(seasons_all[hist_mask]))

        if hist_count < MIN_HISTORY:
            # Fallback: equal blend
            alpha = 0.50
            method = "fallback"
        else:
            # Fit alpha on history
            hist_labels = labels_all[hist_mask]
            hist_p30 = p30_all[hist_mask]
            hist_p33 = p33_all[hist_mask]
            alpha = fit_alpha(hist_labels, hist_p30, hist_p33, seasons_all[hist_mask])
            method = f"a={alpha:.2f}"

        blended = logit_blend(val_p30, val_p33, alpha)
        bs_blend = brier_score(val_labels, blended)
        bs_v30 = brier_score(val_labels, val_p30)
        bs_v33 = brier_score(val_labels, val_p33)
        ll_blend = log_loss(val_labels, blended)

        season_results.append({
            "season": val_season,
            "brier_blend": bs_blend,
            "brier_v30": bs_v30,
            "brier_v33": bs_v33,
            "alpha": alpha,
            "n": n,
            "ll": ll_blend,
            "method": method,
            "preds": blended,
            "labels": val_labels,
        })

        log.info("  %s %d: blend=%.4f | v30=%.4f | v33=%.4f | LL=%.4f | %s | n=%d",
                 gender, val_season, bs_blend, bs_v30, bs_v33, ll_blend, method, n)

    if not season_results:
        return None

    total = sum(r["n"] for r in season_results)
    overall_blend = sum(r["brier_blend"] * r["n"] for r in season_results) / total
    overall_v30 = sum(r["brier_v30"] * r["n"] for r in season_results) / total
    overall_v33 = sum(r["brier_v33"] * r["n"] for r in season_results) / total
    overall_ll = sum(r["ll"] * r["n"] for r in season_results) / total

    log.info("  %s OVERALL: blend=%.4f | v30=%.4f | v33=%.4f | LL=%.4f | games=%d",
             gender, overall_blend, overall_v30, overall_v33, overall_ll, total)

    return {
        "season_results": season_results,
        "overall_blend": overall_blend,
        "overall_v30": overall_v30,
        "overall_v33": overall_v33,
        "overall_ll": overall_ll,
        "total_games": total,
    }


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="v3.3 Rank-Only + v3.0.3 Blend")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    t0 = time.time()

    # Load data
    log.info("Loading data...")
    data = load_data()

    # v3.0.3 needs its own data format (m_reg instead of m_reg_compact)
    v30_data = v30.load_data()
    log.info("Data loaded.")

    results = {}

    for gender in ["M", "W"]:
        log.info("=" * 60)
        log.info("[%s] Running v3.0.3...", gender)
        v30_eval = run_v30(v30_data, gender)
        if v30_eval is None:
            continue
        log.info("[%s] v3.0.3 done.", gender)

        log.info("[%s] Running v3.3 (rank-only)...", gender)
        v33_eval = evaluate_v33(data, gender)
        if v33_eval is None:
            continue
        log.info("[%s] v3.3 done.", gender)

        log.info("[%s] Running logit blend...", gender)
        blend_result = evaluate_blend(data, gender, v30_eval, v33_eval)
        if blend_result is None:
            continue
        log.info("[%s] Blend done.", gender)

        results[gender] = {
            "v30": v30_eval,
            "v33": v33_eval,
            "blend": blend_result,
        }

    # ── Summary ──
    if len(results) == 2:
        m_blend = results["M"]["blend"]
        w_blend = results["W"]["blend"]

        total_games = m_blend["total_games"] + w_blend["total_games"]
        combined_blend = (m_blend["overall_blend"] * m_blend["total_games"] +
                          w_blend["overall_blend"] * w_blend["total_games"]) / total_games
        combined_v30 = (m_blend["overall_v30"] * m_blend["total_games"] +
                        w_blend["overall_v30"] * w_blend["total_games"]) / total_games
        combined_v33 = (m_blend["overall_v33"] * m_blend["total_games"] +
                        w_blend["overall_v33"] * w_blend["total_games"]) / total_games
        combined_ll = (m_blend["overall_ll"] * m_blend["total_games"] +
                       w_blend["overall_ll"] * w_blend["total_games"]) / total_games

        log.info("")
        log.info("=" * 60)
        log.info("       v3.3 RANK-ONLY BLEND RESULTS")
        log.info("=" * 60)
        log.info("  v3.3 Blend Brier:    %.4f", combined_blend)
        log.info("  v3.0.3 Brier:        %.4f", combined_v30)
        log.info("  v3.3 Standalone:     %.4f", combined_v33)
        log.info("  Combined LL:         %.4f", combined_ll)
        log.info("  Total games:         %d", total_games)
        log.info("-" * 60)
        log.info("  Delta vs v3.0.3:     %+.4f", combined_blend - combined_v30)
        log.info("=" * 60)

        # v2 window (2022-2025)
        for window_name, window_seasons in [("v2 window", [2022, 2023, 2024, 2025])]:
            for g in ["M", "W"]:
                blend = results[g]["blend"]
                sr = [r for r in blend["season_results"] if r["season"] in window_seasons]
                if sr:
                    n = sum(r["n"] for r in sr)
                    bs = sum(r["brier_blend"] * r["n"] for r in sr) / n
                    v30_bs = sum(r["brier_v30"] * r["n"] for r in sr) / n
                    log.info("  %s %s: blend=%.4f v30=%.4f (n=%d)",
                             window_name, g, bs, v30_bs, n)
            # Combined v2 window
            all_sr = []
            for g in ["M", "W"]:
                all_sr.extend([r for r in results[g]["blend"]["season_results"]
                               if r["season"] in window_seasons])
            if all_sr:
                n = sum(r["n"] for r in all_sr)
                bs = sum(r["brier_blend"] * r["n"] for r in all_sr) / n
                v30_bs = sum(r["brier_v30"] * r["n"] for r in all_sr) / n
                ll = sum(r["ll"] * r["n"] for r in all_sr) / n
                log.info("  %s COMBINED: blend=%.4f v30=%.4f LL=%.4f (n=%d)",
                         window_name, bs, v30_bs, ll, n)

    elapsed = time.time() - t0
    log.info("Total time: %.0fs (%.1f min)", elapsed, elapsed / 60)


if __name__ == "__main__":
    main()
