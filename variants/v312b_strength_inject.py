"""
v3.1.2b — Strength-Injected Offset Combiner

Architecture:
  For each tournament matchup:
    logit(p_final) = logit(p_v31) + X_strength @ w
  where X_strength = [ΔBT, ΔAdjEM, (ΔRank for Men)] — scaled.

  logit(p_v31) is a FIXED offset (not learnable).
  Only the small strength-correction weights w are learned via
  ridge-penalized maximum likelihood on expanding-window tournament OOF.

  This injects v3.0.3's opponent-adjusted strength signals into v3.1.1's
  predictions at tournament time while preserving v3.1.1's base prediction.

Usage:
  py v312b_strength_inject.py --eval-only          # Evaluation only
  py v312b_strength_inject.py --eval-only --v2-compare  # + 2022-2025 window
"""

import argparse
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler

# ── Setup ─────────────────────────────────────────────────────────────
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent
_log_file = PROJECT_ROOT / "v312b_output.txt"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(_log_file, mode="w", encoding="utf-8"),
    ],
)
log = logging.getLogger("v312b")
sys.path.insert(0, str(PROJECT_ROOT))

import v3_strength_first as v30
import v31_game_level as v31

CLIP_LO, CLIP_HI = 0.02, 0.98
RANDOM_SEED = 42
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


# ──────────────────────────────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────────────────────────────
def logit(p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def compute_ll(labels, preds):
    p = np.clip(preds, 1e-15, 1 - 1e-15)
    return -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))


def compute_brier(labels, preds):
    return np.mean((labels - preds) ** 2)


# ──────────────────────────────────────────────────────────────────────
# Strength Snapshots (from v3.0.3 models, one pass)
# ──────────────────────────────────────────────────────────────────────
def build_all_snapshots(data_v30, gender, max_season):
    """
    Compute all v3.0.3 strength model snapshots in one chronological pass.
    Snapshots for season S depend only on games through S.
    """
    prefix = "m" if gender == "M" else "w"
    reg_compact = data_v30[f"{prefix}_reg"]
    reg_detail = data_v30.get(f"{prefix}_reg_detail")
    seeds_df = data_v30[f"{prefix}_seeds"]

    seed_lookup = v30.build_seed_lookup(seeds_df)

    bt_model = v30.BradleyTerryElo()
    margin_model = v30.MarginRating()
    eff_model = v30.ScheduleAdjustedEfficiency()

    bt_snap = bt_model.fit_seasons(reg_compact, max_season)
    margin_snap = margin_model.fit_seasons(reg_compact, max_season)
    eff_snap = eff_model.fit_all_seasons(reg_compact, reg_detail, max_season)
    winpct_snap = v30.build_winpct_snapshots(reg_compact, max_season)

    massey_snap = None
    if gender == "M":
        massey_df = data_v30.get("m_massey")
        if massey_df is not None:
            massey_snap = v30.build_massey_snapshots(massey_df, max_season)

    return bt_snap, margin_snap, eff_snap, winpct_snap, massey_snap, seed_lookup


# ──────────────────────────────────────────────────────────────────────
# Combiner Feature Construction
# ──────────────────────────────────────────────────────────────────────
def build_combiner_features(game_ids, v31_preds,
                            bt_snap, margin_snap, eff_snap,
                            winpct_snap, massey_snap=None):
    """
    Build feature matrix for the offset combiner.

    Returns:
      logit_v31  : np.ndarray (n,)    — fixed offset
      X_strength : np.ndarray (n, k)  — learnable strength deltas
      feature_names: list of str
    """
    logits = []
    rows = []
    for i, (season, teamA, teamB) in enumerate(game_ids):
        p = v31_preds[i]
        logits.append(logit(p))

        bt_a = bt_snap.get((season, teamA), 1500.0)
        bt_b = bt_snap.get((season, teamB), 1500.0)
        eff_a = eff_snap.get((season, teamA), (100.0, 100.0, 0.0))
        eff_b = eff_snap.get((season, teamB), (100.0, 100.0, 0.0))

        row = [
            bt_a - bt_b,            # ΔBT
            eff_a[2] - eff_b[2],    # ΔAdjEM
        ]

        if massey_snap is not None:
            rank_a = massey_snap.get((season, teamA), 175.0)
            rank_b = massey_snap.get((season, teamB), 175.0)
            row.append(rank_a - rank_b)  # ΔRank (negative = A stronger)

        rows.append(row)

    feature_names = ["delta_bt", "delta_adjEM"]
    if massey_snap is not None:
        feature_names.append("delta_rank")

    return np.array(logits), np.array(rows), feature_names


# ──────────────────────────────────────────────────────────────────────
# Offset Combiner Training (logit_v31 as fixed offset)
# ──────────────────────────────────────────────────────────────────────
FIXED_C = 0.1  # Strong ridge penalty — only 2-3 params to learn


def fit_offset_combiner(X_str_sc, y, logit_v31, C=FIXED_C):
    """
    Fit:  logit(p) = logit_v31 + X_strength_scaled @ w
    Ridge penalty:  (1 / 2C) * ||w||^2
    Returns weights w (no intercept).
    """
    n = len(y)
    k = X_str_sc.shape[1]

    def objective(w):
        z = logit_v31 + X_str_sc @ w
        p = sigmoid(z)
        p = np.clip(p, 1e-15, 1 - 1e-15)
        nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        penalty = 0.5 / C * np.sum(w ** 2) / n
        return nll + penalty

    def gradient(w):
        z = logit_v31 + X_str_sc @ w
        p = sigmoid(z)
        residual = p - y  # (n,)
        grad_nll = X_str_sc.T @ residual / n
        grad_pen = w / (C * n)
        return grad_nll + grad_pen

    w0 = np.zeros(k)
    result = minimize(objective, w0, jac=gradient, method="L-BFGS-B")
    return result.x


# ──────────────────────────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────────────────────────
def evaluate_strength_inject(data_v30, data_v31, gender,
                             eval_start=2008, eval_end=2025):
    """
    Expanding-window evaluation of the strength-injected ridge combiner.

    1. Run v3.1.1 → raw tournament preds per season (OOF)
    2. Compute v3.0.3 strength snapshots (one pass)
    3. For each season (expanding window):
       a. Build [logit(p_v31), strength deltas] for all prior tourney games
       b. Train ridge logistic on prior data
       c. Predict current season, report metrics
    """
    if gender == "W":
        eval_start = max(eval_start, 2010)

    # ── Step 1: Run v3.1.1 ──
    log.info("=" * 60)
    log.info("[%s] Running v3.1.1 evaluation (%d-%d)...", gender,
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

    # Index v3.1.1 preds by season
    v31_by_season = {}
    for sr in r31["results"]:
        v31_by_season[sr["season"]] = {
            "preds": sr["preds"],     # raw, pre-temperature
            "labels": sr["labels"],
            "game_ids": sr["game_ids"],
        }

    # ── Step 2: v3.0.3 strength snapshots ──
    log.info("[%s] Computing v3.0.3 strength snapshots...", gender)
    t0 = time.time()
    bt_snap, margin_snap, eff_snap, winpct_snap, massey_snap, seed_lookup = \
        build_all_snapshots(data_v30, gender, eval_end)
    log.info("  Snapshots in %.0fs (BT=%d, Margin=%d, Eff=%d%s)",
             time.time() - t0, len(bt_snap), len(margin_snap), len(eff_snap),
             f", Massey={len(massey_snap)}" if massey_snap else "")

    # ── Step 2b: Run v3.0.3 eval for comparison ──
    eval_seasons = [s for s in range(eval_start, eval_end + 1) if s != 2020]
    log.info("[%s] Running v3.0.3 evaluation for comparison...", gender)
    t0 = time.time()
    r30 = v30.evaluate_expanding_window(data_v30, gender,
                                        eval_seasons=eval_seasons)
    log.info("  v3.0.3 %s done in %.0fs", gender, time.time() - t0)

    # Index v3.0.3 Brier by season
    v30_brier_by_season = {}
    if r30 and r30.get("season_results"):
        for sr in r30["season_results"]:
            v30_brier_by_season[sr["season"]] = sr["brier"]

    # ── Step 3: Expanding-window offset combiner ──
    log.info("[%s] Training offset combiner (expanding window, C=%.2f)...",
             gender, FIXED_C)
    sorted_seasons = sorted(v31_by_season)
    season_results = []

    for i, vs in enumerate(sorted_seasons):
        prior = sorted_seasons[:i]
        data_s = v31_by_season[vs]
        game_ids = data_s["game_ids"]
        labels = data_s["labels"]
        v31_preds = data_s["preds"]

        # Build features for validation season
        logit_val, X_str_val, feat_names = build_combiner_features(
            game_ids, v31_preds,
            bt_snap, margin_snap, eff_snap, winpct_snap, massey_snap,
        )

        if len(prior) >= 2:
            # Accumulate training data from prior seasons
            logit_parts, X_parts, y_parts = [], [], []
            for ps in prior:
                pd_s = v31_by_season[ps]
                lp, Xp, _ = build_combiner_features(
                    pd_s["game_ids"], pd_s["preds"],
                    bt_snap, margin_snap, eff_snap, winpct_snap, massey_snap,
                )
                logit_parts.append(lp)
                X_parts.append(Xp)
                y_parts.append(pd_s["labels"])

            logit_train = np.concatenate(logit_parts)
            X_str_train = np.vstack(X_parts)
            y_train = np.concatenate(y_parts)

            # Scale strength features only
            scaler = StandardScaler()
            X_str_train_sc = scaler.fit_transform(X_str_train)
            X_str_val_sc = scaler.transform(X_str_val)

            # Fit offset combiner
            w = fit_offset_combiner(X_str_train_sc, y_train, logit_train)

            # Predict: logit(p) = logit_v31 + X_scaled @ w
            logit_pred = logit_val + X_str_val_sc @ w
            preds = np.clip(sigmoid(logit_pred), CLIP_LO, CLIP_HI)
        else:
            # Not enough prior data — fall back to v3.1.1 temperature-calibrated
            T = r31["temperature"]
            preds = np.clip(v31.temperature_scale(v31_preds, T), CLIP_LO, CLIP_HI)
            w = None

        ll = compute_ll(labels, preds)
        br = compute_brier(labels, preds)
        acc = np.mean((preds > 0.5) == labels)

        # v3.1.1 standalone (temperature-calibrated) for comparison
        T = r31["temperature"]
        v31_cal = np.clip(v31.temperature_scale(v31_preds, T), CLIP_LO, CLIP_HI)
        br_v31 = compute_brier(labels, v31_cal)

        br_v30 = v30_brier_by_season.get(vs)

        season_results.append({
            "season": vs, "n": len(labels),
            "ll": ll, "brier": br, "acc": acc,
            "brier_v31": br_v31, "brier_v30": br_v30,
        })

        v30_str = f" v30={br_v30:.4f}" if br_v30 is not None else ""
        w_str = f" w={w}" if w is not None else " (fallback)"
        log.info("  %s %d: Brier=%.4f (v31=%.4f%s) | LL=%.4f | "
                 "Acc=%.1f%% |%s | n=%d",
                 gender, vs, br, br_v31, v30_str, ll, acc * 100,
                 w_str, len(labels))

    # ── Overall metrics ──
    total_n = sum(r["n"] for r in season_results)
    ov_ll = sum(r["ll"] * r["n"] for r in season_results) / total_n
    ov_br = sum(r["brier"] * r["n"] for r in season_results) / total_n
    ov_br_v31 = sum(r["brier_v31"] * r["n"] for r in season_results) / total_n

    v30_items = [(r["brier_v30"], r["n"]) for r in season_results
                 if r["brier_v30"] is not None]
    ov_br_v30 = (sum(b * n for b, n in v30_items) /
                 sum(n for _, n in v30_items)) if v30_items else None

    v30_str = f" v30={ov_br_v30:.4f}" if ov_br_v30 is not None else ""
    log.info("  %s OVERALL: Brier=%.4f (v31=%.4f%s) | LL=%.4f | games=%d",
             gender, ov_br, ov_br_v31, v30_str, ov_ll, total_n)

    # ── Feature importance (train on ALL data) ──
    logit_all_parts, X_all_parts, y_all_parts = [], [], []
    for s in sorted_seasons:
        d = v31_by_season[s]
        lp, Xp, _ = build_combiner_features(
            d["game_ids"], d["preds"],
            bt_snap, margin_snap, eff_snap, winpct_snap, massey_snap,
        )
        logit_all_parts.append(lp)
        X_all_parts.append(Xp)
        y_all_parts.append(d["labels"])

    logit_all = np.concatenate(logit_all_parts)
    X_all = np.vstack(X_all_parts)
    y_all = np.concatenate(y_all_parts)

    final_scaler = StandardScaler()
    X_all_sc = final_scaler.fit_transform(X_all)
    w_final = fit_offset_combiner(X_all_sc, y_all, logit_all)

    log.info("  %s Offset combiner weights (C=%.2f): %s", gender, FIXED_C,
             "  ".join(f"{fn}={c:.4f}" for fn, c in zip(feat_names, w_final)))

    return {
        "gender": gender,
        "season_results": season_results,
        "overall_ll": ov_ll,
        "overall_brier": ov_br,
        "total_games": total_n,
    }


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="v3.1.2b Offset Combiner")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--v2-compare", action="store_true")
    args = parser.parse_args()

    log.info("Loading data for v3.0.3...")
    data_v30 = v30.load_data()
    log.info("Loading data for v3.1.1...")
    data_v31 = v31.load_data()

    results = {}

    for gender in ["M", "W"]:
        r = evaluate_strength_inject(data_v30, data_v31, gender)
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
        log.info("=" * 60)
        log.info("COMBINED (M+W): LL=%.4f | Brier=%.4f | games=%d",
                 cll, cbr, t)

    # v2 comparison window
    if args.v2_compare and results:
        log.info("=" * 60)
        log.info("v2 COMPARISON WINDOW (2022-2025)")
        v2_total_ll = 0
        v2_total_br = 0
        v2_total_n = 0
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

    log.info("Done.")


if __name__ == "__main__":
    main()
