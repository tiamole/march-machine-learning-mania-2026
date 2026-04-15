"""
Comprehensive v3.18 evaluation per the user's 4-criteria framework:
  1) Rolling-origin vs LOOCV leakage assessment
  2) Replicate mean+variance analysis
  3) Calibration reliability curve
  4) Tail-risk exposure

We reuse the existing matched predictions by re-running the v3.0.3 +
v3.5 evaluation and redoing alpha fitting two ways:
  A) LOOCV (current) — fit alphas on all seasons except test
  B) Rolling-origin — fit alphas on seasons BEFORE test only
"""
import sys
import types
import warnings
import time
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

# ─── torch._dynamo workaround ────────────────────────────────────────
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
import v3_strength_first as v30
import v35_gnn_topo as v35

# ─── Constants (locked v3.18) ─────────────────────────────────────────
CLIP_LO, CLIP_HI = 0.025, 0.975  # tight clip for this analysis
EVAL_START = 2008

# Men
M_SEEDS = [7, 42, 314, 137, 2026, 555, 999]
M_PATIENCE = 8
M_CUTOFFS = (0.4, 1.2)
M_K0, M_TAU = 100, 10
M_D0_CAP, M_D1_FLOOR, M_D2_FLOOR = 0.20, 0.85, 0.80

# Women
W_SEEDS = [7, 42, 314]
W_PATIENCE = 8
W_CUTOFFS = (0.4, 1.2)
W_K0, W_TAU = 100, 6
W_D2_CEIL = 0.20


def logit_blend(p1, p2, alpha):
    l1 = logit(np.clip(p1, 0.001, 0.999))
    l2 = logit(np.clip(p2, 0.001, 0.999))
    return expit(alpha * l1 + (1 - alpha) * l2)


def fit_alpha_weighted(p30_arr, p35_arr, labels, weights):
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


def disagreement_bin(d, cutoffs):
    for i, c in enumerate(cutoffs):
        if d <= c:
            return i
    return len(cutoffs)


def fit_alphas_on_subset(games, gender, max_season=None):
    """Fit blend alphas on a subset of matched games.
    If max_season is set, only uses games from seasons <= max_season.
    """
    if gender == "M":
        cutoffs, k0, tau = list(M_CUTOFFS), M_K0, M_TAU
    else:
        cutoffs, k0, tau = list(W_CUTOFFS), W_K0, W_TAU

    n_bins = len(cutoffs) + 1

    if max_season is not None:
        games = [g for g in games if g[0] <= max_season]

    if len(games) < 30:
        return None

    augmented = []
    for season, p30, p35, lab, gid in games:
        z30 = logit(np.clip(p30, 0.001, 0.999))
        z35 = logit(np.clip(p35, 0.001, 0.999))
        d = abs(z30 - z35)
        bi = disagreement_bin(d, cutoffs)
        augmented.append((season, p30, p35, lab, gid, bi, d))

    all_seasons = np.array([a[0] for a in augmented], dtype=float)
    season_max = float(max(all_seasons))
    tw = np.exp((all_seasons - season_max) / tau)

    p30_all = np.array([a[1] for a in augmented])
    p35_all = np.array([a[2] for a in augmented])
    lab_all = np.array([a[3] for a in augmented])

    alpha_global = fit_alpha_weighted(p30_all, p35_all, lab_all, tw)

    alpha_bins = {}
    for bi in range(n_bins):
        idx = np.array([j for j, a in enumerate(augmented) if a[5] == bi])
        n_bin = len(idx)
        if n_bin >= 15:
            alpha_hat = fit_alpha_weighted(
                p30_all[idx], p35_all[idx], lab_all[idx], tw[idx])
            lam = n_bin / (n_bin + k0)
            a_bin = lam * alpha_hat + (1 - lam) * alpha_global
        else:
            a_bin = alpha_global

        # Apply caps/floors
        if gender == "M":
            if bi == 0: a_bin = min(a_bin, M_D0_CAP)
            if bi == 1: a_bin = max(a_bin, M_D1_FLOOR)
            if bi == 2: a_bin = max(a_bin, M_D2_FLOOR)
        if gender == "W" and bi == n_bins - 1:
            a_bin = min(a_bin, W_D2_CEIL)

        alpha_bins[bi] = a_bin

    return alpha_bins


def apply_blend(games, alpha_bins, gender):
    """Apply blend to matched games and return blended preds + labels."""
    cutoffs = list(M_CUTOFFS if gender == "M" else W_CUTOFFS)
    preds, labels, seasons = [], [], []
    for season, p30, p35, lab, gid in games:
        z30 = logit(np.clip(p30, 0.001, 0.999))
        z35 = logit(np.clip(p35, 0.001, 0.999))
        d = abs(z30 - z35)
        bi = disagreement_bin(d, cutoffs)
        alpha = alpha_bins[bi]
        bp = expit(alpha * z30 + (1 - alpha) * z35)
        bp = np.clip(bp, CLIP_LO, CLIP_HI)
        preds.append(bp)
        labels.append(lab)
        seasons.append(season)
    return np.array(preds), np.array(labels), np.array(seasons)


def run_evaluation():
    t0 = time.time()

    print("=" * 70)
    print("v3.18 COMPREHENSIVE EVALUATION (4-Criteria Framework)")
    print("=" * 70)

    # ── Load data ─────────────────────────────────────────────────────
    print("\nLoading data...")
    v30_data = v30.load_data()
    v35_data = v35.load_data()

    results_by_gender = {}

    for gender in ["M", "W"]:
        print(f"\n{'='*60}")
        print(f"[{gender}] Running evaluation...")
        print(f"{'='*60}")

        prefix = "m" if gender == "M" else "w"
        seeds = M_SEEDS if gender == "M" else W_SEEDS
        patience = M_PATIENCE if gender == "M" else W_PATIENCE
        cutoff = 110 if gender == "M" else None
        reweight = True if gender == "M" else False

        # ── v3.0.3 expanding window ──────────────────────────────────
        print(f"[{gender}] Running v3.0.3 expanding window...")
        v30_hist = v30.evaluate_expanding_window(v30_data, gender)

        # ── v3.5 GNN historical backtesting ──────────────────────────
        print(f"[{gender}] Running v3.5 GNN backtesting...")
        reg_compact = v35_data[f"{prefix}_reg"]
        tourney_compact = v35_data[f"{prefix}_tourney"]

        tourney_seasons = sorted(tourney_compact["Season"].unique())
        eval_seasons = [s for s in tourney_seasons
                        if s >= EVAL_START and s != 2020]

        season_data = {}
        for s in tourney_seasons:
            if s == 2020:
                continue
            graph_data, t2i, i2t, e_margins, e_days = v35.build_season_graph(
                reg_compact, s)
            if graph_data is None:
                continue
            s_seeds = seeds if s in eval_seasons else [42]
            all_m = []
            for sd in s_seeds:
                model = v35.train_gnn_margin(
                    graph_data.clone(), e_margins, e_days, seed=sd,
                    hidden_dim=v35.HIDDEN_DIM, n_layers=v35.N_LAYERS,
                    dropout=v35.DROPOUT, patience=patience,
                    deterministic=True,
                    late_day_cutoff=cutoff,
                    tourney_reweight=reweight)
                m_pred, labels, gids = v35.predict_tournament_margin(
                    model, graph_data, t2i,
                    tourney_compact[tourney_compact["Season"] == s])
                all_m.append(m_pred)
                del model
            if not all_m or len(all_m[0]) == 0:
                continue
            avg_margins = np.mean(all_m, axis=0)
            season_data[s] = {
                "margins": avg_margins,
                "labels": labels,
                "game_ids": gids,
            }

        # LOOCV-calibrated GNN predictions
        all_seasons_sorted = sorted(season_data.keys())
        all_m_flat = np.concatenate([season_data[s]["margins"]
                                     for s in all_seasons_sorted])
        all_l_flat = np.concatenate([season_data[s]["labels"]
                                     for s in all_seasons_sorted])
        global_s = v35.fit_margin_scale(all_m_flat, all_l_flat)

        v35_results = {"results": []}
        for val_s in eval_seasons:
            if val_s not in season_data:
                continue
            # LOOCV calibration
            other_m, other_l = [], []
            for s in all_seasons_sorted:
                if s == val_s:
                    continue
                other_m.extend(season_data[s]["margins"].tolist())
                other_l.extend(season_data[s]["labels"].tolist())
            if len(other_m) < 30:
                s_cal = 8.0
            else:
                s_cal = v35.fit_margin_scale(np.array(other_m), np.array(other_l))
            raw_margins = season_data[val_s]["margins"]
            probs = expit(raw_margins / max(s_cal, 0.1))
            probs = np.clip(probs, 0.01, 0.99)  # soft pre-clip
            v35_results["results"].append({
                "season": val_s,
                "preds": probs,
                "labels": season_data[val_s]["labels"],
                "game_ids": season_data[val_s]["game_ids"],
                "n": len(probs),
            })

        # ── Match predictions ─────────────────────────────────────────
        matched = v35.match_predictions(v30_hist, v35_results)
        print(f"[{gender}] Matched {len(matched)} games")

        seasons_avail = sorted(set(m[0] for m in matched))
        print(f"[{gender}] Seasons: {seasons_avail}")

        # ══════════════════════════════════════════════════════════════
        # CRITERION 1: Rolling-Origin vs LOOCV
        # ══════════════════════════════════════════════════════════════
        print(f"\n--- CRITERION 1: Rolling-Origin vs LOOCV [{gender}] ---")

        rolling_seasons = [s for s in seasons_avail if s >= 2015]
        loocv_briers, rolling_briers, v30only_briers = [], [], []

        for val_s in rolling_seasons:
            val_games = [m for m in matched if m[0] == val_s]
            if not val_games:
                continue

            # A) LOOCV: fit on all except val_s
            other_games = [m for m in matched if m[0] != val_s]
            loocv_alphas = fit_alphas_on_subset(other_games, gender)
            if loocv_alphas is None:
                continue
            lp, ll, _ = apply_blend(val_games, loocv_alphas, gender)
            loocv_b = np.mean((lp - ll) ** 2)
            loocv_briers.append((val_s, loocv_b, len(val_games)))

            # B) Rolling: fit on seasons < val_s only
            prior_games = [m for m in matched if m[0] < val_s]
            rolling_alphas = fit_alphas_on_subset(prior_games, gender)
            if rolling_alphas is not None:
                rp, rl, _ = apply_blend(val_games, rolling_alphas, gender)
                rolling_b = np.mean((rp - rl) ** 2)
            else:
                # Fallback: use v30 only
                rp = np.array([np.clip(m[1], CLIP_LO, CLIP_HI) for m in val_games])
                rl = np.array([m[3] for m in val_games])
                rolling_b = np.mean((rp - rl) ** 2)
            rolling_briers.append((val_s, rolling_b, len(val_games)))

            # C) v3.0.3 only
            v30p = np.array([np.clip(m[1], CLIP_LO, CLIP_HI) for m in val_games])
            v30l = np.array([m[3] for m in val_games])
            v30_b = np.mean((v30p - v30l) ** 2)
            v30only_briers.append((val_s, v30_b, len(val_games)))

        # Print per-season comparison
        print(f"\n  {'Season':>6} {'n':>4} {'LOOCV':>8} {'Rolling':>8} {'v30only':>8} {'LOOCV-Roll':>10}")
        total_loocv_n, total_loocv_b = 0, 0
        total_roll_n, total_roll_b = 0, 0
        total_v30_n, total_v30_b = 0, 0
        for (ls, lb, ln), (rs, rb, rn), (vs, vb, vn) in zip(loocv_briers, rolling_briers, v30only_briers):
            leak = lb - rb
            print(f"  {ls:>6} {ln:>4} {lb:>8.4f} {rb:>8.4f} {vb:>8.4f} {leak:>+10.4f}")
            total_loocv_n += ln; total_loocv_b += lb * ln
            total_roll_n += rn; total_roll_b += rb * rn
            total_v30_n += vn; total_v30_b += vb * vn

        avg_loocv = total_loocv_b / total_loocv_n if total_loocv_n else 0
        avg_roll = total_roll_b / total_roll_n if total_roll_n else 0
        avg_v30 = total_v30_b / total_v30_n if total_v30_n else 0
        print(f"  {'AVG':>6} {total_loocv_n:>4} {avg_loocv:>8.4f} {avg_roll:>8.4f} {avg_v30:>8.4f} {avg_loocv-avg_roll:>+10.4f}")
        print(f"\n  LOOCV leakage: {avg_loocv - avg_roll:+.4f} (negative = LOOCV looks better)")
        print(f"  v3.18 blend vs v3.0.3 only (rolling): {avg_roll - avg_v30:+.4f}")

        results_by_gender[gender] = {
            "loocv_briers": loocv_briers,
            "rolling_briers": rolling_briers,
            "v30only_briers": v30only_briers,
            "avg_loocv": avg_loocv,
            "avg_rolling": avg_roll,
            "avg_v30": avg_v30,
            "matched": matched,
        }

    # ══════════════════════════════════════════════════════════════════
    # CRITERION 2: Replicate Variance Analysis
    # ══════════════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("CRITERION 2: Replicate Variance Analysis")
    print(f"{'='*70}")

    reps = {
        1: {"M": 0.187925, "W": 0.135898, "C": 0.161912},
        2: {"M": 0.187306, "W": 0.135787, "C": 0.161546},
        3: {"M": 0.187541, "W": 0.135611, "C": 0.161576},
        4: {"M": 0.187664, "W": 0.135779, "C": 0.161722},
        5: {"M": 0.187448, "W": 0.135902, "C": 0.161675},
    }

    c_vals = [r["C"] for r in reps.values()]
    m_vals = [r["M"] for r in reps.values()]
    w_vals = [r["W"] for r in reps.values()]

    print(f"\n  Combined v2: mean={np.mean(c_vals):.6f}  std={np.std(c_vals):.6f}  range={max(c_vals)-min(c_vals):.6f}")
    print(f"  Men v2:      mean={np.mean(m_vals):.6f}  std={np.std(m_vals):.6f}")
    print(f"  Women v2:    mean={np.mean(w_vals):.6f}  std={np.std(w_vals):.6f}")
    print(f"\n  Rep2 (selected): {reps[2]['C']:.6f}")
    print(f"  Mean of all 5:   {np.mean(c_vals):.6f}")
    print(f"  Selection bias:  {reps[2]['C'] - np.mean(c_vals):+.6f}")
    print(f"\n  Top-2 mean:  {np.mean(sorted(c_vals)[:2]):.6f}")
    print(f"  Top-3 mean:  {np.mean(sorted(c_vals)[:3]):.6f}")
    print(f"  All-5 mean:  {np.mean(c_vals):.6f}")
    print(f"\n  Inter-replicate std ({np.std(c_vals):.6f}) is from BLAS nondeterminism only.")
    print(f"  This is MUCH smaller than the Brier SE (~0.004).")
    print(f"  Selection bias from best-of-5: {reps[2]['C'] - np.mean(c_vals):+.6f}")
    print(f"  → Replicate averaging would ADD ~{np.mean(c_vals) - reps[2]['C']:.4f} to score")
    print(f"    but reduce variance of the SUBMISSION (not backtest).")

    # ══════════════════════════════════════════════════════════════════
    # CRITERION 3: Calibration Reliability Curve
    # ══════════════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("CRITERION 3: Calibration & Reliability Analysis")
    print(f"{'='*70}")

    for gender in ["M", "W"]:
        matched = results_by_gender[gender]["matched"]
        # Use LOOCV alphas (our best estimate)
        other_all = matched  # use all for full eval
        alphas = fit_alphas_on_subset(other_all, gender)
        if alphas is None:
            print(f"  [{gender}] Cannot fit alphas")
            continue
        # But for calibration, we should use the proper per-season predictions
        # Re-do with LOOCV
        all_preds, all_labels = [], []
        for val_s in sorted(set(m[0] for m in matched)):
            val_games = [m for m in matched if m[0] == val_s]
            other_games = [m for m in matched if m[0] != val_s]
            loocv_a = fit_alphas_on_subset(other_games, gender)
            if loocv_a is None:
                continue
            bp, bl, _ = apply_blend(val_games, loocv_a, gender)
            all_preds.extend(bp.tolist())
            all_labels.extend(bl.tolist())

        p = np.array(all_preds)
        y = np.array(all_labels)

        print(f"\n  [{gender}] Calibration ({len(p)} games):")

        # Reliability bins
        bins = [(0.0, 0.15), (0.15, 0.30), (0.30, 0.45), (0.45, 0.55),
                (0.55, 0.70), (0.70, 0.85), (0.85, 1.0)]
        print(f"  {'Bin':>12} {'n':>5} {'MeanPred':>9} {'ActualRate':>10} {'Gap':>7}")
        for lo, hi in bins:
            mask = (p >= lo) & (p < hi)
            n = mask.sum()
            if n < 5:
                continue
            mp = p[mask].mean()
            ar = y[mask].mean()
            gap = mp - ar
            print(f"  {f'[{lo:.2f},{hi:.2f})':>12} {n:>5} {mp:>9.4f} {ar:>10.4f} {gap:>+7.4f}")

        # Overall calibration error
        cal_error = np.mean(np.abs(p - y) - np.abs(y - y.mean()))
        brier = np.mean((p - y) ** 2)
        print(f"\n  Brier score: {brier:.6f}")

        # v3.0.3 only comparison
        v30p = np.array([np.clip(m[1], CLIP_LO, CLIP_HI) for m in matched])
        v30l = np.array([m[3] for m in matched])
        v30_brier = np.mean((v30p - v30l) ** 2)
        print(f"  v3.0.3-only Brier: {v30_brier:.6f}")
        print(f"  Blend improvement: {v30_brier - brier:+.6f}")

    # ══════════════════════════════════════════════════════════════════
    # CRITERION 4: Tail-Risk Exposure (on Stage 2 submission)
    # ══════════════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("CRITERION 4: Tail-Risk Exposure (Stage 2 Submission)")
    print(f"{'='*70}")

    v318_sub = pd.read_csv("output/submission_v318_rep2.csv")
    v30_sub = pd.read_csv("output/v30_stage2_raw.csv")

    for label, sub in [("v3.18 original (0.02-0.98)", v318_sub),
                        ("v3.0.3 only (0.02-0.98)", v30_sub)]:
        preds = sub["Pred"].values
        gender_mask = sub["ID"].str.split("_").str[1].astype(int) < 2000
        print(f"\n  {label}:")
        for g, mask in [("M", gender_mask), ("W", ~gender_mask)]:
            gp = preds[mask]
            tail_bins = [
                (0.00, 0.02), (0.02, 0.05), (0.05, 0.10),
                (0.90, 0.95), (0.95, 0.98), (0.98, 1.00)
            ]
            print(f"    [{g}] Tail distribution:")
            for lo, hi in tail_bins:
                n = ((gp >= lo) & (gp < hi)).sum()
                pct = 100.0 * n / len(gp)
                # Expected Brier penalty if ALL these are wrong
                worst_case = n * (1.0 - (lo + hi) / 2) ** 2
                print(f"      [{lo:.2f},{hi:.2f}): {n:>5} ({pct:>5.1f}%) | worst-case penalty: {worst_case:.1f}")

    # Also analyze tight-clipped versions
    print(f"\n  --- Tight-clip comparison ---")
    for clip_lo, clip_hi, label in [(0.02, 0.98, "0.02-0.98"),
                                     (0.025, 0.975, "0.025-0.975"),
                                     (0.03, 0.97, "0.03-0.97"),
                                     (0.05, 0.95, "0.05-0.95")]:
        p_clip = np.clip(v318_sub["Pred"].values, clip_lo, clip_hi)
        # Compute "worst-case upset penalty" for extreme preds
        extreme_lo = (p_clip <= clip_lo + 0.001).sum()
        extreme_hi = (p_clip >= clip_hi - 0.001).sum()
        penalty_per_lo = (1.0 - clip_lo) ** 2
        penalty_per_hi = clip_hi ** 2
        max_risk = extreme_lo * penalty_per_lo + extreme_hi * penalty_per_hi
        n_total = len(p_clip)
        print(f"    [{label}]: {extreme_lo} at floor, {extreme_hi} at ceil | max upset penalty contribution = {max_risk/n_total:.6f} per game")

    # ══════════════════════════════════════════════════════════════════
    # FINAL SUMMARY
    # ══════════════════════════════════════════════════════════════════
    elapsed = time.time() - t0
    print(f"\n{'='*70}")
    print("FINAL SUMMARY")
    print(f"{'='*70}")

    for g in ["M", "W"]:
        r = results_by_gender[g]
        print(f"\n  [{g}] Rolling-origin Brier (2015-2025): {r['avg_rolling']:.6f}")
        print(f"  [{g}] LOOCV Brier (2015-2025):          {r['avg_loocv']:.6f}")
        print(f"  [{g}] v3.0.3-only Brier (2015-2025):    {r['avg_v30']:.6f}")
        print(f"  [{g}] LOOCV leakage:                    {r['avg_loocv'] - r['avg_rolling']:+.6f}")
        print(f"  [{g}] Blend value (rolling vs v30):     {r['avg_rolling'] - r['avg_v30']:+.6f}")

    # Combined rolling-origin
    all_roll_n = sum(sum(n for _, _, n in results_by_gender[g]["rolling_briers"]) for g in ["M", "W"])
    all_roll_b = sum(sum(b * n for _, b, n in results_by_gender[g]["rolling_briers"]) for g in ["M", "W"])
    all_v30_b = sum(sum(b * n for _, b, n in results_by_gender[g]["v30only_briers"]) for g in ["M", "W"])
    all_loocv_b = sum(sum(b * n for _, b, n in results_by_gender[g]["loocv_briers"]) for g in ["M", "W"])
    print(f"\n  Combined rolling-origin (2015-2025): {all_roll_b/all_roll_n:.6f}")
    print(f"  Combined LOOCV (2015-2025):          {all_loocv_b/all_roll_n:.6f}")
    print(f"  Combined v3.0.3-only (2015-2025):    {all_v30_b/all_roll_n:.6f}")
    print(f"  Combined LOOCV leakage:              {(all_loocv_b-all_roll_b)/all_roll_n:+.6f}")
    print(f"  Combined blend value (rolling):      {(all_roll_b-all_v30_b)/all_roll_n:+.6f}")

    print(f"\n  Elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    run_evaluation()
