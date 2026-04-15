#!/usr/bin/env python3
"""
v3.19 — GNN Tuning Sweep
=========================
Expert-recommended tuning experiments over v3.18 champion (0.161546).

Experiments (Men v3.5 GNN focused, Women unchanged):
  E00: v3.18 baseline  (cutoff=110, neutral=1.25, no close-game)
  E01: cutoff=105
  E02: cutoff=115
  E03: neutral_weight=1.5
  E04: neutral_weight=2.0
  E05: close-game  λ=0.5  m0=4
  E06: close-game  λ=0.5  m0=6
  E07: close-game  λ=1.0  m0=4
  E08: close-game  λ=1.0  m0=6
  E09: clip [0.025, 0.975]

Each experiment runs K=7 replicates. Reports both:
  - best-of-7  (single lowest combined_v2)
  - avg-top-2-of-7  (mean of 2 lowest combined_v2)

Usage:
  python v319_tuning.py --exp E00            # single experiment
  python v319_tuning.py --exp E00 E03 E06    # multiple experiments
  python v319_tuning.py --list               # list all experiments

Sapelo2 SLURM:
  sbatch --array=0-9 submit_v319.sh
"""

import argparse
import json
import logging
import sys
import types
import warnings
from pathlib import Path

import numpy as np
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

import torch  # noqa: E402

# ─── Project ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "v319_results"

EVAL_START_SEASON = 2008
K_REPLICATES = 7

# ═══════════════════════════════════════════════════════════════════════════════
# Routing params (locked to v3.14 — identical to v3.18)
# ═══════════════════════════════════════════════════════════════════════════════
MEN_CUTOFFS = (0.4, 1.2)
MEN_K0 = 100
MEN_TAU = 10
MEN_D0_CAP = 0.20
MEN_D1_FLOOR = 0.85
MEN_D2_FLOOR = 0.80
MEN_SEEDS = [7, 42, 314, 137, 2026, 555, 999]
MEN_PATIENCE = 8

WOMEN_CUTOFFS = (0.4, 1.2)
WOMEN_K0 = 100
WOMEN_TAU = 6
WOMEN_D2_CEIL = 0.20

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("v319")


# ═══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT REGISTRY
# ═══════════════════════════════════════════════════════════════════════════════

BASELINE = {
    "men_late_day_cutoff": 110,
    "men_neutral_weight": 1.25,
    "men_late_weight_range": [0.5, 1.0],
    "men_close_game_weight": False,
    "men_close_lambda": 1.0,
    "men_close_m0": 6.0,
    "clip_lo": 0.02,
    "clip_hi": 0.98,
}


def _exp(desc, **overrides):
    cfg = dict(BASELINE)
    cfg.update(overrides)
    cfg["desc"] = desc
    return cfg


EXPERIMENTS = {
    "E00": _exp("v3.18 baseline"),
    "E01": _exp("cutoff=105", men_late_day_cutoff=105),
    "E02": _exp("cutoff=115", men_late_day_cutoff=115),
    "E03": _exp("neutral=1.5", men_neutral_weight=1.5),
    "E04": _exp("neutral=2.0", men_neutral_weight=2.0),
    "E05": _exp("close lam=0.5 m0=4",
                men_close_game_weight=True, men_close_lambda=0.5,
                men_close_m0=4.0),
    "E06": _exp("close lam=0.5 m0=6",
                men_close_game_weight=True, men_close_lambda=0.5,
                men_close_m0=6.0),
    "E07": _exp("close lam=1.0 m0=4",
                men_close_game_weight=True, men_close_lambda=1.0,
                men_close_m0=4.0),
    "E08": _exp("close lam=1.0 m0=6",
                men_close_game_weight=True, men_close_lambda=1.0,
                men_close_m0=6.0),
    "E09": _exp("clip [0.025,0.975]", clip_lo=0.025, clip_hi=0.975),
}


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers (identical to v3.18)
# ═══════════════════════════════════════════════════════════════════════════════

def logit_blend(p1, p2, alpha):
    l1 = logit(np.clip(p1, 0.001, 0.999))
    l2 = logit(np.clip(p2, 0.001, 0.999))
    return expit(alpha * l1 + (1 - alpha) * l2)


def _fit_alpha_weighted(p30_arr, p35_arr, labels, weights):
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


def _time_weights(seasons_arr, season_max, tau):
    return np.exp((seasons_arr - season_max) / tau)


def _disagreement_bin(d, cutoffs):
    for i, c in enumerate(cutoffs):
        if d <= c:
            return i
    return len(cutoffs)


# ═══════════════════════════════════════════════════════════════════════════════
# Disagreement-Gated Blend (parameterised clip)
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_blend(matched, gender, clip_lo=0.02, clip_hi=0.98):
    """LOOCV disagreement-gated α blend with parameterised clip bounds."""
    if gender == "M":
        cutoffs = list(MEN_CUTOFFS)
        k0, tau = MEN_K0, MEN_TAU
    else:
        cutoffs = list(WOMEN_CUTOFFS)
        k0, tau = WOMEN_K0, WOMEN_TAU

    n_bins = len(cutoffs) + 1
    bin_labels = []
    for i in range(n_bins):
        if i == 0:
            bin_labels.append(f"D0(le{cutoffs[0]:.2f})")
        elif i < len(cutoffs):
            bin_labels.append(f"D{i}({cutoffs[i-1]:.2f}-{cutoffs[i]:.2f})")
        else:
            bin_labels.append(f"D{i}(gt{cutoffs[-1]:.2f})")

    seasons = sorted(set(m[0] for m in matched))

    augmented = []
    for m in matched:
        season, p30, p35, lab, gid = m
        z30 = logit(np.clip(p30, 0.001, 0.999))
        z35 = logit(np.clip(p35, 0.001, 0.999))
        d = abs(z30 - z35)
        bi = _disagreement_bin(d, cutoffs)
        augmented.append((season, p30, p35, lab, gid, bi, d))

    season_results = []

    for val_s in seasons:
        other = [a for a in augmented if a[0] != val_s]
        val_games = [a for a in augmented if a[0] == val_s]

        if not val_games or len(other) < 60:
            alpha_fallback = 0.90 if gender == "M" else 0.95
            p30 = np.array([g[1] for g in val_games])
            p35 = np.array([g[2] for g in val_games])
            lab = np.array([g[3] for g in val_games])
            bp = logit_blend(p30, p35, alpha_fallback)
            bp = np.clip(bp, clip_lo, clip_hi)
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

        other_seasons = np.array([o[0] for o in other], dtype=float)
        season_max = float(max(s for s in seasons if s != val_s))
        tw = _time_weights(other_seasons, season_max, tau)

        p30_all = np.array([o[1] for o in other])
        p35_all = np.array([o[2] for o in other])
        lab_all = np.array([o[3] for o in other])
        alpha_global = _fit_alpha_weighted(p30_all, p35_all, lab_all, tw)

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

            if gender == "M":
                if bi == 0:
                    a_bin = min(a_bin, MEN_D0_CAP)
                if bi == 1:
                    a_bin = max(a_bin, MEN_D1_FLOOR)
                if bi == 2:
                    a_bin = max(a_bin, MEN_D2_FLOOR)

            if gender == "W" and bi == n_bins - 1:
                a_bin = min(a_bin, WOMEN_D2_CEIL)

            alpha_bins[bin_labels[bi]] = a_bin

        p30_arr = np.array([g[1] for g in val_games])
        p35_arr = np.array([g[2] for g in val_games])
        lab_arr = np.array([g[3] for g in val_games])
        bin_arr = np.array([g[5] for g in val_games])

        alpha_per_game = np.array([alpha_bins[bin_labels[b]] for b in bin_arr])

        l30 = logit(np.clip(p30_arr, 0.001, 0.999))
        l35 = logit(np.clip(p35_arr, 0.001, 0.999))
        bp = expit(alpha_per_game * l30 + (1 - alpha_per_game) * l35)
        bp = np.clip(bp, clip_lo, clip_hi)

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


# ═══════════════════════════════════════════════════════════════════════════════
# Scoring helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _score_windows(season_results):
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


def _score_windows_raw(season_results):
    def _window_raw(lo, hi):
        sub = [r for r in season_results if lo <= r["season"] <= hi]
        if not sub:
            return 0.0, 0
        n = sum(r["n"] for r in sub)
        s = sum(r["blend_brier"] * r["n"] for r in sub)
        return s, n

    return {
        "v2_sum_n": _window_raw(2022, 2025),
        "full_sum_n": _window_raw(2008, 2025),
        "recent_sum_n": _window_raw(2015, 2025),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Single replicate (parameterised)
# ═══════════════════════════════════════════════════════════════════════════════

def run_one_replicate(rep_id, v30_mod, v35_mod, v30_data, v35_data, cfg):
    """Run one full Men+Women evaluation with experiment config."""
    log.info("--- Replicate %d/%d ---", rep_id, K_REPLICATES)

    clip_lo = cfg["clip_lo"]
    clip_hi = cfg["clip_hi"]
    results = {}

    for gender in ["M", "W"]:
        # v3.0.3 — deterministic (no GNN), always same
        v30_results = v30_mod.evaluate_expanding_window(v30_data, gender)

        # v3.5 GNN — Men uses experiment params, Women uses defaults
        if gender == "M":
            v35_results = v35_mod.evaluate_v35(
                v35_data, gender,
                seeds=MEN_SEEDS, deterministic=True,
                late_day_cutoff=cfg["men_late_day_cutoff"],
                tourney_reweight=True,
                patience=MEN_PATIENCE,
                neutral_weight=cfg["men_neutral_weight"],
                late_weight_range=tuple(cfg["men_late_weight_range"]),
                close_game_weight=cfg["men_close_game_weight"],
                close_lambda=cfg["men_close_lambda"],
                close_m0=cfg["men_close_m0"])
        else:
            v35_results = v35_mod.evaluate_v35(
                v35_data, gender, deterministic=True)

        # Match predictions between v3.0.3 and v3.5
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

        if not matched:
            results[gender] = None
            continue

        # Blend with experiment-specific clip
        best_sr = evaluate_blend(matched, gender,
                                 clip_lo=clip_lo, clip_hi=clip_hi)
        wins = _score_windows(best_sr)
        raw = _score_windows_raw(best_sr)

        total = sum(r["n"] for r in best_sr)
        overall = sum(r["blend_brier"] * r["n"] for r in best_sr) / total

        log.info("  Rep%d %s: v2=%.6f  full=%.6f  recent=%.6f  (n=%d)",
                 rep_id, gender, wins["v2"], wins["full"],
                 wins["recent"], total)

        results[gender] = {
            "season_results": best_sr,
            "matched": matched,
            "wins": wins,
            "raw": raw,
            "overall": overall,
            "total": total,
        }

    # Combined scores
    if results.get("M") and results.get("W"):
        m_v2_s, m_v2_n = results["M"]["raw"]["v2_sum_n"]
        w_v2_s, w_v2_n = results["W"]["raw"]["v2_sum_n"]
        combined_v2 = ((m_v2_s + w_v2_s) / (m_v2_n + w_v2_n)
                       if (m_v2_n + w_v2_n) > 0 else 1.0)

        m_full_s, m_full_n = results["M"]["raw"]["full_sum_n"]
        w_full_s, w_full_n = results["W"]["raw"]["full_sum_n"]
        combined_full = ((m_full_s + w_full_s) / (m_full_n + w_full_n)
                         if (m_full_n + w_full_n) > 0 else 1.0)

        log.info("  Rep%d COMBINED: v2=%.6f  full=%.6f  | M=%.6f  W=%.6f",
                 rep_id, combined_v2, combined_full,
                 results["M"]["wins"]["v2"], results["W"]["wins"]["v2"])

        results["combined_v2"] = combined_v2
        results["combined_full"] = combined_full
        results["m_v2"] = results["M"]["wins"]["v2"]
        results["w_v2"] = results["W"]["wins"]["v2"]
    else:
        results["combined_v2"] = 1.0
        results["combined_full"] = 1.0
        results["m_v2"] = 1.0
        results["w_v2"] = 1.0

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Run one experiment (K=7 replicates, both selection strategies)
# ═══════════════════════════════════════════════════════════════════════════════

def run_experiment(exp_id, cfg, v30_mod, v35_mod, v30_data, v35_data):
    """Run K=7 replicates for one experiment. Returns JSON-serialisable dict."""
    log.info("=" * 60)
    log.info("  EXPERIMENT %s: %s", exp_id, cfg["desc"])
    log.info("  Config: cutoff=%d  neutral=%.2f  close=%s(lam=%.1f,m0=%.1f)"
             "  clip=[%.3f,%.3f]",
             cfg["men_late_day_cutoff"], cfg["men_neutral_weight"],
             cfg["men_close_game_weight"], cfg["men_close_lambda"],
             cfg["men_close_m0"], cfg["clip_lo"], cfg["clip_hi"])
    log.info("=" * 60)

    # Monkeypatch CLIP bounds in v35 module for this experiment
    old_clip_lo = v35_mod.CLIP_LO
    old_clip_hi = v35_mod.CLIP_HI
    try:
        v35_mod.CLIP_LO = cfg["clip_lo"]
        v35_mod.CLIP_HI = cfg["clip_hi"]

        all_reps = []
        for k in range(1, K_REPLICATES + 1):
            rep = run_one_replicate(k, v30_mod, v35_mod,
                                    v30_data, v35_data, cfg)
            all_reps.append(rep)
    finally:
        v35_mod.CLIP_LO = old_clip_lo
        v35_mod.CLIP_HI = old_clip_hi

    # ── Selection strategies ──────────────────────────────────────────
    cv2_vals = sorted([r["combined_v2"] for r in all_reps])
    best_of_7 = cv2_vals[0]
    avg_top_2 = float(np.mean(cv2_vals[:2]))
    mean_v2 = float(np.mean(cv2_vals))
    std_v2 = float(np.std(cv2_vals))

    # Per-replicate detail
    rep_details = []
    for i, rep in enumerate(all_reps):
        rep_details.append({
            "rep": i + 1,
            "combined_v2": rep["combined_v2"],
            "combined_full": rep["combined_full"],
            "m_v2": rep["m_v2"],
            "w_v2": rep["w_v2"],
        })

    # ── Summary ───────────────────────────────────────────────────────
    log.info("")
    log.info("  %s SUMMARY:", exp_id)
    log.info("  %-6s  %-12s  %-12s  %-12s  %-12s",
             "Rep", "M_v2", "W_v2", "Combined_v2", "Combined_full")
    for rd in rep_details:
        log.info("  %-6d  %.6f      %.6f      %.6f      %.6f",
                 rd["rep"], rd["m_v2"], rd["w_v2"],
                 rd["combined_v2"], rd["combined_full"])
    log.info("")
    log.info("  best-of-7     = %.6f", best_of_7)
    log.info("  avg-top-2-of-7 = %.6f", avg_top_2)
    log.info("  mean +/- std   = %.6f +/- %.6f", mean_v2, std_v2)
    log.info("")

    return {
        "exp_id": exp_id,
        "desc": cfg["desc"],
        "config": {k: v for k, v in cfg.items() if k != "desc"},
        "replicates": rep_details,
        "best_of_7": best_of_7,
        "avg_top_2_of_7": avg_top_2,
        "mean_v2": mean_v2,
        "std_v2": std_v2,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="v3.19 GNN tuning sweep over v3.18 champion")
    parser.add_argument("--exp", nargs="+",
                        help="Experiment IDs to run (e.g., E00 E03 E06)")
    parser.add_argument("--list", action="store_true",
                        help="List all experiments and exit")
    args = parser.parse_args()

    if args.list:
        print("\nv3.19 Experiment Registry:")
        print("-" * 60)
        for eid in sorted(EXPERIMENTS):
            cfg = EXPERIMENTS[eid]
            print(f"  {eid}: {cfg['desc']}")
            print(f"         cutoff={cfg['men_late_day_cutoff']}  "
                  f"neutral={cfg['men_neutral_weight']}  "
                  f"close={cfg['men_close_game_weight']}"
                  f"(lam={cfg['men_close_lambda']}, m0={cfg['men_close_m0']})  "
                  f"clip=[{cfg['clip_lo']}, {cfg['clip_hi']}]")
        print()
        return

    exp_ids = args.exp or ["E00"]
    for eid in exp_ids:
        if eid not in EXPERIMENTS:
            print(f"ERROR: Unknown experiment '{eid}'. Use --list to see all.")
            sys.exit(1)

    # ── Load data once ────────────────────────────────────────────────
    import v3_strength_first as v30
    import v35_gnn_topo as v35

    log.info("Loading data...")
    v35_data = v35.load_data()
    v30_data = v30.load_data()
    log.info("Data loaded.")

    OUTPUT_DIR.mkdir(exist_ok=True)
    all_results = []

    for eid in exp_ids:
        cfg = EXPERIMENTS[eid]
        result = run_experiment(eid, cfg, v30, v35, v30_data, v35_data)
        all_results.append(result)

        # Save per-experiment JSON
        out_file = OUTPUT_DIR / f"{eid}.json"
        with open(out_file, "w") as f:
            json.dump(result, f, indent=2)
        log.info("  Saved: %s", out_file)

    # ── Final comparison table ────────────────────────────────────────
    if len(all_results) > 1:
        log.info("")
        log.info("=" * 72)
        log.info("  v3.19 TUNING SWEEP RESULTS")
        log.info("=" * 72)
        log.info("  %-6s  %-24s  %-12s  %-12s  %-12s",
                 "Exp", "Description", "Best-of-7", "Avg-top-2", "Mean±Std")
        log.info("  %s", "-" * 68)
        for r in sorted(all_results, key=lambda x: x["best_of_7"]):
            log.info("  %-6s  %-24s  %.6f      %.6f      %.6f±%.6f",
                     r["exp_id"], r["desc"],
                     r["best_of_7"], r["avg_top_2_of_7"],
                     r["mean_v2"], r["std_v2"])
        log.info("")
        log.info("  v3.18 reference: combined_v2 = 0.161546 (best-of-5)")
        log.info("=" * 72)


if __name__ == "__main__":
    main()
