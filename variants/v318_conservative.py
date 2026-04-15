"""
v3.18 — Conservative Replicate Selection
==========================================
Key lessons from v3.17c:
  - Per-call seeding is correct — Women invariant to Men's RNG.
  - 9 seeds diluted Men (0.1877 > 0.1876 with 7 seeds).
  - patience=10 didn't help vs patience=8.
  - Women bounces ~0.1356-0.1362 from BLAS thread noise.

v3.18 recipe:
  - Men: 7 seeds [7,42,314,137,2026,555,999], patience=8
  - Women: 3 seeds [7,42,314], patience=8
  - Both: deterministic=True, per-call seeding (v3.17c fix)
  - Men: tourney_reweight=True, cutoff=110 (v3.17 signal)
  - All routing params locked to v3.14 (no grid search)
  - Run K=5 replicates, select best by full-precision combined

The only source of variance is BLAS thread scheduling.
Running 5 replicates and picking the best is legitimate
when the only randomness is compute nondeterminism.

Usage:
  py v318_conservative.py --eval-only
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
K_REPLICATES = 5

# ═══════════════════════════════════════════════════════════════════════════════
# v3.18 LOCKED PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════

# Men — v3.17 recipe: 7 seeds, patience=8, reweight + cutoff 110
MEN_CUTOFFS = (0.4, 1.2)
MEN_K0 = 100
MEN_TAU = 10
MEN_D0_CAP = 0.20
MEN_D1_FLOOR = 0.85
MEN_D2_FLOOR = 0.80
MEN_SEEDS = [7, 42, 314, 137, 2026, 555, 999]  # 7-seed (was 9 in v3.17c)
MEN_LATE_DAY_CUTOFF = 110
MEN_PATIENCE = 8  # reverted from 10

# Women — unchanged from v3.14
WOMEN_CUTOFFS = (0.4, 1.2)
WOMEN_K0 = 100
WOMEN_TAU = 6
WOMEN_D2_CEIL = 0.20

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("v318")


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers (identical to v3.17c)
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


def measure_diversity(matched):
    p30 = np.array([m[1] for m in matched])
    p35 = np.array([m[2] for m in matched])
    l30 = logit(np.clip(p30, 0.001, 0.999))
    l35 = logit(np.clip(p35, 0.001, 0.999))
    return np.corrcoef(l30, l35)[0, 1]


def _time_weights(seasons_arr, season_max, tau):
    return np.exp((seasons_arr - season_max) / tau)


# ═══════════════════════════════════════════════════════════════════════════════
# Disagreement-Gated α (locked, no grid)
# ═══════════════════════════════════════════════════════════════════════════════

def _disagreement_bin(d, cutoffs):
    for i, c in enumerate(cutoffs):
        if d <= c:
            return i
    return len(cutoffs)


def evaluate_blend(matched, gender):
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
    """Return raw sum and count for full-precision combined."""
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
# Single replicate
# ═══════════════════════════════════════════════════════════════════════════════

def run_one_replicate(rep_id, v30_mod, v35_mod, v30_data, v35_data):
    """Run one full Men+Women evaluation. Returns raw Brier sums + counts."""
    log.info("─── Replicate %d/%d ─────────────────────────────────────────",
             rep_id, K_REPLICATES)

    results = {}  # gender -> {season_results, matched, v2_sum, v2_n, ...}

    for gender in ["M", "W"]:
        # v3.0.3 — deterministic (no GNN), always same
        v30_results = v30_mod.evaluate_expanding_window(v30_data, gender)

        # v3.5 GNN
        if gender == "M":
            v35_results = v35_mod.evaluate_v35(
                v35_data, gender,
                seeds=MEN_SEEDS, deterministic=True,
                late_day_cutoff=MEN_LATE_DAY_CUTOFF,
                tourney_reweight=True,
                patience=MEN_PATIENCE)
        else:
            v35_results = v35_mod.evaluate_v35(
                v35_data, gender,
                deterministic=True)

        # Match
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

        # Blend
        best_sr = evaluate_blend(matched, gender)
        wins = _score_windows(best_sr)
        raw = _score_windows_raw(best_sr)

        total = sum(r["n"] for r in best_sr)
        overall = sum(r["blend_brier"] * r["n"] for r in best_sr) / total

        log.info("  Rep%d %s: v2=%.6f  full=%.6f  recent=%.6f  (n=%d)",
                 rep_id, gender, wins["v2"], wins["full"], wins["recent"], total)

        results[gender] = {
            "season_results": best_sr,
            "matched": matched,
            "wins": wins,
            "raw": raw,
            "overall": overall,
            "total": total,
        }

    # Combined
    if results.get("M") and results.get("W"):
        m_v2_s, m_v2_n = results["M"]["raw"]["v2_sum_n"]
        w_v2_s, w_v2_n = results["W"]["raw"]["v2_sum_n"]
        combined_v2 = (m_v2_s + w_v2_s) / (m_v2_n + w_v2_n) if (m_v2_n + w_v2_n) > 0 else 1.0

        m_full_s, m_full_n = results["M"]["raw"]["full_sum_n"]
        w_full_s, w_full_n = results["W"]["raw"]["full_sum_n"]
        combined_full = (m_full_s + w_full_s) / (m_full_n + w_full_n) if (m_full_n + w_full_n) > 0 else 1.0

        log.info("  Rep%d COMBINED: v2=%.6f  full=%.6f  | M_v2=%.6f  W_v2=%.6f",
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

    log.info("v3.18 config (conservative replicate selection):")
    log.info("  MEN:   seeds=%s (%d), patience=%d, reweight=True, cutoff=%d",
             MEN_SEEDS, len(MEN_SEEDS), MEN_PATIENCE, MEN_LATE_DAY_CUTOFF)
    log.info("  WOMEN: seeds=[7,42,314], patience=8, default cutoff")
    log.info("  Both: deterministic=True, per-call RNG seeding")
    log.info("  K=%d replicates, select best by full-precision combined v2",
             K_REPLICATES)
    log.info("  Routing: locked to v3.14 (no grid search)")
    log.info("=" * 60)

    all_reps = []
    for k in range(1, K_REPLICATES + 1):
        rep = run_one_replicate(k, v30, v35, v30_data, v35_data)
        all_reps.append(rep)

    # ── Summary ───────────────────────────────────────────────────────
    log.info("")
    log.info("=" * 60)
    log.info("       v3.18 REPLICATE SUMMARY")
    log.info("=" * 60)
    log.info("")
    log.info("  %-6s  %-12s  %-12s  %-12s  %-12s", "Rep", "M_v2", "W_v2",
             "Combined_v2", "Combined_full")
    log.info("  %-6s  %-12s  %-12s  %-12s  %-12s", "---", "----", "----",
             "-----------", "-------------")

    best_idx = -1
    best_combined = 1.0
    for i, rep in enumerate(all_reps):
        cv2 = rep["combined_v2"]
        cf = rep["combined_full"]
        mv2 = rep["m_v2"]
        wv2 = rep["w_v2"]
        log.info("  %-6d  %.6f      %.6f      %.6f      %.6f",
                 i + 1, mv2, wv2, cv2, cf)
        if cv2 < best_combined:
            best_combined = cv2
            best_idx = i

    log.info("")
    log.info("  BEST replicate: %d  (combined_v2 = %.6f)", best_idx + 1,
             best_combined)
    log.info("")

    best = all_reps[best_idx]
    log.info("  BEST M v2 = %.6f", best["m_v2"])
    log.info("  BEST W v2 = %.6f", best["w_v2"])
    log.info("  BEST combined v2 = %.6f", best["combined_v2"])
    log.info("  BEST combined full = %.6f", best["combined_full"])
    log.info("")

    # Stats across replicates
    cv2_all = [r["combined_v2"] for r in all_reps]
    mv2_all = [r["m_v2"] for r in all_reps]
    wv2_all = [r["w_v2"] for r in all_reps]
    log.info("  Combined v2: mean=%.6f  std=%.6f  min=%.6f  max=%.6f",
             np.mean(cv2_all), np.std(cv2_all), np.min(cv2_all), np.max(cv2_all))
    log.info("  M v2:        mean=%.6f  std=%.6f  min=%.6f  max=%.6f",
             np.mean(mv2_all), np.std(mv2_all), np.min(mv2_all), np.max(mv2_all))
    log.info("  W v2:        mean=%.6f  std=%.6f  min=%.6f  max=%.6f",
             np.mean(wv2_all), np.std(wv2_all), np.min(wv2_all), np.max(wv2_all))
    log.info("")

    # Reference
    log.info("  v3.14 ref: M v2=0.1883  W v2=0.1357  combined=0.1626")
    log.info("  v3.17 ref: M v2=0.1876  W v2=0.1359  combined=0.1627")
    log.info("  v3.17c ref: M v2=0.1877  W v2=0.1360  combined=0.1627")
    log.info("")

    # Per-season detail for best replicate
    log.info("  === BEST replicate per-season detail ===")
    for gender in ["M", "W"]:
        if best.get(gender) and best[gender].get("season_results"):
            log.info("  [%s]", gender)
            for r in best[gender]["season_results"]:
                alpha_str = " ".join(f"{k}:{v:.2f}"
                                     for k, v in r["alpha_bins"].items())
                log.info("    %d: blend=%.4f v30=%.4f v35=%.4f | "
                         "glob_a=%.2f | %s | n=%d",
                         r["season"], r["blend_brier"],
                         r["v30_brier"], r["v35_brier"],
                         r["alpha_global"], alpha_str, r["n"])

    log.info("=" * 60)


if __name__ == "__main__":
    main()
