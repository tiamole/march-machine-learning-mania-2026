#!/usr/bin/env python3
"""
v3.20 — Men-Only GNN Supervision Ablation (S2)
================================================
27-config grid: late_day_cutoff × neutral_weight × late_weight (3×3×3)
Evaluate Men v2 ONLY (fast gate — skip Women until Men gate passes).

Grid:
  late_day_cutoff ∈ {105, 110, 115}
  neutral_weight  ∈ {1.0, 1.5, 2.0}
  late_weight     ∈ {1.0, 1.25, 1.5}

Each config runs K=3 replicates. Reports median Brier (robust to outliers).

Decision gate:
  GO   — Any config Men v2 < 0.1889 (v3.0.3 Men anchor)
  KILL — None improve → skip, move to S4 (CARD-v2)

Usage:
  python v320_gnn_ablation.py --config G00           # single config
  python v320_gnn_ablation.py --config G00 G01 G13   # selected configs
  python v320_gnn_ablation.py --all                   # all 27 configs
  python v320_gnn_ablation.py --list                  # list grid
  python v320_gnn_ablation.py --range 0 8             # SLURM array range

Sapelo2 SLURM:
  sbatch --array=0-26 submit_v320.sh
"""

import argparse
import json
import logging
import sys
import types
import warnings
from itertools import product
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
OUTPUT_DIR = PROJECT_ROOT / "v320_results"

K_REPLICATES = 3  # Enough for signal in fast gate

# ─── Routing params (locked to v3.18) ────────────────────────────────────────
MEN_CUTOFFS = (0.4, 1.2)
MEN_K0 = 100
MEN_TAU = 10
MEN_D0_CAP = 0.20
MEN_D1_FLOOR = 0.85
MEN_D2_FLOOR = 0.80
MEN_SEEDS = [7, 42, 314, 137, 2026, 555, 999]
MEN_PATIENCE = 8

# ─── v3.0.3 Men v2 anchor (the gate threshold) ──────────────────────────────
MEN_V30_V2 = 0.1889  # GO gate: any median Men v2 < this

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("v320")


# ═══════════════════════════════════════════════════════════════════════════════
# GRID DEFINITION
# ═══════════════════════════════════════════════════════════════════════════════

CUTOFF_VALS = [105, 110, 115]
NEUTRAL_VALS = [1.0, 1.5, 2.0]
LATE_WEIGHT_VALS = [1.0, 1.25, 1.5]

GRID = []
for i, (cutoff, neutral, late_w) in enumerate(
    product(CUTOFF_VALS, NEUTRAL_VALS, LATE_WEIGHT_VALS)
):
    gid = f"G{i:02d}"
    GRID.append({
        "grid_id": gid,
        "desc": f"cut={cutoff} neut={neutral:.1f} late_w={late_w:.2f}",
        "late_day_cutoff": cutoff,
        "neutral_weight": neutral,
        "late_weight_hi": late_w,        # upper bound of late_weight_range
        "late_weight_range": [0.5, late_w],  # low stays 0.5, high varies
        "close_game_weight": False,      # S2 holds close-game constant
        "close_lambda": 1.0,
        "close_m0": 6.0,
        "clip_lo": 0.02,
        "clip_hi": 0.98,
    })

GRID_MAP = {g["grid_id"]: g for g in GRID}


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers (identical to v3.19)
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
# Disagreement-Gated Blend (Men-only)
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_blend_men(matched, clip_lo=0.02, clip_hi=0.98):
    """LOOCV disagreement-gated α blend — Men only."""
    cutoffs = list(MEN_CUTOFFS)
    k0, tau = MEN_K0, MEN_TAU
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
            alpha_fallback = 0.90
            p30 = np.array([g[1] for g in val_games])
            p35 = np.array([g[2] for g in val_games])
            lab = np.array([g[3] for g in val_games])
            bp = logit_blend(p30, p35, alpha_fallback)
            bp = np.clip(bp, clip_lo, clip_hi)
            season_results.append({
                "season": val_s,
                "blend_brier": float(np.mean((bp - lab) ** 2)),
                "v30_brier": float(np.mean((p30 - lab) ** 2)),
                "v35_brier": float(np.mean((p35 - lab) ** 2)),
                "n": len(val_games),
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

            # Men routing caps
            if bi == 0:
                a_bin = min(a_bin, MEN_D0_CAP)
            if bi == 1:
                a_bin = max(a_bin, MEN_D1_FLOOR)
            if bi == 2:
                a_bin = max(a_bin, MEN_D2_FLOOR)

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

        season_results.append({
            "season": val_s,
            "blend_brier": float(np.mean((bp - lab_arr) ** 2)),
            "v30_brier": float(np.mean((p30_arr - lab_arr) ** 2)),
            "v35_brier": float(np.mean((p35_arr - lab_arr) ** 2)),
            "n": len(val_games),
        })

    return season_results


def _men_v2(season_results):
    """Compute Men v2 Brier (2022-2025 window)."""
    sub = [r for r in season_results if 2022 <= r["season"] <= 2025]
    if not sub:
        return 1.0
    n = sum(r["n"] for r in sub)
    return sum(r["blend_brier"] * r["n"] for r in sub) / n


# ═══════════════════════════════════════════════════════════════════════════════
# Single replicate — Men only
# ═══════════════════════════════════════════════════════════════════════════════

def run_one_replicate_men(rep_id, v30_mod, v35_mod, v30_data, v35_data, cfg):
    """Run one Men-only evaluation with grid config."""
    log.info("  Rep %d/%d — %s", rep_id, K_REPLICATES, cfg["desc"])

    # v3.0.3 Men — deterministic, always same
    v30_results = v30_mod.evaluate_expanding_window(v30_data, "M")

    # v3.5 GNN Men — experiment params
    v35_results = v35_mod.evaluate_v35(
        v35_data, "M",
        seeds=MEN_SEEDS, deterministic=True,
        late_day_cutoff=cfg["late_day_cutoff"],
        tourney_reweight=True,
        patience=MEN_PATIENCE,
        neutral_weight=cfg["neutral_weight"],
        late_weight_range=tuple(cfg["late_weight_range"]),
        close_game_weight=cfg["close_game_weight"],
        close_lambda=cfg["close_lambda"],
        close_m0=cfg["close_m0"],
    )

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

    if not matched:
        log.warning("  Rep %d: no matched games", rep_id)
        return {"men_v2": 1.0, "men_v35_standalone": 1.0}

    # Blend
    sr = evaluate_blend_men(matched, cfg["clip_lo"], cfg["clip_hi"])
    men_v2_blend = _men_v2(sr)

    # Also report standalone v3.5 Men v2 (for correlation analysis later)
    v35_v2_games = [r for r in v35_results["results"]
                    if 2022 <= r["season"] <= 2025]
    if v35_v2_games:
        v35_n = sum(r["n"] for r in v35_v2_games)
        v35_v2 = sum(r["brier"] * r["n"] for r in v35_v2_games) / v35_n
    else:
        v35_v2 = 1.0

    log.info("    Men v2 blend=%.6f  v35_standalone=%.6f", men_v2_blend, v35_v2)
    return {"men_v2": men_v2_blend, "men_v35_standalone": v35_v2}


# ═══════════════════════════════════════════════════════════════════════════════
# Run one grid config (K=3 replicates)
# ═══════════════════════════════════════════════════════════════════════════════

def run_grid_config(cfg, v30_mod, v35_mod, v30_data, v35_data):
    """Run K=3 replicates for one grid config. Returns JSON-serialisable dict."""
    gid = cfg["grid_id"]
    log.info("=" * 60)
    log.info("  CONFIG %s: %s", gid, cfg["desc"])
    log.info("=" * 60)

    all_reps = []
    for k in range(1, K_REPLICATES + 1):
        rep = run_one_replicate_men(k, v30_mod, v35_mod,
                                     v30_data, v35_data, cfg)
        all_reps.append(rep)

    # ── Selection strategies ──────────────────────────────────────────
    v2_vals = sorted([r["men_v2"] for r in all_reps])
    best_of_3 = v2_vals[0]
    median_of_3 = float(np.median(v2_vals))
    mean_of_3 = float(np.mean(v2_vals))
    std_of_3 = float(np.std(v2_vals))

    v35_vals = sorted([r["men_v35_standalone"] for r in all_reps])
    median_v35 = float(np.median(v35_vals))

    passed_gate = median_of_3 < MEN_V30_V2

    log.info("")
    log.info("  %s RESULTS:", gid)
    for i, r in enumerate(all_reps):
        log.info("    Rep%d: blend=%.6f  v35=%.6f",
                 i + 1, r["men_v2"], r["men_v35_standalone"])
    log.info("  median_blend = %.6f  best_blend = %.6f  mean±std = %.6f±%.6f",
             median_of_3, best_of_3, mean_of_3, std_of_3)
    log.info("  median_v35   = %.6f", median_v35)
    log.info("  GATE: %s (threshold < %.4f)",
             "PASS ✓" if passed_gate else "FAIL ✗", MEN_V30_V2)
    log.info("")

    return {
        "grid_id": gid,
        "desc": cfg["desc"],
        "config": {
            "late_day_cutoff": cfg["late_day_cutoff"],
            "neutral_weight": cfg["neutral_weight"],
            "late_weight_range": cfg["late_weight_range"],
            "close_game_weight": cfg["close_game_weight"],
        },
        "replicates": [
            {"rep": i + 1, "men_v2": r["men_v2"],
             "men_v35_standalone": r["men_v35_standalone"]}
            for i, r in enumerate(all_reps)
        ],
        "best_of_3": best_of_3,
        "median_of_3": median_of_3,
        "mean_of_3": mean_of_3,
        "std_of_3": std_of_3,
        "median_v35_standalone": median_v35,
        "passed_gate": passed_gate,
        "gate_threshold": MEN_V30_V2,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="v3.20 Men-only GNN supervision ablation (S2)")
    parser.add_argument("--config", nargs="+",
                        help="Grid IDs to run (e.g., G00 G13 G26)")
    parser.add_argument("--all", action="store_true",
                        help="Run all 27 configs")
    parser.add_argument("--range", nargs=2, type=int, metavar=("LO", "HI"),
                        help="Run grid indices LO..HI (inclusive, for SLURM)")
    parser.add_argument("--list", action="store_true",
                        help="List all grid configs and exit")
    args = parser.parse_args()

    if args.list:
        print(f"\nv3.20 Men-Only GNN Supervision Grid ({len(GRID)} configs):")
        print("-" * 72)
        print(f"  {'ID':<6}  {'Cutoff':>7}  {'Neutral':>8}  {'LateW':>7}  Description")
        print(f"  {'--':<6}  {'------':>7}  {'-------':>8}  {'-----':>7}  {'-' * 30}")
        for g in GRID:
            print(f"  {g['grid_id']:<6}  {g['late_day_cutoff']:>7}  "
                  f"{g['neutral_weight']:>8.1f}  {g['late_weight_hi']:>7.2f}  "
                  f"{g['desc']}")
        print(f"\n  Gate: median Men v2 < {MEN_V30_V2:.4f} (v3.0.3 Men anchor)")
        print(f"  Replicates: K={K_REPLICATES}")
        print()
        return

    # Determine which configs to run
    if args.all:
        configs = GRID
    elif args.range:
        lo, hi = args.range
        configs = GRID[lo:hi + 1]
    elif args.config:
        configs = []
        for gid in args.config:
            if gid not in GRID_MAP:
                print(f"ERROR: Unknown grid ID '{gid}'. Use --list.")
                sys.exit(1)
            configs.append(GRID_MAP[gid])
    else:
        print("ERROR: Specify --config, --all, or --range. Use --list to see grid.")
        sys.exit(1)

    log.info("Running %d configs with K=%d replicates each (Men-only)",
             len(configs), K_REPLICATES)

    # ── Load data once ────────────────────────────────────────────────
    import v3_strength_first as v30
    import v35_gnn_topo as v35

    log.info("Loading data...")
    v35_data = v35.load_data()
    v30_data = v30.load_data()
    log.info("Data loaded.")

    OUTPUT_DIR.mkdir(exist_ok=True)
    all_results = []

    for cfg in configs:
        result = run_grid_config(cfg, v30, v35, v30_data, v35_data)
        all_results.append(result)

        # Save per-config JSON
        out_file = OUTPUT_DIR / f"{cfg['grid_id']}.json"
        with open(out_file, "w") as f:
            json.dump(result, f, indent=2)
        log.info("  Saved: %s", out_file)

    # ── Final comparison table ────────────────────────────────────────
    if len(all_results) > 1:
        log.info("")
        log.info("=" * 80)
        log.info("  v3.20 S2 MEN-ONLY GNN ABLATION RESULTS")
        log.info("=" * 80)
        log.info("  %-6s  %-30s  %-10s  %-10s  %-10s  %s",
                 "ID", "Config", "Median", "Best", "V35-SA", "Gate")
        log.info("  %s", "-" * 76)

        passed = []
        for r in sorted(all_results, key=lambda x: x["median_of_3"]):
            flag = "PASS ✓" if r["passed_gate"] else "FAIL ✗"
            log.info("  %-6s  %-30s  %.6f    %.6f    %.6f    %s",
                     r["grid_id"], r["desc"],
                     r["median_of_3"], r["best_of_3"],
                     r["median_v35_standalone"], flag)
            if r["passed_gate"]:
                passed.append(r)

        log.info("")
        log.info("  Gate threshold: median Men v2 < %.4f", MEN_V30_V2)
        log.info("  v3.18 Men blend v2: 0.1873")
        log.info("  Configs passing gate: %d / %d", len(passed), len(all_results))

        if passed:
            best = min(passed, key=lambda x: x["median_of_3"])
            log.info("")
            log.info("  >>> BEST CONFIG: %s (%s)", best["grid_id"], best["desc"])
            log.info("  >>> Median Men v2 = %.6f", best["median_of_3"])
            log.info("  >>> RECOMMENDATION: Use this for S3 (seed-feature trial)")
        else:
            log.info("")
            log.info("  >>> NO CONFIG PASSED GATE")
            log.info("  >>> RECOMMENDATION: Skip S3, proceed to S4 (CARD-v2)")

        log.info("=" * 80)


if __name__ == "__main__":
    main()
