#!/usr/bin/env python3
"""
PROMETHEUS Ablation Results Analyzer
=====================================
Reads JSON results from output/ablations/, compares against baseline,
generates leaderboard tables and summary reports.

Usage:
    python analyze_ablations.py                     # Full report
    python analyze_ablations.py --baseline A02      # Use A02 as baseline
    python analyze_ablations.py --format markdown   # Markdown table output
    python analyze_ablations.py --variants A22      # Compare all variants of A22
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ── Constants ──
RESULTS_DIR = Path("output/ablations")
BASELINE_BRIER = 0.1660  # v2.18 baseline 12-fold meta Brier (update after A02)


def load_all_results() -> Dict[str, Dict[str, Any]]:
    """Load all ablation result JSON files from the results directory."""
    results = {}
    if not RESULTS_DIR.exists():
        print(f"No results directory found at {RESULTS_DIR}")
        return results

    for f in sorted(RESULTS_DIR.glob("*_results.json")):
        try:
            with open(f) as fh:
                data = json.load(fh)
            # Use filename stem as key (e.g., "A08_results" → "A08")
            key = f.stem.replace("_results", "")
            results[key] = data
        except (json.JSONDecodeError, KeyError) as e:
            print(f"Warning: Failed to load {f.name}: {e}")

    return results


def get_metric(result: Dict, metric: str = "meta_brier_12fold") -> Optional[float]:
    """Extract a specific aggregate metric from a result dict."""
    agg = result.get("aggregate", {})
    return agg.get(metric)


def compute_delta(value: Optional[float], baseline: float) -> Optional[float]:
    """Compute delta from baseline (negative = improvement)."""
    if value is None:
        return None
    return value - baseline


def format_delta(delta: Optional[float]) -> str:
    """Format delta with +/- sign and color hint."""
    if delta is None:
        return "N/A"
    sign = "+" if delta > 0 else ""
    if abs(delta) < 0.0001:
        return f"  {sign}{delta:.6f}  (≈0)"
    elif delta < 0:
        return f" {sign}{delta:.6f}  ↑ BETTER"
    else:
        return f" {sign}{delta:.6f}  ↓ worse"


def print_leaderboard(results: Dict[str, Dict], baseline: float):
    """Print a leaderboard sorted by meta Brier (best first)."""
    rows = []
    for key, data in results.items():
        brier = get_metric(data, "meta_brier_12fold")
        if brier is None:
            continue
        delta = compute_delta(brier, baseline)
        rows.append((key, brier, delta, data))

    rows.sort(key=lambda r: r[1])  # Sort by Brier (ascending = best)

    print("\n╔══════════════════════════════════════════════════════════════════════════════════╗")
    print("║                       PROMETHEUS Ablation Leaderboard                          ║")
    print("╠══════════════════════════════════════════════════════════════════════════════════╣")
    print(f"║  {'Rank':<5} {'ID':<12} {'Meta Brier':<12} {'Δ Baseline':<14} {'Men':<10} {'Women':<10} {'Runtime':<10} ║")
    print("╠══════════════════════════════════════════════════════════════════════════════════╣")

    for rank, (key, brier, delta, data) in enumerate(rows, 1):
        agg = data.get("aggregate", {})
        men = agg.get("men_brier")
        women = agg.get("women_brier")
        rt = data.get("runtime_seconds")

        men_s = f"{men:.6f}" if men else "N/A"
        women_s = f"{women:.6f}" if women else "N/A"
        rt_s = f"{rt:.0f}s" if rt else "N/A"

        sign = "+" if delta and delta > 0 else ""
        delta_s = f"{sign}{delta:.6f}" if delta is not None else "N/A"

        marker = " ★" if delta and delta < -0.001 else ""
        print(f"║  {rank:<5} {key:<12} {brier:<12.6f} {delta_s:<14} {men_s:<10} {women_s:<10} {rt_s:<10}{marker} ║")

    print("╚══════════════════════════════════════════════════════════════════════════════════╝")
    print(f"\n  Baseline: {baseline:.6f}  |  ★ = > 0.001 improvement")
    print(f"  Results loaded: {len(rows)}")


def print_markdown_table(results: Dict[str, Dict], baseline: float):
    """Print results as a Markdown table for the ablation study report."""
    rows = []
    for key, data in results.items():
        brier = get_metric(data, "meta_brier_12fold")
        if brier is None:
            continue
        delta = compute_delta(brier, baseline)
        rows.append((key, brier, delta, data))

    rows.sort(key=lambda r: r[1])

    print("\n| Rank | Ablation | Meta Brier | Δ Baseline | Men | Women | S1 Mean | Runtime |")
    print("|------|----------|-----------|-----------|-----|-------|---------|---------|")

    for rank, (key, brier, delta, data) in enumerate(rows, 1):
        agg = data.get("aggregate", {})
        men = agg.get("men_brier")
        women = agg.get("women_brier")
        s1 = agg.get("stage1_mean_brier")
        rt = data.get("runtime_seconds")

        sign = "+" if delta and delta > 0 else ""
        delta_s = f"{sign}{delta:.6f}" if delta is not None else "—"
        men_s = f"{men:.6f}" if men else "—"
        women_s = f"{women:.6f}" if women else "—"
        s1_s = f"{s1:.6f}" if s1 else "—"
        rt_s = f"{rt:.0f}s" if rt else "—"

        print(f"| {rank} | {key} | {brier:.6f} | {delta_s} | {men_s} | {women_s} | {s1_s} | {rt_s} |")


def print_variant_comparison(results: Dict[str, Dict], ablation_id: str, baseline: float):
    """Compare all variants of a specific ablation."""
    variant_results = {k: v for k, v in results.items()
                       if k.startswith(f"{ablation_id}_") or k == ablation_id}

    if not variant_results:
        print(f"No results found for ablation {ablation_id}")
        return

    print(f"\n╔═══ Variant Comparison: {ablation_id} ═══════════════════════════════════════╗")
    print(f"║  {'Variant':<12} {'Meta Brier':<12} {'Δ Baseline':<14} {'Overrides':<40} ║")
    print("╠═══════════════════════════════════════════════════════════════════════════╣")

    rows = []
    for key, data in sorted(variant_results.items()):
        brier = get_metric(data, "meta_brier_12fold")
        if brier is None:
            continue
        delta = compute_delta(brier, baseline)
        overrides_str = json.dumps(data.get("overrides", {}))
        if len(overrides_str) > 40:
            overrides_str = overrides_str[:37] + "..."
        rows.append((key, brier, delta, overrides_str))

    rows.sort(key=lambda r: r[1])

    for key, brier, delta, ov in rows:
        sign = "+" if delta and delta > 0 else ""
        delta_s = f"{sign}{delta:.6f}" if delta is not None else "N/A"
        best = " ← BEST" if rows and key == rows[0][0] else ""
        print(f"║  {key:<12} {brier:<12.6f} {delta_s:<14} {ov:<40}{best} ║")

    print("╚═══════════════════════════════════════════════════════════════════════════╝")


def print_meta_coefficient_comparison(results: Dict[str, Dict]):
    """Compare meta-learner coefficients across ablations."""
    print("\n╔═══ Meta-Learner Coefficient Comparison ══════════════════════════════════════════════╗")

    features = ["logit_ml", "logit_nn", "logit_gnn", "logit_aco",
                "disagree_ml_nn", "disagree_ml_gnn", "disagree_nn_gnn",
                "entropy", "intercept"]

    header = f"  {'ID':<12}" + "".join(f"{f:<14}" for f in features)
    print(f"║{header} ║")
    print("╠" + "═" * (len(header) + 2) + "╣")

    for key, data in sorted(results.items()):
        coefs = data.get("meta_coefficients", {})
        if not coefs:
            continue
        row = f"  {key:<12}"
        for feat in features:
            val = coefs.get(feat)
            row += f"{val:>+10.4f}    " if val is not None else f"{'N/A':>10}    "
        print(f"║{row} ║")

    print("╚" + "═" * (len(header) + 2) + "╝")


def print_fold_detail(result: Dict[str, Any]):
    """Print per-fold breakdown for a single ablation."""
    ablation_id = result.get("ablation_id", "?")
    per_fold = result.get("per_fold", [])

    if not per_fold:
        print(f"No per-fold data for {ablation_id}")
        return

    print(f"\n╔═══ Per-Fold Detail: {ablation_id} ═══════════════════════════════════════╗")
    print(f"║  {'Fold':<12} {'ML':<10} {'NN':<10} {'GNN':<10} {'PROM':<10} {'N':<6} ║")
    print("╠═════════════════════════════════════════════════════════════════════╣")

    for fold in per_fold:
        print(f"║  {fold['fold']:<12} "
              f"{fold['ml_brier']:<10.6f} "
              f"{fold['nn_brier']:<10.6f} "
              f"{fold['gnn_brier']:<10.6f} "
              f"{fold['prometheus_brier']:<10.6f} "
              f"{fold['n_samples']:<6} ║")

    print("╚═════════════════════════════════════════════════════════════════════╝")


def print_summary_report(results: Dict[str, Dict], baseline: float):
    """Generate a comprehensive summary including recommendations."""
    rows = []
    for key, data in results.items():
        brier = get_metric(data, "meta_brier_12fold")
        if brier is not None:
            rows.append((key, brier, compute_delta(brier, baseline), data))

    if not rows:
        print("No results to analyze.")
        return

    rows.sort(key=lambda r: r[1])

    # Winners and losers
    winners = [(k, b, d) for k, b, d, _ in rows if d is not None and d < -0.0005]
    losers = [(k, b, d) for k, b, d, _ in rows if d is not None and d > 0.001]
    neutral = [(k, b, d) for k, b, d, _ in rows if d is not None and abs(d) <= 0.001]

    print("\n" + "=" * 70)
    print("  PROMETHEUS ABLATION STUDY — EXECUTIVE SUMMARY")
    print("=" * 70)
    print(f"\n  Baseline Brier: {baseline:.6f}")
    print(f"  Experiments completed: {len(rows)}")

    if winners:
        print(f"\n  ✓ IMPROVEMENTS ({len(winners)}):")
        for k, b, d in winners:
            print(f"    {k:<12} {b:.6f}  ({d:+.6f})")

    if neutral:
        print(f"\n  ≈ NEUTRAL ({len(neutral)}):")
        for k, b, d in neutral:
            print(f"    {k:<12} {b:.6f}  ({d:+.6f})")

    if losers:
        print(f"\n  ✗ REGRESSIONS ({len(losers)}):")
        for k, b, d in losers:
            print(f"    {k:<12} {b:.6f}  ({d:+.6f})")

    # Recommendation
    if winners:
        best_k, best_b, best_d = winners[0]
        print(f"\n  RECOMMENDATION: Incorporate {best_k} (Brier={best_b:.6f}, Δ={best_d:+.6f})")
        print(f"  Then re-run remaining ablations against new baseline.")

    print("\n" + "=" * 70)


def main():
    parser = argparse.ArgumentParser(description="PROMETHEUS Ablation Results Analyzer")
    parser.add_argument("--baseline", type=float, default=BASELINE_BRIER,
                        help=f"Baseline Brier score for comparison (default: {BASELINE_BRIER})")
    parser.add_argument("--baseline-id", type=str,
                        help="Use a specific ablation result as baseline (e.g., A02)")
    parser.add_argument("--format", choices=["table", "markdown"], default="table",
                        help="Output format")
    parser.add_argument("--variants", type=str,
                        help="Compare variants of a specific ablation (e.g., A22)")
    parser.add_argument("--detail", type=str,
                        help="Show per-fold detail for a specific ablation")
    parser.add_argument("--coefficients", action="store_true",
                        help="Show meta-learner coefficient comparison")
    parser.add_argument("--summary", action="store_true",
                        help="Show executive summary with recommendations")

    args = parser.parse_args()

    results = load_all_results()
    if not results:
        print("No ablation results found. Run some experiments first!")
        print(f"  Expected location: {RESULTS_DIR.resolve()}")
        return

    baseline = args.baseline

    # Use specific ablation as baseline
    if args.baseline_id:
        if args.baseline_id in results:
            b = get_metric(results[args.baseline_id], "meta_brier_12fold")
            if b is not None:
                baseline = b
                print(f"Using {args.baseline_id} as baseline: {baseline:.6f}")
        else:
            print(f"Warning: {args.baseline_id} not found, using default baseline {baseline}")

    # Dispatch
    if args.variants:
        print_variant_comparison(results, args.variants.upper(), baseline)
    elif args.detail:
        key = args.detail.upper()
        matches = {k: v for k, v in results.items() if k.startswith(key)}
        for k, v in matches.items():
            print_fold_detail(v)
    elif args.coefficients:
        print_meta_coefficient_comparison(results)
    elif args.summary:
        print_summary_report(results, baseline)
    elif args.format == "markdown":
        print_markdown_table(results, baseline)
    else:
        print_leaderboard(results, baseline)

    # Always show summary if multiple results
    if len(results) >= 3 and not (args.variants or args.detail or args.coefficients):
        print_summary_report(results, baseline)


if __name__ == "__main__":
    main()
