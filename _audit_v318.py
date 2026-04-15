"""
v3.18 Stage 2 Submission Quality Audit
======================================
Checks the existing submission for quality and identifies improvement areas.
"""
import pandas as pd
import numpy as np
from scipy.special import logit

# ── Load submissions ───────────────────────────────────────────────────
v318 = pd.read_csv("output/submission_v318_rep2.csv")
v30_raw = pd.read_csv("output/v30_stage2_raw.csv")

# Parse gender
v318["Season"] = v318["ID"].str.split("_").str[0].astype(int)
v318["TeamA"] = v318["ID"].str.split("_").str[1].astype(int)
v318["TeamB"] = v318["ID"].str.split("_").str[2].astype(int)
v318["Gender"] = np.where(v318["TeamA"] < 2000, "M", "W")

v30_raw["Gender"] = np.where(
    v30_raw["ID"].str.split("_").str[1].astype(int) < 2000, "M", "W")

# ── Basic stats ────────────────────────────────────────────────────────
print("=" * 70)
print("v3.18 Stage 2 Submission Audit")
print("=" * 70)
print(f"Total rows: {len(v318)}")
print(f"  M rows: {(v318.Gender == 'M').sum()}")
print(f"  W rows: {(v318.Gender == 'W').sum()}")
print()

for g in ["M", "W"]:
    mask = v318.Gender == g
    preds = v318.loc[mask, "Pred"]
    v30_preds = v30_raw.loc[v30_raw.Gender == g, "Pred"]
    
    print(f"--- {g} ---")
    print(f"  Pred: mean={preds.mean():.6f}  std={preds.std():.6f}")
    print(f"        min={preds.min():.6f}  max={preds.max():.6f}")
    print(f"        median={preds.median():.6f}")
    print(f"  v3.0.3 raw: mean={v30_preds.mean():.6f}  std={v30_preds.std():.6f}")
    
    # Clipping analysis
    at_lo = (preds == 0.02).sum()
    at_hi = (preds == 0.98).sum()
    near_half = ((preds > 0.45) & (preds < 0.55)).sum()
    print(f"  At clip floor (0.02): {at_lo} ({100*at_lo/len(preds):.1f}%)")
    print(f"  At clip ceil (0.98): {at_hi} ({100*at_hi/len(preds):.1f}%)")
    print(f"  Near 0.5 (0.45-0.55): {near_half} ({100*near_half/len(preds):.1f}%)")
    
    # Symmetry check: P(A>B) + P(B>A) should cover all pairs
    # Check distribution shape
    bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    hist, _ = np.histogram(preds, bins=bins)
    print(f"  Distribution: {list(hist)}")
    
    # Compare v3.18 vs v3.0.3 raw
    merged = pd.merge(
        v318.loc[mask, ["ID", "Pred"]],
        v30_raw.loc[v30_raw.Gender == g, ["ID", "Pred"]],
        on="ID", suffixes=("_v318", "_v30"))
    diff = merged["Pred_v318"] - merged["Pred_v30"]
    absdiff = diff.abs()
    print(f"  v3.18 vs v3.0.3:")
    print(f"    mean_diff={diff.mean():.6f}  std_diff={diff.std():.6f}")
    print(f"    max_abs_diff={absdiff.max():.6f}")
    print(f"    >0.05 diff: {(absdiff > 0.05).sum()} matchups")
    print(f"    >0.10 diff: {(absdiff > 0.10).sum()} matchups")
    print(f"    >0.20 diff: {(absdiff > 0.20).sum()} matchups")
    
    # Logit-space disagreement analysis
    z318 = logit(np.clip(merged["Pred_v318"], 0.001, 0.999))
    z30 = logit(np.clip(merged["Pred_v30"], 0.001, 0.999))
    logit_diff = (z318 - z30).abs()
    print(f"    Logit-space mean_diff={logit_diff.mean():.4f}")
    print()

# ── Clipping sensitivity ──────────────────────────────────────────────
print("=" * 70)
print("Clipping Sensitivity Analysis")
print("=" * 70)
print()
print("Current clipping: [0.02, 0.98]")
print("Alternative: [0.025, 0.975] (more conservative, closer to standard)")
print()

for g in ["M", "W"]:
    mask = v318.Gender == g
    preds = v318.loc[mask, "Pred"].values
    
    # Simulate tighter clipping
    tighter = np.clip(preds, 0.025, 0.975)
    diff = np.abs(preds - tighter)
    changed = (diff > 0).sum()
    max_change = diff.max()
    print(f"  {g}: {changed} preds would change with [0.025, 0.975] (max Δ={max_change:.4f})")

print()
print("=" * 70)
print("Deploy Alpha Summary (from metadata)")
print("=" * 70)
print()
print("MEN (7 seeds, patience=8, late_day_cutoff=110, tourney_reweight=True):")
print("  global_s = 6.4407")
print("  D0 (≤0.40): alpha=0.200  ← GNN-heavy (80% GNN weight) when models AGREE")
print("  D1 (0.40-1.20): alpha=0.850  ← ML-heavy when moderate disagreement")
print("  D2 (>1.20): alpha=0.800  ← ML-heavy when strong disagreement")
print()
print("WOMEN (3 seeds, patience=8):")
print("  global_s = 5.3690")
print("  D0 (≤0.40): alpha=0.982  ← Almost pure ML when models agree")
print("  D1 (0.40-1.20): alpha=0.976  ← Almost pure ML for moderate disagreement")
print("  D2 (>1.20): alpha=0.200  ← GNN-heavy when strong disagreement")
print()
print("KEY INSIGHT: For MEN, GNN adds most value when models AGREE (D0).")
print("  When they disagree, trust the ML model more.")
print("  For WOMEN, GNN only helps in high-disagreement regime (D2).")
print("  The Women's GNN may be weaker → mostly defaults to ML.")
