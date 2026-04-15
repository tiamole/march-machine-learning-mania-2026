"""
Generate Stage 2 submission variants:
  1) R2-only (v3.0.3) with [0.025, 0.975] clipping — safe backup
  2) v3.18 with tighter [0.025, 0.975] clipping — conservative variant
  3) v3.18 + R2 blend (50/50 in prob space) — hedge variant
"""
import pandas as pd
import numpy as np
from pathlib import Path

OUTPUT = Path("output/submissions")
OUTPUT.mkdir(parents=True, exist_ok=True)

# ── Load ──────────────────────────────────────────────────────────────
v318 = pd.read_csv("output/submission_v318_rep2.csv")
v30  = pd.read_csv("output/v30_stage2_raw.csv")
sample = pd.read_csv("data/SampleSubmissionStage2.csv")

# Verify alignment
assert set(v318.ID) == set(sample.ID), "v3.18 ID mismatch"
assert set(v30.ID) == set(sample.ID), "v3.0.3 ID mismatch"

# Merge on ID so they align
merged = sample[["ID"]].copy()
merged = merged.merge(v318[["ID", "Pred"]], on="ID").rename(columns={"Pred": "p_v318"})
merged = merged.merge(v30[["ID", "Pred"]], on="ID").rename(columns={"Pred": "p_v30"})

print(f"Merged: {merged.shape}")
print(f"v3.18 mean: {merged.p_v318.mean():.6f}")
print(f"v3.0.3 mean: {merged.p_v30.mean():.6f}")
print()

# ── Variant 1: R2-only [0.025, 0.975] ────────────────────────────────
out1 = sample.copy()
out1["Pred"] = np.clip(merged["p_v30"].values, 0.025, 0.975)
path1 = OUTPUT / "submission_stage2_r2_v303.csv"
out1.to_csv(path1, index=False)
print(f"[1] R2-only (v3.0.3) with [0.025, 0.975]:")
print(f"    Saved: {path1}")
print(f"    Rows: {len(out1)}, Pred: [{out1.Pred.min():.4f}, {out1.Pred.max():.4f}], mean={out1.Pred.mean():.6f}")
print()

# ── Variant 2: v3.18 with tighter [0.025, 0.975] ────────────────────
out2 = sample.copy()
out2["Pred"] = np.clip(merged["p_v318"].values, 0.025, 0.975)
path2 = OUTPUT / "submission_stage2_v318_tight.csv"
out2.to_csv(path2, index=False)
print(f"[2] v3.18 with [0.025, 0.975] clipping:")
print(f"    Saved: {path2}")
print(f"    Rows: {len(out2)}, Pred: [{out2.Pred.min():.4f}, {out2.Pred.max():.4f}], mean={out2.Pred.mean():.6f}")
changed = (np.abs(merged.p_v318 - out2.Pred) > 1e-8).sum()
print(f"    Changed from original: {changed} predictions")
print()

# ── Variant 3: v3.18 + R2 probability blend (hedge) ──────────────────
# 60% v3.18 + 40% R2 in probability space
# Rationale: v3.18 is champion but not yet externally validated at Stage 2
w_v318 = 0.60
w_v30 = 0.40
out3 = sample.copy()
blended = w_v318 * merged["p_v318"].values + w_v30 * merged["p_v30"].values
out3["Pred"] = np.clip(blended, 0.025, 0.975)
path3 = OUTPUT / "submission_stage2_hedge.csv"
out3.to_csv(path3, index=False)
print(f"[3] Hedge blend ({w_v318:.0%} v3.18 + {w_v30:.0%} R2) with [0.025, 0.975]:")
print(f"    Saved: {path3}")
print(f"    Rows: {len(out3)}, Pred: [{out3.Pred.min():.4f}, {out3.Pred.max():.4f}], mean={out3.Pred.mean():.6f}")
print()

# ── Summary ───────────────────────────────────────────────────────────
print("=" * 70)
print("SUBMISSION VARIANTS READY")
print("=" * 70)
print()
print(f"  [Existing] v3.18 original   → output/submission_v318_rep2.csv")
print(f"  [1] R2-only backup          → {path1}")
print(f"  [2] v3.18 tight-clip        → {path2}")
print(f"  [3] v3.18+R2 hedge          → {path3}")
print()

# Cross-variant correlation
print("Cross-variant correlation matrix:")
corr_df = pd.DataFrame({
    "v318_orig": merged.p_v318,
    "r2_only": out1.Pred,
    "v318_tight": out2.Pred,
    "hedge": out3.Pred,
})
print(corr_df.corr().to_string(float_format=lambda x: f"{x:.6f}"))
