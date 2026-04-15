"""Quick validation of submission_v318_rep2.csv"""
import pandas as pd
import numpy as np

sub = pd.read_csv("output/submission_v318_rep2.csv")
template = pd.read_csv("data/SampleSubmissionStage2.csv")

print("=== SUBMISSION VALIDATION ===\n")

print(f"Rows: {len(sub)} (expected {len(template)})")
assert len(sub) == len(template), "ROW COUNT MISMATCH!"
print("  Row count: PASS")

print(f"Columns: {list(sub.columns)}")
assert list(sub.columns) == ["ID", "Pred"], "COLUMN MISMATCH!"
print("  Columns: PASS")

assert (sub["ID"] == template["ID"]).all(), "ID ORDER MISMATCH!"
print("  ID order: PASS")

n_nan = sub["Pred"].isna().sum()
assert n_nan == 0, "HAS NaN!"
print("  No NaN: PASS")

pmin, pmax = sub["Pred"].min(), sub["Pred"].max()
print(f"  Min: {pmin:.6f}")
print(f"  Max: {pmax:.6f}")
assert sub["Pred"].between(0.02, 0.98).all(), "OUT OF CLIP BOUNDS!"
print("  Clipping [0.02, 0.98]: PASS")

ids = sub["ID"].str.split("_", expand=True)
team_a = ids[1].astype(int)
team_b = ids[2].astype(int)
assert (team_a < team_b).all(), "ORIENTATION ERROR!"
print("  Orientation (lower ID = TeamA): PASS")

print("\n=== PREDICTION STATISTICS ===")
p = sub["Pred"]
print(f"  Mean:   {p.mean():.6f}")
print(f"  Std:    {p.std():.6f}")
print(f"  Median: {p.median():.6f}")
print(f"  <0.1:   {(p < 0.1).sum()} ({100*(p < 0.1).mean():.1f}%)")
print(f"  >0.9:   {(p > 0.9).sum()} ({100*(p > 0.9).mean():.1f}%)")
near_half = ((p >= 0.45) & (p <= 0.55)).sum()
print(f"  0.45-0.55: {near_half} ({100*near_half/len(p):.1f}%)")

gender = np.where(team_a < 2000, "M", "W")
for g in ["M", "W"]:
    mask = gender == g
    gp = sub.loc[mask, "Pred"]
    print(f"  {g}: n={mask.sum()}, mean={gp.mean():.4f}, std={gp.std():.4f}")

at_lo = (p == 0.02).sum()
at_hi = (p == 0.98).sum()
print(f"  At 0.02 bound: {at_lo} ({100*at_lo/len(p):.2f}%)")
print(f"  At 0.98 bound: {at_hi} ({100*at_hi/len(p):.2f}%)")

# Compare with v30-only
v30 = pd.read_csv("output/v30_stage2_raw.csv")
delta = sub["Pred"] - v30["Pred"]
print(f"\n=== v3.18 BLEND vs v3.0.3 ONLY ===")
print(f"  Mean abs delta: {delta.abs().mean():.6f}")
print(f"  Max abs delta:  {delta.abs().max():.6f}")
print(f"  Correlation:    {np.corrcoef(sub['Pred'], v30['Pred'])[0,1]:.6f}")

print("\n*** ALL VALIDATIONS PASSED ***")
