"""
Honest improvement analysis for v3.18.
Focus: identify sources of genuine improvement vs. overfitting risk.
"""
import numpy as np
import json

# Load metadata
with open("output/submission_v318_rep2_meta.json") as f:
    meta = json.load(f)

print("=" * 70)
print("v3.18 IMPROVEMENT ANALYSIS — Honest Assessment")
print("=" * 70)

# ── Component Brier scores ────────────────────────────────────────────
print()
print("COMPONENT BRIER SCORES (from deploy log):")
print("  M v3.0.3 alone:  0.1889  (1129 games)")
print("  W v3.0.3 alone:  0.1409  (1087 games)")
print("  Combined v3.0.3: 0.1649")
print()
print("  v3.18 combined_v2: 0.161546")
print("  Improvement from GNN blend: -0.0034 (2.0% relative)")
print()

# ── Variance analysis ─────────────────────────────────────────────────
print("VARIANCE / SEED ANALYSIS:")
print("  Men:   7 seeds [7,42,314,137,2026,555,999] — good averaging")
print("  Women: 3 seeds [7,42,314] — less averaging, higher variance")
print()
print("  OPPORTUNITY: Adding more Women seeds could reduce GNN variance.")
print("  This is LEGITIMATE because it reduces estimation noise,")
print("  not because it optimizes against the backtest.")
print()

# ── Disagreement alpha structure ──────────────────────────────────────
print("DEPLOY ALPHA STRUCTURE:")
print()
print("  MEN:")
m_alphas = meta["gender_meta"]["M"]["deploy_alphas"]
print(f"    D0 (agree, ≤0.40):     alpha={m_alphas['0']:.3f} → 80% GNN")
print(f"    D1 (moderate, 0.40-1.20): alpha={m_alphas['1']:.3f} → 85% ML")
print(f"    D2 (disagree, >1.20):   alpha={m_alphas['2']:.3f} → 80% ML")
print()
print("  WOMEN:")
w_alphas = meta["gender_meta"]["W"]["deploy_alphas"]
print(f"    D0 (agree, ≤0.40):     alpha={w_alphas['0']:.3f} → 98% ML")
print(f"    D1 (moderate, 0.40-1.20): alpha={w_alphas['1']:.3f} → 98% ML")
print(f"    D2 (disagree, >1.20):   alpha={w_alphas['2']:.3f} → 80% GNN")
print()
print("  OBSERVATION: Women's GNN barely contributes except in D2.")
print("  With only 3 seeds, Women's GNN is noisier → rightly down-weighted.")
print("  With more seeds, the fitted alphas MIGHT let GNN contribute more.")
print()

# ── What could help ───────────────────────────────────────────────────
print("=" * 70)
print("LEGITIMATE IMPROVEMENTS (reduce variance, not overfit):")
print("=" * 70)
print()
print("1. MORE WOMEN GNN SEEDS (e.g., 7 instead of 3)")
print("   Pro: Reduces GNN noise → alphas may shift toward GNN")
print("   Pro: Doesn't change evaluation protocol")
print("   Con: ~3 min extra compute per additional seed")
print("   Risk: LOW — averaging is always safe")
print()
print("2. MORE MEN GNN SEEDS (e.g., 10+ instead of 7)")  
print("   Pro: Further variance reduction")
print("   Con: Diminishing returns (7 is already decent)")
print("   Risk: LOW")
print()

print("=" * 70)
print("RISKY / LIKELY OVERFITTING:")
print("=" * 70)
print()
print("3. TWEAK ALPHA CAPS/FLOORS")
print("   e.g., D0_CAP=0.15 instead of 0.20")
print("   Risk: HIGH — optimizing the ONE backtest we have")
print()
print("4. CHANGE DISAGREEMENT CUTOFFS (0.4, 1.2)")
print("   Risk: HIGH — same overfitting concern")
print()
print("5. CHANGE CLIPPING (0.02 → 0.015)")
print("   Risk: MODERATE — looser clips help if model is well-calibrated")
print("   but punish severely on upsets")
print()
print("6. ADD TEMPERATURE SCALING or PLATT CALIBRATION")
print("   Risk: MODERATE — requires additional fit on same data")
print("   Could help if model is systematically over/under-confident")
print()

# ── Quantify potential ────────────────────────────────────────────────
print("=" * 70)
print("EXPECTED MAGNITUDE OF GAINS:")
print("=" * 70)
print()
print("Theoretical: At 0.1615, we're predicting ~2216 games.")
print("  Noise floor for Brier ≈ sqrt(var/n)")
n = 2216
brier = 0.161546
# Approximate SE of Brier score
se = np.sqrt(brier * (1 - brier) / n) * 0.5  # rough approximation
print(f"  Rough SE of Brier ≈ {se:.4f}")
print(f"  95% CI ≈ [{brier - 1.96*se:.4f}, {brier + 1.96*se:.4f}]")
print()
print("  Any improvement < ~0.003 is within noise.")
print("  Going from 0.1615 → 0.1600 would be heroic AND suspicious.")
print()

# More precise SE calculation
# Brier score = mean of (p_i - y_i)^2
# If sq errors have std σ, then SE = σ/sqrt(n)
# Typical σ for Brier-type losses ~ 0.15-0.20
sigma_approx = 0.17  # ballpark std of squared errors
se2 = sigma_approx / np.sqrt(n)
print(f"  More precise SE (assuming σ≈{sigma_approx}): {se2:.4f}")
print(f"  95% CI ≈ [{brier - 1.96*se2:.4f}, {brier + 1.96*se2:.4f}]")
print()

print("=" * 70)
print("VERDICT")
print("=" * 70)
print()
print("The ONLY defensible improvement is adding Women's GNN seeds")
print("(7 instead of 3). Expected gain: small (maybe 0.0001-0.0005)")
print("but legitimate, and it also helps 2026 deployment stability.")
print()
print("Everything else that moves the needle is overfitting.")
print("At ~2200 games, our Brier SE is ~0.004.")
print("The v3.18 at 0.1615 is already well within noise of 'optimal'.")
print()
print("RECOMMENDATION: Submit v3.18 as-is (tight-clip). The model")
print("is as good as we can confidently make it. Chasing 0.160x by")
print("tweaking parameters would be fooling ourselves.")
