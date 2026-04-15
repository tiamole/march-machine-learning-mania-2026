"""
v4.0 – CARD Diffusion Model for NCAA Tournament Win Probability
================================================================
Classification And Regression Diffusion (CARD) applied to margin prediction,
conditioned on the v3.0.3 strength-pillar feature set.

Architecture
------------
- Forward process: corrupt game margin with cosine noise schedule
- Denoiser: MLP conditioned on (team-pair features, noisy margin, timestep)
- Inference: K-sample DDIM reverse, average → sigmoid → probability
- Calibration: LOOCV margin-scale (same protocol as v3.5)

Backtesting
-----------
Expanding-window, 2008-2025 (skip 2020), Brier score.
v2 window = 2022-2025 for direct comparison with v3.14 and v3.18.

Usage
-----
    python v40_card_diffusion.py          # full backtest both genders
    python v40_card_diffusion.py --men    # men only
    python v40_card_diffusion.py --women  # women only
"""

import sys, os, math, logging, argparse, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import expit, logit
from scipy.optimize import minimize_scalar

# ── Logging ──────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("v4.0-CARD")

# ── Paths & constants ────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
sys.path.insert(0, str(SCRIPT_DIR))

EVAL_START = 2008
CLIP_LO, CLIP_HI = 0.02, 0.98

# CARD hyperparameters
T_DIFFUSION  = 200      # diffusion timesteps (reduced from 1000; NCAA is small)
DDIM_STEPS   = 50       # inference steps (DDIM subsampling)
K_SAMPLES    = 64       # samples per matchup at inference
HIDDEN_DIM   = 192      # denoiser hidden width
N_BLOCKS     = 4        # denoiser depth
DROPOUT      = 0.10
LR           = 5e-4
WEIGHT_DECAY = 1e-3
EPOCHS       = 300
PATIENCE     = 25
BATCH_SIZE   = 256

# Multi-seed for stability
SEEDS = [7, 42, 314]

# =====================================================================
#  COSINE NOISE SCHEDULE
# =====================================================================

def cosine_beta_schedule(T, s=0.008):
    """Cosine schedule from Nichol & Dhariwal (2021)."""
    steps = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos((steps / T + s) / (1 + s) * (math.pi / 2)) ** 2
    alphas_bar = f / f[0]
    betas = 1 - alphas_bar[1:] / alphas_bar[:-1]
    betas = torch.clamp(betas, 0.0001, 0.9999)
    return betas.float()


def precompute_schedule(T):
    """Precompute all schedule quantities."""
    betas = cosine_beta_schedule(T)
    alphas = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)
    alpha_bar_prev = torch.cat([torch.ones(1), alpha_bar[:-1]])
    sqrt_alpha_bar = torch.sqrt(alpha_bar)
    sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)
    return {
        "betas": betas,
        "alphas": alphas,
        "alpha_bar": alpha_bar,
        "alpha_bar_prev": alpha_bar_prev,
        "sqrt_ab": sqrt_alpha_bar,
        "sqrt_1_ab": sqrt_one_minus_alpha_bar,
    }


# =====================================================================
#  SINUSOIDAL TIME EMBEDDING
# =====================================================================

class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -emb)
        emb = t[:, None].float() * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


# =====================================================================
#  CARD DENOISER
# =====================================================================

class CARDDenoiser(nn.Module):
    """
    f_theta(x, y_t, t) → predicted clean margin x0.

    Input:  concat(x_features, y_t, time_emb)
    Output: scalar x0 prediction (same dim as y_t)
    """
    def __init__(self, feature_dim, hidden=HIDDEN_DIM, n_blocks=N_BLOCKS,
                 time_dim=64, dropout=DROPOUT):
        super().__init__()
        self.time_emb = SinusoidalTimeEmb(time_dim)
        in_dim = feature_dim + 1 + time_dim  # features + y_t + time

        layers = [nn.Linear(in_dim, hidden), nn.SiLU(), nn.Dropout(dropout)]
        for _ in range(n_blocks - 1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(dropout)]
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x_feat, y_t, t):
        """
        x_feat: (B, F) conditioning features
        y_t:    (B, 1) noisy margin
        t:      (B,)   timestep indices
        """
        t_emb = self.time_emb(t)                           # (B, time_dim)
        inp = torch.cat([x_feat, y_t, t_emb], dim=-1)      # (B, F+1+time_dim)
        return self.net(inp)                                # (B, 1)


# =====================================================================
#  CARD TRAINING
# =====================================================================

def train_card(X_np, y_margin_np, seed=42, device="cpu"):
    """
    Train a CARD denoiser on (features, margin) pairs.

    X_np:       (N, F) feature matrix (already scaled)
    y_margin_np: (N,)  game margins (teamA - teamB perspective)

    Returns trained model.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    sched = precompute_schedule(T_DIFFUSION)
    sqrt_ab = sched["sqrt_ab"].to(device)
    sqrt_1_ab = sched["sqrt_1_ab"].to(device)

    F = X_np.shape[1]
    model = CARDDenoiser(feature_dim=F).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=8, factor=0.5, min_lr=1e-6)

    X_t = torch.tensor(X_np, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_margin_np, dtype=torch.float32, device=device).unsqueeze(-1)
    N = X_t.shape[0]

    # Train/val split (last 15% chronologically → use random since we have no time order)
    n_val = max(int(N * 0.15), 20)
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(seed))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    X_train, y_train = X_t[train_idx], y_t[train_idx]
    X_val, y_val = X_t[val_idx], y_t[val_idx]
    N_train = X_train.shape[0]

    best_val_loss = float("inf")
    best_state = None
    wait = 0

    for epoch in range(EPOCHS):
        model.train()

        # Shuffle
        shuf = torch.randperm(N_train, device=device)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, N_train, BATCH_SIZE):
            idx = shuf[start:start + BATCH_SIZE]
            xb = X_train[idx]
            yb = y_train[idx]
            B = xb.shape[0]

            # Sample random timesteps
            t = torch.randint(0, T_DIFFUSION, (B,), device=device)
            noise = torch.randn_like(yb)

            # Forward diffusion: q(y_t | y_0)
            ab = sqrt_ab[t].unsqueeze(-1)
            one_ab = sqrt_1_ab[t].unsqueeze(-1)
            y_noisy = ab * yb + one_ab * noise

            # x0-prediction: predict clean margin directly
            pred = model(xb, y_noisy, t)
            loss = nn.functional.mse_loss(pred, yb)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_train = epoch_loss / max(n_batches, 1)

        # Validation (x0-prediction loss)
        model.eval()
        with torch.no_grad():
            t_v = torch.randint(0, T_DIFFUSION, (X_val.shape[0],), device=device)
            noise_v = torch.randn_like(y_val)
            ab_v = sqrt_ab[t_v].unsqueeze(-1)
            one_ab_v = sqrt_1_ab[t_v].unsqueeze(-1)
            y_noisy_v = ab_v * y_val + one_ab_v * noise_v
            pred_v = model(X_val, y_noisy_v, t_v)
            val_loss = nn.functional.mse_loss(pred_v, y_val).item()

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if wait >= PATIENCE:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


# =====================================================================
#  DDIM INFERENCE
# =====================================================================

@torch.no_grad()
def ddim_sample(model, X_feat, sched, K=K_SAMPLES, ddim_steps=DDIM_STEPS, device="cpu"):
    """
    DDIM sampling with x0-prediction: generate K margin samples per matchup.

    Model directly predicts x0 (clean margin), so no division-by-near-zero.
    Returns (N, K) margin samples.
    """
    alpha_bar = sched["alpha_bar"].to(device)
    N, F = X_feat.shape

    # DDIM sub-sequence: evenly-spaced timestep indices (full range is safe now)
    step_indices = torch.linspace(0, T_DIFFUSION - 1, ddim_steps + 1).long()
    timesteps = step_indices.flip(0)  # high → low

    all_samples = []

    for k in range(K):
        # Start from pure noise at t=T-1
        y_t = torch.randn(N, 1, device=device)

        for i in range(len(timesteps) - 1):
            t_now = timesteps[i]
            t_next = timesteps[i + 1]

            t_batch = torch.full((N,), t_now.item(), device=device, dtype=torch.long)

            # x0-prediction: model directly outputs predicted clean margin
            x0_pred = model(X_feat, y_t, t_batch)
            x0_pred = x0_pred.clamp(-5.0, 5.0)

            ab_now = alpha_bar[t_now]
            ab_next = alpha_bar[t_next]

            # Derive implied noise from x0 prediction
            eps_pred = (y_t - ab_now.sqrt() * x0_pred) / (1 - ab_now).sqrt().clamp(min=1e-6)

            # DDIM deterministic step (eta=0)
            y_t = ab_next.sqrt() * x0_pred + (1 - ab_next).sqrt() * eps_pred

        all_samples.append(y_t.squeeze(-1))  # (N,)

    return torch.stack(all_samples, dim=1)  # (N, K)


# =====================================================================
#  FEATURE PIPELINE (reuse v3.0.3)
# =====================================================================

def load_v30_and_build_features():
    """
    Import v3_strength_first and build all strength snapshots.
    Returns (data_dict, snapshots_dict).
    """
    import v3_strength_first as v30

    data = v30.load_data()
    return data, v30


def build_margin_targets(tourney_df):
    """
    Build antisymmetric margin targets from tournament games.
    Convention: teamA = min(wid, lid), margin = teamA_score - teamB_score.
    """
    margins = []
    for _, g in tourney_df.iterrows():
        wid, lid = g["WTeamID"], g["LTeamID"]
        w_score = g["WScore"]
        l_score = g["LScore"]
        if wid < lid:
            margins.append(w_score - l_score)    # teamA won → positive
        else:
            margins.append(-(w_score - l_score))  # teamA lost → negative
    return np.array(margins, dtype=np.float32)


# =====================================================================
#  CALIBRATION (same protocol as v3.5)
# =====================================================================

def fit_margin_scale(margins, labels):
    """Fit sigmoid scale s: p = sigmoid(margin / s), minimize Brier."""
    def neg_obj(s):
        p = expit(margins / s)
        return np.mean((p - labels) ** 2)
    res = minimize_scalar(neg_obj, bounds=(2.0, 25.0), method="bounded")
    return res.x


# =====================================================================
#  EXPANDING-WINDOW BACKTEST
# =====================================================================

def evaluate_card(gender, seeds=SEEDS, device="cpu"):
    """
    Full expanding-window backtest of the CARD diffusion model.

    For each eval season S (2008-2025, skip 2020):
      1. Build strength snapshots (v3.0.3 pipeline) up to S
      2. Build features + margins for all tourney games before S
      3. Train CARD denoiser(s) on (features, margin)
      4. For season S tournament: predict margins via DDIM, collect
      5. LOOCV calibration: fit margin scale on all other seasons

    Returns dict with season-level Brier scores.
    """
    import v3_strength_first as v30

    data = v30.load_data()

    prefix = "m" if gender == "M" else "w"
    reg_compact = data[f"{prefix}_reg"]
    tourney_compact = data[f"{prefix}_tourney"]
    reg_detail = data.get(f"{prefix}_reg_detail")
    seeds_df = data[f"{prefix}_seeds"]

    if reg_compact is None or tourney_compact is None:
        log.error("Missing %s data", gender)
        return {"results": [], "overall_brier": 1.0}

    seed_lookup = v30.build_seed_lookup(seeds_df)

    tourney_seasons = sorted(tourney_compact["Season"].unique())
    eval_seasons = [s for s in tourney_seasons if s >= EVAL_START and s != 2020]

    log.info("=== v4.0 CARD %s: Evaluating %d seasons (%d-%d) ===",
             gender, len(eval_seasons), min(eval_seasons), max(eval_seasons))

    # Compute ALL strength snapshots ONCE (same optimization as v3.0.3)
    max_eval = max(eval_seasons)
    log.info("  Computing strength snapshots up to %d...", max_eval)

    bt_model = v30.BradleyTerryElo()
    margin_model = v30.MarginRating()
    eff_model = v30.ScheduleAdjustedEfficiency()

    bt_snap = bt_model.fit_seasons(reg_compact, max_eval)
    margin_snap = margin_model.fit_seasons(reg_compact, max_eval)
    eff_snap = eff_model.fit_all_seasons(reg_compact, reg_detail, max_eval)
    winpct_snap = v30.build_winpct_snapshots(reg_compact, max_eval)

    massey_snap = None
    if gender == "M":
        massey_df = data.get("m_massey")
        massey_snap = v30.build_massey_snapshots(massey_df, max_eval)

    log.info("  Snapshots ready: BT=%d, Margin=%d, Eff=%d",
             len(bt_snap), len(margin_snap), len(eff_snap))

    # ── Phase 1: For each season, train CARD → predict tournament margins ──
    season_data = {}

    for val_season in eval_seasons:
        log.info("  Season %d: training CARD...", val_season)

        # Training data: all tournament games BEFORE val_season
        train_tourney = tourney_compact[tourney_compact["Season"] < val_season]

        if len(train_tourney) < 50:
            log.warning("  Skipping %d: only %d training games", val_season, len(train_tourney))
            continue

        # Build features
        X_train_df, y_labels, meta_train = v30.build_matchup_features(
            train_tourney, bt_snap, margin_snap, eff_snap,
            seed_lookup, winpct_snap, massey_snap
        )

        # Build margin targets (need WScore/LScore from tourney df)
        y_margins = build_margin_targets(train_tourney)

        # Data augmentation: antisymmetric flip (swap teamA↔teamB, negate features+margin)
        X_aug = np.vstack([X_train_df.values, -X_train_df.values])
        y_margins_aug = np.concatenate([y_margins, -y_margins])

        # Standardize features (save scaler for val)
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_aug)

        # Normalize margins to unit variance for diffusion
        margin_mean = y_margins_aug.mean()
        margin_std = y_margins_aug.std() + 1e-8
        y_margins_norm = (y_margins_aug - margin_mean) / margin_std

        # Validation features
        val_tourney = tourney_compact[tourney_compact["Season"] == val_season]
        X_val_df, y_val_labels, meta_val = v30.build_matchup_features(
            val_tourney, bt_snap, margin_snap, eff_snap,
            seed_lookup, winpct_snap, massey_snap
        )

        if len(X_val_df) == 0:
            log.warning("  No val games for %d", val_season)
            continue

        X_val = scaler.transform(X_val_df.values)

        # Train CARD with multiple seeds, average margin predictions
        all_margin_preds = []
        for sd in seeds:
            model = train_card(X_train, y_margins_norm, seed=sd, device=device)

            # DDIM inference
            X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
            sched = precompute_schedule(T_DIFFUSION)
            samples = ddim_sample(model, X_val_t, sched, K=K_SAMPLES, device=device)
            # (N_val, K) → mean margin per game
            mean_margins_norm = samples.mean(dim=1).cpu().numpy()

            # Unnormalize
            mean_margins = mean_margins_norm * margin_std + margin_mean
            all_margin_preds.append(mean_margins)

            del model
            torch.cuda.empty_cache() if device != "cpu" else None

        # Average across seeds
        avg_margins = np.mean(all_margin_preds, axis=0)

        game_ids = list(zip(
            [val_season] * len(y_val_labels),
            meta_val["TeamA"].values,
            meta_val["TeamB"].values,
        ))

        season_data[val_season] = {
            "margins": avg_margins,
            "labels": y_val_labels,
            "game_ids": game_ids,
            "n": len(y_val_labels),
        }

        log.info("    %d: %d games, margin mean=%.2f, std=%.2f",
                 val_season, len(avg_margins), avg_margins.mean(), avg_margins.std())

    # ── Phase 2: LOOCV calibration (same as v3.5) ──────────────────────
    log.info("  Phase 2: LOOCV margin-scale calibration...")

    results = []
    eval_with_data = [s for s in eval_seasons if s in season_data]

    for val_season in eval_with_data:
        # Fit s on ALL OTHER seasons
        other_m, other_l = [], []
        for s in eval_with_data:
            if s == val_season:
                continue
            if s in season_data:
                other_m.extend(season_data[s]["margins"].tolist())
                other_l.extend(season_data[s]["labels"].tolist())

        if len(other_m) < 30:
            s_cal = 10.0
        else:
            s_cal = fit_margin_scale(np.array(other_m), np.array(other_l))

        raw_margins = season_data[val_season]["margins"]
        probs = expit(raw_margins / max(s_cal, 0.1))
        probs = np.clip(probs, CLIP_LO, CLIP_HI)

        labels = season_data[val_season]["labels"]
        brier = np.mean((probs - labels) ** 2)
        acc = np.mean((probs > 0.5) == labels)

        results.append({
            "season": val_season,
            "preds": probs,
            "labels": labels,
            "game_ids": season_data[val_season]["game_ids"],
            "n": len(labels),
            "brier": brier,
            "acc": acc,
            "s_cal": s_cal,
        })

        log.info("    %d: Brier=%.4f | Acc=%.1f%% | s=%.2f | n=%d",
                 val_season, brier, acc * 100, s_cal, len(labels))

    # ── Summary ──────────────────────────────────────────────────────
    if not results:
        return {"results": [], "overall_brier": 1.0}

    total = sum(r["n"] for r in results)
    overall_brier = sum(r["brier"] * r["n"] for r in results) / total
    overall_acc = sum(r["acc"] * r["n"] for r in results) / total

    # Window metrics
    def window_brier(lo, hi):
        sub = [r for r in results if lo <= r["season"] <= hi]
        if not sub:
            return float("nan")
        n = sum(r["n"] for r in sub)
        return sum(r["brier"] * r["n"] for r in sub) / n

    v2 = window_brier(2022, 2025)
    full = window_brier(2008, 2025)
    recent = window_brier(2015, 2025)

    log.info("  %s RESULTS: v2=%.6f | full=%.6f | recent=%.6f | acc=%.1f%% | n=%d",
             gender, v2, full, recent, overall_acc * 100, total)

    return {
        "results": results,
        "overall_brier": overall_brier,
        "v2": v2,
        "full": full,
        "recent": recent,
        "total_games": total,
    }


# =====================================================================
#  BLENDING: v4.0 CARD + v3.0.3 (logit-space)
# =====================================================================

def evaluate_card_v30_blend(gender, seeds=SEEDS, device="cpu"):
    """
    Evaluate CARD as an ensemble member with v3.0.3.
    Uses the same disagreement-gated blend protocol as v3.18.
    """
    import v3_strength_first as v30

    data = v30.load_data()

    # Run v3.0.3
    log.info("Running v3.0.3 %s...", gender)
    v30_results = v30.evaluate_expanding_window(data, gender)

    # Run CARD
    log.info("Running v4.0 CARD %s...", gender)
    card_results = evaluate_card(gender, seeds=seeds, device=device)

    if not v30_results.get("season_results") or not card_results.get("results"):
        log.error("Missing results for blend")
        return {}

    # Match predictions by game_id
    v30_map = {}
    for sr in v30_results["season_results"]:
        for i, gid in enumerate(sr["game_ids"]):
            v30_map[gid] = (sr["preds"][i], sr["labels"][i], sr["season"])

    matched = []
    for sr in card_results["results"]:
        for i, gid in enumerate(sr["game_ids"]):
            gid_t = tuple(gid) if isinstance(gid, list) else gid
            if gid_t in v30_map:
                p30, lab, season = v30_map[gid_t]
                p_card = sr["preds"][i]
                matched.append((season, p30, p_card, lab, gid_t))

    if not matched:
        log.error("No matched games for blend")
        return {}

    log.info("  Matched %d games for blend", len(matched))

    # Simple LOOCV alpha blend (logit-space)
    eval_seasons = sorted(set(m[0] for m in matched))
    blend_results = []

    for val_season in eval_seasons:
        val_games = [m for m in matched if m[0] == val_season]
        other_games = [m for m in matched if m[0] != val_season]

        if len(other_games) < 30:
            alpha = 0.5
        else:
            # Grid search alpha on other seasons
            best_a, best_b = 0.5, 1e9
            for a in np.arange(0.0, 1.01, 0.02):
                brier_sum = 0
                for _, p30, pc, lab, _ in other_games:
                    z30 = logit(np.clip(p30, 0.001, 0.999))
                    zc = logit(np.clip(pc, 0.001, 0.999))
                    bp = expit(a * z30 + (1 - a) * zc)
                    bp = np.clip(bp, CLIP_LO, CLIP_HI)
                    brier_sum += (bp - lab) ** 2
                avg_b = brier_sum / len(other_games)
                if avg_b < best_b:
                    best_b = avg_b
                    best_a = a
            alpha = best_a

        # Apply blend to val season
        season_brier = 0
        season_n = 0
        for _, p30, pc, lab, gid in val_games:
            z30 = logit(np.clip(p30, 0.001, 0.999))
            zc = logit(np.clip(pc, 0.001, 0.999))
            bp = expit(alpha * z30 + (1 - alpha) * zc)
            bp = np.clip(bp, CLIP_LO, CLIP_HI)
            season_brier += (bp - lab) ** 2
            season_n += 1

        avg_brier = season_brier / season_n if season_n > 0 else 1.0
        blend_results.append({
            "season": val_season,
            "brier": avg_brier,
            "n": season_n,
            "alpha": alpha,
        })
        log.info("    %d: blend_brier=%.4f  alpha=%.2f (v30 weight)  n=%d",
                 val_season, avg_brier, alpha, season_n)

    # Window metrics for blend
    def window_brier(lo, hi):
        sub = [r for r in blend_results if lo <= r["season"] <= hi]
        if not sub:
            return float("nan")
        n = sum(r["n"] for r in sub)
        return sum(r["brier"] * r["n"] for r in sub) / n

    blend_v2 = window_brier(2022, 2025)
    blend_full = window_brier(2008, 2025)

    log.info("  %s BLEND: v2=%.6f | full=%.6f", gender, blend_v2, blend_full)

    return {
        "blend_results": blend_results,
        "blend_v2": blend_v2,
        "blend_full": blend_full,
        "card_standalone": card_results,
        "v30_standalone": v30_results,
    }


# =====================================================================
#  MAIN
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="v4.0 CARD Diffusion Backtest")
    parser.add_argument("--men", action="store_true", help="Men only")
    parser.add_argument("--women", action="store_true", help="Women only")
    parser.add_argument("--blend", action="store_true", help="Also run v30+CARD blend")
    parser.add_argument("--gpu", action="store_true", help="Use GPU if available")
    args = parser.parse_args()

    device = "cuda" if args.gpu and torch.cuda.is_available() else "cpu"
    log.info("Device: %s", device)

    genders = []
    if args.men:
        genders = ["M"]
    elif args.women:
        genders = ["W"]
    else:
        genders = ["M", "W"]

    t0 = time.time()

    all_results = {}
    for gender in genders:
        if args.blend:
            all_results[gender] = evaluate_card_v30_blend(gender, device=device)
        else:
            all_results[gender] = evaluate_card(gender, device=device)

    # ── Combined v2 (if both genders) ──
    if len(genders) == 2 and not args.blend:
        m_res = all_results.get("M", {})
        w_res = all_results.get("W", {})

        m_results = m_res.get("results", [])
        w_results = w_res.get("results", [])

        def combined_window(lo, hi):
            m_sub = [r for r in m_results if lo <= r["season"] <= hi]
            w_sub = [r for r in w_results if lo <= r["season"] <= hi]
            total_n = sum(r["n"] for r in m_sub) + sum(r["n"] for r in w_sub)
            if total_n == 0:
                return float("nan")
            total_s = (sum(r["brier"] * r["n"] for r in m_sub) +
                       sum(r["brier"] * r["n"] for r in w_sub))
            return total_s / total_n

        combined_v2 = combined_window(2022, 2025)
        combined_full = combined_window(2008, 2025)

        log.info("")
        log.info("=" * 60)
        log.info("v4.0 CARD STANDALONE RESULTS")
        log.info("=" * 60)
        log.info("  M v2=%.6f   M full=%.6f",
                 m_res.get("v2", float("nan")), m_res.get("full", float("nan")))
        log.info("  W v2=%.6f   W full=%.6f",
                 w_res.get("v2", float("nan")), w_res.get("full", float("nan")))
        log.info("  Combined v2=%.6f   Combined full=%.6f",
                 combined_v2, combined_full)

    elif len(genders) == 2 and args.blend:
        m_blend = all_results.get("M", {})
        w_blend = all_results.get("W", {})

        m_br = m_blend.get("blend_results", [])
        w_br = w_blend.get("blend_results", [])

        def combined_blend_window(lo, hi):
            m_sub = [r for r in m_br if lo <= r["season"] <= hi]
            w_sub = [r for r in w_br if lo <= r["season"] <= hi]
            total_n = sum(r["n"] for r in m_sub) + sum(r["n"] for r in w_sub)
            if total_n == 0:
                return float("nan")
            total_s = (sum(r["brier"] * r["n"] for r in m_sub) +
                       sum(r["brier"] * r["n"] for r in w_sub))
            return total_s / total_n

        log.info("")
        log.info("=" * 60)
        log.info("v4.0 CARD + v3.0.3 BLEND RESULTS")
        log.info("=" * 60)

        # Standalone metrics
        m_card = m_blend.get("card_standalone", {})
        w_card = w_blend.get("card_standalone", {})
        log.info("  CARD standalone:  M v2=%.6f   W v2=%.6f",
                 m_card.get("v2", float("nan")), w_card.get("v2", float("nan")))

        # Blend metrics
        log.info("  v30+CARD blend:   M v2=%.6f   W v2=%.6f",
                 m_blend.get("blend_v2", float("nan")),
                 w_blend.get("blend_v2", float("nan")))

        combined_blend_v2 = combined_blend_window(2022, 2025)
        combined_blend_full = combined_blend_window(2008, 2025)
        log.info("  Combined blend:   v2=%.6f   full=%.6f",
                 combined_blend_v2, combined_blend_full)

    elapsed = time.time() - t0
    log.info("")
    log.info("Total time: %.1f seconds (%.1f min)", elapsed, elapsed / 60)

    # ── Reference: v3.14 combined v2 ≈ 0.1626, v3.18 combined v2 = 0.1615 ──
    log.info("")
    log.info("REFERENCE BASELINES:")
    log.info("  v3.14 combined v2 = 0.1626")
    log.info("  v3.18 combined v2 = 0.1615  (current champion)")


if __name__ == "__main__":
    main()
