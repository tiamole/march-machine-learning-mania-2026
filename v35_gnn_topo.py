"""
v3.5 — Stronger GNN: Margin Regression + Topo Features + Pooled Blend
======================================================================
Three targeted changes from v3.4b:
  1. Margin regression (SmoothL1) instead of BCE → sharper predictions
  2. Graph-topological node features (PageRank, win_rate, avg_margin,
     degree, SOS) instead of all-ones → more capacity without leaking
  3. Pooled LOOCV calibration + pooled LOOCV α → drastically less
     variance than per-season expanding-window fitting

Architecture: 3-layer GINE, 96 hidden, 5 topo node feats, 4 edge feats.
Loss: SmoothL1(beta=5) on clipped margin.
Tournament: antisymmetric margin → sigmoid(m/s) with LOOCV-pooled s.
Blend: logit blend with LOOCV α per gender.

Usage:
  py v35_gnn_topo.py --eval-only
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
from scipy.optimize import minimize_scalar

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
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv
from torch_geometric.data import Data

# ─── Project ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"

CLIP_LO, CLIP_HI = 0.02, 0.98
EVAL_START_SEASON = 2008

# Model config
NODE_FEAT_DIM = 5   # pagerank, win_rate, avg_margin_norm, degree_norm, sos
EDGE_FEAT_DIM = 4   # margin_norm, neutral, home, day_scaled
MARGIN_CLIP = 25.0
HIDDEN_DIM = 96
N_LAYERS = 3
DROPOUT = 0.15

SEEDS = [7, 42, 314]
LATE_DAY_CUTOFF = 100

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("v35")


def set_all_seeds(seed: int):
    """Lock every RNG source for full reproducibility (CPU)."""
    import random as _random
    _random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ═══════════════════════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_data():
    data = {}
    files = {
        "m_reg": "MRegularSeasonCompactResults.csv",
        "w_reg": "WRegularSeasonCompactResults.csv",
        "m_tourney": "MNCAATourneyCompactResults.csv",
        "w_tourney": "WNCAATourneyCompactResults.csv",
        "m_seeds": "MNCAATourneySeeds.csv",
        "w_seeds": "WNCAATourneySeeds.csv",
        "sample_sub": "SampleSubmissionStage1.csv",
    }
    for key, fname in files.items():
        path = DATA_DIR / fname
        if path.exists():
            data[key] = pd.read_csv(path)
            log.info("Loaded %s: %d rows", fname, len(data[key]))
        else:
            log.warning("Missing: %s", fname)
            data[key] = None
    return data


def parse_seed(s):
    return int(s[1:3])


def build_seed_lookup(seeds_df):
    if seeds_df is None:
        return {}
    return {(r["Season"], r["TeamID"]): parse_seed(r["Seed"])
            for _, r in seeds_df.iterrows()}


# ═══════════════════════════════════════════════════════════════════════════════
# Graph Construction with Topological Node Features
# ═══════════════════════════════════════════════════════════════════════════════

def _pagerank(n_nodes, win_src, win_dst, damping=0.85, n_iter=30):
    """Power-iteration PageRank on reversed beats graph.

    Reversed = loser→winner edges, so winners accumulate authority
    from the teams they beat (transitive strength).
    """
    if n_nodes == 0:
        return np.zeros(0)

    # In reversed graph: losers are sources, winners are destinations
    out_deg = np.zeros(n_nodes)
    for d in win_dst:       # losers = sources in reversed graph
        out_deg[d] += 1

    pr = np.ones(n_nodes) / n_nodes
    for _ in range(n_iter):
        new_pr = np.full(n_nodes, (1 - damping) / n_nodes)
        for i in range(len(win_src)):
            src_rev = win_dst[i]   # loser  (source in reversed graph)
            dst_rev = win_src[i]   # winner (dest in reversed graph)
            if out_deg[src_rev] > 0:
                new_pr[dst_rev] += damping * pr[src_rev] / out_deg[src_rev]
        pr = new_pr
    return pr


def build_season_graph(reg_compact, season, max_day=154):
    """Build directed game graph with topo node features and margin targets.

    Node features (5): [pagerank, win_rate, avg_margin_norm, degree_norm, sos]
    Edge features (4): [margin_norm, neutral, home, day_scaled]
    Edge targets: clipped raw margin from src perspective.
    """
    sg = reg_compact[(reg_compact["Season"] == season) &
                     (reg_compact["DayNum"] <= max_day)]
    if sg.empty:
        return None, {}, {}, np.array([]), np.array([])

    team_ids = sorted(set(sg["WTeamID"].tolist() + sg["LTeamID"].tolist()))
    if len(team_ids) < 2:
        return None, {}, {}, np.array([]), np.array([])

    team_to_idx = {tid: i for i, tid in enumerate(team_ids)}
    idx_to_team = {i: tid for tid, i in team_to_idx.items()}
    n_nodes = len(team_ids)

    # ── Build edges and per-team stats ────────────────────────────────
    edge_src, edge_dst = [], []
    edge_feats = []
    edge_margins = []      # raw clipped margin, src perspective
    edge_days = []

    # For PageRank: winner→loser indices (one per game)
    win_src_pr, win_dst_pr = [], []

    # Per-team accumulators
    win_count = np.zeros(n_nodes)
    loss_count = np.zeros(n_nodes)
    margin_sum = np.zeros(n_nodes)

    for _, g in sg.iterrows():
        w_id, l_id = int(g["WTeamID"]), int(g["LTeamID"])
        margin = float(g["WScore"] - g["LScore"])
        margin_clip = np.clip(margin, -MARGIN_CLIP, MARGIN_CLIP)
        margin_norm = margin_clip / MARGIN_CLIP
        wloc = g.get("WLoc", "N")
        day_scaled = float(g["DayNum"]) / 154.0

        w_idx, l_idx = team_to_idx[w_id], team_to_idx[l_id]

        # Per-team stats
        win_count[w_idx] += 1
        loss_count[l_idx] += 1
        margin_sum[w_idx] += margin_clip
        margin_sum[l_idx] -= margin_clip
        win_src_pr.append(w_idx)
        win_dst_pr.append(l_idx)

        # Winner → Loser edge (even index)
        edge_src.append(w_idx)
        edge_dst.append(l_idx)
        edge_feats.append([margin_norm, 1.0 if wloc == "N" else 0.0,
                           1.0 if wloc == "H" else 0.0, day_scaled])
        edge_margins.append(margin_clip)     # positive: src won
        edge_days.append(float(g["DayNum"]))

        # Loser → Winner edge (odd index)
        edge_src.append(l_idx)
        edge_dst.append(w_idx)
        edge_feats.append([-margin_norm, 1.0 if wloc == "N" else 0.0,
                           1.0 if wloc == "A" else 0.0, day_scaled])
        edge_margins.append(-margin_clip)    # negative: src lost
        edge_days.append(float(g["DayNum"]))

    # ── Topological node features ─────────────────────────────────────
    total_games = win_count + loss_count
    max_games = max(total_games.max(), 1)

    # 1. PageRank (transitive strength)
    pr = _pagerank(n_nodes, np.array(win_src_pr), np.array(win_dst_pr))
    pr_norm = pr / max(pr.max(), 1e-10)

    # 2. Win rate
    win_rate = win_count / np.maximum(total_games, 1)

    # 3. Average margin (normalised)
    avg_margin = margin_sum / np.maximum(total_games, 1)
    avg_margin_norm = np.clip(avg_margin, -MARGIN_CLIP, MARGIN_CLIP) / MARGIN_CLIP

    # 4. Degree (normalised)
    degree_norm = total_games / max_games

    # 5. SOS: average opponent PageRank (iterate winner→loser edges only)
    opp_pr_sum = np.zeros(n_nodes)
    opp_count = np.zeros(n_nodes)
    for i in range(0, len(edge_src), 2):   # even = winner→loser
        w_idx_e, l_idx_e = edge_src[i], edge_dst[i]
        opp_pr_sum[w_idx_e] += pr_norm[l_idx_e]
        opp_count[w_idx_e] += 1
        opp_pr_sum[l_idx_e] += pr_norm[w_idx_e]
        opp_count[l_idx_e] += 1
    sos = opp_pr_sum / np.maximum(opp_count, 1)

    # Stack
    node_feats = np.stack([pr_norm, win_rate, avg_margin_norm,
                           degree_norm, sos], axis=1)

    x = torch.tensor(node_feats, dtype=torch.float32)
    edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    edge_attr = torch.tensor(edge_feats, dtype=torch.float32)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    return data, team_to_idx, idx_to_team, np.array(edge_margins), np.array(edge_days)


# ═══════════════════════════════════════════════════════════════════════════════
# GINE Margin Predictor (3-layer, 96 hidden)
# ═══════════════════════════════════════════════════════════════════════════════

class GINEMarginPredictor(nn.Module):
    """3-layer GINE trained to predict game margin from graph topology."""

    def __init__(self, hidden_dim=HIDDEN_DIM, n_layers=N_LAYERS, dropout=DROPOUT):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.dropout = dropout

        self.node_proj = nn.Sequential(
            nn.Linear(NODE_FEAT_DIM, hidden_dim),
            nn.ReLU(),
        )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(n_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINEConv(nn=mlp, edge_dim=EDGE_FEAT_DIM,
                                       train_eps=True))
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.margin_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode(self, data):
        x = self.node_proj(data.x)
        for conv, norm in zip(self.convs, self.norms):
            x_new = conv(x, data.edge_index, data.edge_attr)
            x_new = norm(x_new)
            x_new = F.relu(x_new)
            x_new = F.dropout(x_new, p=self.dropout, training=self.training)
            x = x + x_new   # residual
        return x

    def predict_margins(self, node_emb, edge_index):
        src_emb = node_emb[edge_index[0]]
        dst_emb = node_emb[edge_index[1]]
        cat = torch.cat([src_emb, dst_emb], dim=-1)
        return self.margin_head(cat).squeeze(-1)


# ═══════════════════════════════════════════════════════════════════════════════
# Training: Margin Regression on Regular Season
# ═══════════════════════════════════════════════════════════════════════════════

def train_gnn_margin(data_obj, edge_margins, edge_days, seed=42,
                     hidden_dim=HIDDEN_DIM, n_layers=N_LAYERS,
                     dropout=DROPOUT, lr=1e-3, weight_decay=3e-4,
                     epochs=80, patience=8, deterministic=False,
                     late_day_cutoff=None, tourney_reweight=False,
                     neutral_weight=1.25, late_weight_range=(0.5, 1.0),
                     close_game_weight=False, close_lambda=1.0,
                     close_m0=6.0):
    """Train GINE with SmoothL1 on clipped margin.

    Split: DayNum < cutoff = train, >= cutoff = val.
    Scheduler: ReduceLROnPlateau(patience=3, factor=0.5).

    If tourney_reweight=True, training loss is weighted to emphasise
    late-season and neutral-site games (domain-shift correction).

    If close_game_weight=True, an additional multiplicative weight
    w_close = 1 + close_lambda * exp(-|margin|/close_m0) upweights
    games near the decision boundary (margin ~0), improving Brier
    calibration for close-call predictions.
    """
    # Always seed ALL RNG sources so each call is self-contained
    # (invariant to whatever ran before).
    set_all_seeds(seed)              # random + np + torch

    cutoff = late_day_cutoff if late_day_cutoff is not None else LATE_DAY_CUTOFF

    device = torch.device("cpu")
    data_obj = data_obj.to(device)

    train_mask = edge_days < cutoff
    val_mask = edge_days >= cutoff
    if train_mask.sum() < 20 or val_mask.sum() < 10:
        train_mask = np.ones(len(edge_days), dtype=bool)
        val_mask = train_mask.copy()

    train_targets = torch.tensor(
        edge_margins[train_mask], dtype=torch.float32, device=device)
    val_targets = torch.tensor(
        edge_margins[val_mask], dtype=torch.float32, device=device)

    full_ei = data_obj.edge_index
    train_idx = torch.arange(len(edge_margins), device=device)[
        torch.tensor(train_mask)]
    val_idx = torch.arange(len(edge_margins), device=device)[
        torch.tensor(val_mask)]

    # ── Sample weights (tourney-likeness + close-game) ────────────
    train_weights = None
    use_weights = tourney_reweight or close_game_weight
    if use_weights:
        w_all = np.ones(len(edge_margins), dtype=np.float64)

        if tourney_reweight:
            edge_attr_np = data_obj.edge_attr.cpu().numpy()
            # edge_attr cols: [margin_norm, neutral, home, day_scaled]
            day_scaled_all = edge_attr_np[:, 3]
            neutral_all = edge_attr_np[:, 1]
            home_all = edge_attr_np[:, 2]

            lo, hi = late_weight_range
            w_day = lo + (hi - lo) * day_scaled_all   # parameterised
            w_neutral = np.where(neutral_all > 0.5, neutral_weight, 1.0)
            w_away = np.where((home_all < 0.5) & (neutral_all < 0.5), 1.10, 1.0)
            w_all *= w_day * w_neutral * w_away

        if close_game_weight:
            # Upweight games near the decision boundary (margin ~0)
            abs_margin = np.abs(edge_margins)
            w_close = 1.0 + close_lambda * np.exp(-abs_margin / close_m0)
            w_all *= w_close

        w_train = w_all[train_mask]
        w_train = w_train / w_train.mean()        # normalise to keep loss scale
        train_weights = torch.tensor(w_train, dtype=torch.float32, device=device)

    model = GINEMarginPredictor(hidden_dim, n_layers, dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=3, factor=0.5, min_lr=1e-5)
    criterion_val = nn.SmoothL1Loss(beta=5.0)
    criterion_train = (nn.SmoothL1Loss(beta=5.0, reduction='none')
                       if use_weights
                       else nn.SmoothL1Loss(beta=5.0))

    best_val_loss = float("inf")
    best_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        node_emb = model.encode(data_obj)
        pred_all = model.predict_margins(node_emb, full_ei)

        if use_weights:
            loss_vec = criterion_train(pred_all[train_idx], train_targets)
            loss = (train_weights * loss_vec).mean()
        else:
            loss = criterion_train(pred_all[train_idx], train_targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            node_emb_v = model.encode(data_obj)
            pred_v = model.predict_margins(node_emb_v, full_ei)
            val_loss = criterion_val(pred_v[val_idx], val_targets).item()

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if wait >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


# ═══════════════════════════════════════════════════════════════════════════════
# Tournament Prediction: Direct Antisymmetric Margin
# ═══════════════════════════════════════════════════════════════════════════════

def predict_tournament_margin(model, graph_data, t2i, tourney_df):
    """Predict tournament margins directly via antisymmetric edge head.

    m = (head(h_A||h_B) - head(h_B||h_A)) / 2
    Returns raw margins, labels, game_ids.
    """
    model.eval()
    with torch.no_grad():
        node_emb = model.encode(graph_data)

    margins, labels, game_ids = [], [], []

    for _, g in tourney_df.iterrows():
        w, l = int(g["WTeamID"]), int(g["LTeamID"])
        team_a, team_b = min(w, l), max(w, l)

        if team_a not in t2i or team_b not in t2i:
            continue

        h_a = node_emb[t2i[team_a]]
        h_b = node_emb[t2i[team_b]]

        with torch.no_grad():
            cat_ab = torch.cat([h_a, h_b]).unsqueeze(0)
            cat_ba = torch.cat([h_b, h_a]).unsqueeze(0)
            m_ab = model.margin_head(cat_ab).item()
            m_ba = model.margin_head(cat_ba).item()

        margin = (m_ab - m_ba) / 2.0
        margins.append(margin)
        labels.append(1.0 if w == team_a else 0.0)
        game_ids.append((int(g["Season"]), team_a, team_b))

    return np.array(margins), np.array(labels), game_ids


# ═══════════════════════════════════════════════════════════════════════════════
# Calibration: Margin → Probability
# ═══════════════════════════════════════════════════════════════════════════════

def _manual_log_loss(y_true, y_pred):
    p = np.clip(y_pred, 1e-15, 1 - 1e-15)
    return -np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))


def fit_margin_scale(margins, labels):
    """Fit s minimising Brier of sigmoid(margin / s)."""
    def brier(s):
        probs = expit(margins / max(s, 0.1))
        return np.mean((probs - labels) ** 2)

    res = minimize_scalar(brier, bounds=(2.0, 20.0), method="bounded")
    return res.x if res.success else 8.0


# ═══════════════════════════════════════════════════════════════════════════════
# Core Evaluation: v3.5 per gender
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_v35(data, gender, seeds=SEEDS, deterministic=False,
                 late_day_cutoff=None, tourney_reweight=False,
                 patience=8,
                 neutral_weight=1.25, late_weight_range=(0.5, 1.0),
                 close_game_weight=False, close_lambda=1.0,
                 close_m0=6.0):
    """Two-phase evaluation:

    Phase 1 — For every tournament season, train GNN(s) and predict
              that season's tournament matchups via direct margin head.
    Phase 2 — LOOCV margin-scale calibration across seasons: for each
              eval season, fit s on all OTHER seasons, convert to probs.
    """
    prefix = "m" if gender == "M" else "w"
    reg_compact = data[f"{prefix}_reg"]
    tourney_compact = data[f"{prefix}_tourney"]

    if reg_compact is None or tourney_compact is None:
        return {"results": [], "overall_brier": 1.0}

    tourney_seasons = sorted(tourney_compact["Season"].unique())
    eval_seasons = [s for s in tourney_seasons
                    if s >= EVAL_START_SEASON and s != 2020]

    log.info("  %s v3.5 eval: %d eval seasons, %d total seasons",
             gender, len(eval_seasons),
             len([s for s in tourney_seasons if s != 2020]))

    # ── Phase 1: Train GNN + predict for each season ─────────────────
    season_data = {}
    n_done = 0
    n_total = len([s for s in tourney_seasons if s != 2020])

    for season in tourney_seasons:
        if season == 2020:
            continue

        graph_data, t2i, i2t, e_margins, e_days = build_season_graph(
            reg_compact, season)
        if graph_data is None:
            continue

        s_seeds = seeds if season in eval_seasons else [42]

        all_m = []
        for sd in s_seeds:
            model = train_gnn_margin(
                graph_data.clone(), e_margins, e_days, seed=sd,
                hidden_dim=HIDDEN_DIM, n_layers=N_LAYERS, dropout=DROPOUT,
                patience=patience, deterministic=deterministic,
                late_day_cutoff=late_day_cutoff,
                tourney_reweight=tourney_reweight,
                neutral_weight=neutral_weight,
                late_weight_range=late_weight_range,
                close_game_weight=close_game_weight,
                close_lambda=close_lambda,
                close_m0=close_m0)
            m_pred, labels, gids = predict_tournament_margin(
                model, graph_data, t2i,
                tourney_compact[tourney_compact["Season"] == season])
            all_m.append(m_pred)
            del model

        if not all_m or len(all_m[0]) == 0:
            continue

        avg_margins = np.mean(all_m, axis=0)
        season_data[season] = {
            "margins": avg_margins,
            "labels": labels,
            "game_ids": gids,
        }
        n_done += 1
        if n_done % 10 == 0:
            log.info("    Phase 1: %d/%d seasons done", n_done, n_total)

    log.info("    Phase 1 complete: %d seasons", len(season_data))

    all_seasons_with_data = sorted(season_data.keys())

    # Report global s for deployment reference
    all_m_flat = np.concatenate([season_data[s]["margins"]
                                 for s in all_seasons_with_data])
    all_l_flat = np.concatenate([season_data[s]["labels"]
                                 for s in all_seasons_with_data])
    global_s = fit_margin_scale(all_m_flat, all_l_flat)
    log.info("    %s global s (deploy): %.2f", gender, global_s)

    # ── Phase 2: LOOCV margin-scale calibration ──────────────────────
    results = []

    for val_season in eval_seasons:
        if val_season not in season_data:
            continue

        # Fit s on all OTHER seasons
        other_m, other_l = [], []
        for s in all_seasons_with_data:
            if s == val_season:
                continue
            other_m.extend(season_data[s]["margins"].tolist())
            other_l.extend(season_data[s]["labels"].tolist())

        if len(other_m) < 30:
            s_cal = 8.0
        else:
            s_cal = fit_margin_scale(np.array(other_m), np.array(other_l))

        raw_margins = season_data[val_season]["margins"]
        probs = expit(raw_margins / max(s_cal, 0.1))
        probs = np.clip(probs, CLIP_LO, CLIP_HI)

        labels = season_data[val_season]["labels"]
        game_ids = season_data[val_season]["game_ids"]

        brier = np.mean((probs - labels) ** 2)
        ll = _manual_log_loss(labels, probs)
        acc = np.mean((probs > 0.5) == labels)

        results.append({
            "season": val_season,
            "preds": probs,
            "labels": labels,
            "game_ids": game_ids,
            "n": len(labels),
            "brier": brier,
            "ll": ll,
            "acc": acc,
            "s_cal": s_cal,
        })

        log.info("  %s %d: Brier=%.4f | LL=%.4f | Acc=%.1f%% | s=%.2f | n=%d",
                 gender, val_season, brier, ll, acc * 100, s_cal, len(labels))

    if not results:
        return {"results": [], "overall_brier": 1.0, "total_games": 0}

    total = sum(r["n"] for r in results)
    overall_brier = sum(r["brier"] * r["n"] for r in results) / total
    overall_ll = sum(r["ll"] * r["n"] for r in results) / total

    log.info("  %s v3.5 OVERALL: Brier=%.4f | LL=%.4f | games=%d",
             gender, overall_brier, overall_ll, total)

    return {
        "results": results,
        "overall_brier": overall_brier,
        "overall_ll": overall_ll,
        "total_games": total,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Blending with v3.0.3 (Pooled LOOCV α)
# ═══════════════════════════════════════════════════════════════════════════════

def match_predictions(v30_results, v35_results):
    """Match game-level predictions by game_id."""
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
    return matched


def logit_blend(p1, p2, alpha):
    l1 = logit(np.clip(p1, 0.001, 0.999))
    l2 = logit(np.clip(p2, 0.001, 0.999))
    return expit(alpha * l1 + (1 - alpha) * l2)


def _fit_alpha(p30_arr, p35_arr, labels):
    """Grid-search α minimising Brier on given data."""
    best_a, best_b = 1.0, 1e9
    for a in np.arange(0.0, 1.01, 0.02):
        bp = logit_blend(p30_arr, p35_arr, a)
        b = np.mean((bp - labels) ** 2)
        if b < best_b:
            best_b = b
            best_a = a
    return best_a


def evaluate_blend_pooled(matched, gender):
    """LOOCV α: for each eval season, fit α on ALL other seasons."""
    seasons = sorted(set(m[0] for m in matched))
    season_results = []

    for val_s in seasons:
        other = [m for m in matched if m[0] != val_s]

        if len(other) < 60:
            alpha = 0.90 if gender == "M" else 0.95
            tag = "fallback"
        else:
            p30_o = np.array([m[1] for m in other])
            p35_o = np.array([m[2] for m in other])
            lab_o = np.array([m[3] for m in other])
            alpha = _fit_alpha(p30_o, p35_o, lab_o)
            tag = f"a={alpha:.2f}"

        val_games = [m for m in matched if m[0] == val_s]
        if not val_games:
            continue

        p30 = np.array([m[1] for m in val_games])
        p35 = np.array([m[2] for m in val_games])
        lab = np.array([m[3] for m in val_games])

        bp = logit_blend(p30, p35, alpha)
        bp = np.clip(bp, CLIP_LO, CLIP_HI)

        brier_blend = np.mean((bp - lab) ** 2)
        brier_v30 = np.mean((p30 - lab) ** 2)
        brier_v35 = np.mean((p35 - lab) ** 2)
        ll_blend = _manual_log_loss(lab, bp)

        season_results.append({
            "season": val_s, "blend_brier": brier_blend,
            "v30_brier": brier_v30, "v35_brier": brier_v35,
            "ll": ll_blend, "alpha": alpha, "n": len(val_games),
            "tag": tag,
        })

        log.info("  %s %d: blend=%.4f | v30=%.4f | v35=%.4f | LL=%.4f | "
                 "%s | n=%d",
                 gender, val_s, brier_blend, brier_v30, brier_v35,
                 ll_blend, tag, len(val_games))

    return season_results


def measure_diversity(matched):
    p30 = np.array([m[1] for m in matched])
    p35 = np.array([m[2] for m in matched])
    l30 = logit(np.clip(p30, 0.001, 0.999))
    l35 = logit(np.clip(p35, 0.001, 0.999))
    return np.corrcoef(l30, l35)[0, 1]


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    import v3_strength_first as v30

    log.info("Loading data...")
    data = load_data()
    v30_data = v30.load_data()
    log.info("Data loaded.")

    combined_blend_sum, combined_v30_sum, combined_games = 0.0, 0.0, 0

    for gender in ["M", "W"]:
        log.info("=" * 60)
        log.info("[%s] Running v3.0.3...", gender)
        v30_results = v30.evaluate_expanding_window(v30_data, gender)
        log.info("[%s] v3.0.3 done.", gender)

        log.info("[%s] Running v3.5 (GNN margin + topo)...", gender)
        v35_results = evaluate_v35(data, gender)
        log.info("[%s] v3.5 done.", gender)

        # Match and blend
        log.info("[%s] Running pooled LOOCV blend...", gender)
        matched = match_predictions(v30_results, v35_results)
        log.info("  Matched %d games across %d seasons",
                 len(matched), len(set(m[0] for m in matched)))

        if matched:
            corr = measure_diversity(matched)
            log.info("  Logit correlation v30 vs v35: %.4f", corr)

            # Global α for deployment reference
            all_p30 = np.array([m[1] for m in matched])
            all_p35 = np.array([m[2] for m in matched])
            all_lab = np.array([m[3] for m in matched])
            global_alpha = _fit_alpha(all_p30, all_p35, all_lab)
            log.info("  %s global alpha (deploy): %.3f", gender, global_alpha)

            season_results = evaluate_blend_pooled(matched, gender)

            if season_results:
                total = sum(r["n"] for r in season_results)
                blend_brier = sum(r["blend_brier"] * r["n"]
                                  for r in season_results) / total
                v30_brier = sum(r["v30_brier"] * r["n"]
                                for r in season_results) / total
                v35_brier = sum(r["v35_brier"] * r["n"]
                                for r in season_results) / total
                blend_ll = sum(r["ll"] * r["n"]
                               for r in season_results) / total

                log.info("  %s OVERALL: blend=%.4f | v30=%.4f | v35=%.4f | "
                         "LL=%.4f | games=%d",
                         gender, blend_brier, v30_brier, v35_brier,
                         blend_ll, total)

                combined_games += total
                combined_blend_sum += blend_brier * total
                combined_v30_sum += v30_brier * total

                # v2 window (2022-2025)
                v2_sr = [r for r in season_results
                         if 2022 <= r["season"] <= 2025]
                if v2_sr:
                    v2_n = sum(r["n"] for r in v2_sr)
                    v2_blend = sum(r["blend_brier"] * r["n"]
                                   for r in v2_sr) / v2_n
                    v2_v30 = sum(r["v30_brier"] * r["n"]
                                  for r in v2_sr) / v2_n
                    log.info("  %s v2 window: blend=%.4f v30=%.4f (n=%d)",
                             gender, v2_blend, v2_v30, v2_n)

                avg_alpha = np.mean([r["alpha"] for r in season_results])
                log.info("  %s avg LOOCV alpha: %.3f", gender, avg_alpha)

        log.info("[%s] Done.", gender)

    # ── Combined summary ──────────────────────────────────────────────
    log.info("")
    log.info("=" * 60)
    log.info("       v3.5 GNN MARGIN+TOPO BLEND RESULTS")
    log.info("=" * 60)
    if combined_games > 0:
        combined_blend = combined_blend_sum / combined_games
        combined_v30 = combined_v30_sum / combined_games
        log.info("  Combined blend Brier: %.4f  (v3.0.3: %.4f)  delta: %+.4f",
                 combined_blend, combined_v30, combined_blend - combined_v30)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
