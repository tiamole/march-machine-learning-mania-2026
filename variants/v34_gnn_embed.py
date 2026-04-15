"""
v3.4 — GNN Embedding System for March Machine Learning Mania 2026
==================================================================
Genuinely orthogonal to v3.0.3: learns team representations from
the season game-graph topology using GINE convolutions.

Key design (avoids prior failure modes):
  1. NO node features (all ones) — prevents recoding same info as v3.0.3
  2. Minimal edge features: clipped margin, neutral, home, day_scaled
  3. Trained on regular-season EDGE PREDICTION (thousands of labels)
  4. Frozen embeddings + ridge logistic on embedding diff for tournament
  5. Logit alpha-blend with v3.0.3 (1 param per gender)

Usage:
  py v34_gnn_embed.py --eval-only
"""

import argparse
import logging
import math
import sys
import types
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore", category=FutureWarning)

# ─── torch._dynamo workaround ────────────────────────────────────────────────
# Python 3.10 + OneDrive paths can break torch._dynamo imports.
# Pre-install a comprehensive stub with all attributes PyTorch 2.10 expects.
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
MEN_START_SEASON = 2003  # Need graph data -> Massey starts 2003
WOMEN_START_SEASON = 2010  # Women need 2 prior seasons min

SEEDS = [7, 42, 314]  # Multi-seed for stability
LATE_DAY_CUTOFF = 100  # Edges with DayNum >= this are validation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("v34")


# ═══════════════════════════════════════════════════════════════════════════════
# Data Loading (mirrors v3_strength_first)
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
# Graph Construction (information-minimal)
# ═══════════════════════════════════════════════════════════════════════════════

EDGE_FEAT_DIM = 4  # margin_norm, neutral, home, day_scaled
NODE_FEAT_DIM = 1   # all-ones (no engineered features)
MARGIN_CLIP = 25.0


def build_season_graph(reg_compact, season, max_day=154):
    """Build a minimal directed game graph for one season.

    Nodes: teams (feature = [1.0])
    Edges: directed games with [margin_norm, neutral, home, day_scaled]

    Returns (Data, team_to_idx, idx_to_team) or (None, {}, {}) if empty.
    Also returns edge labels for training (1.0 for winner->loser, 0.0 for loser->winner).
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

    edge_src, edge_dst = [], []
    edge_feats = []
    edge_labels = []  # 1.0 = this direction won, 0.0 = this direction lost
    edge_days = []

    for _, g in sg.iterrows():
        w_id, l_id = int(g["WTeamID"]), int(g["LTeamID"])
        margin = float(g["WScore"] - g["LScore"])
        margin_norm = np.clip(margin, -MARGIN_CLIP, MARGIN_CLIP) / MARGIN_CLIP
        wloc = g.get("WLoc", "N")
        day_scaled = float(g["DayNum"]) / 154.0

        w_idx, l_idx = team_to_idx[w_id], team_to_idx[l_id]

        # Winner -> Loser edge
        edge_src.append(w_idx)
        edge_dst.append(l_idx)
        edge_feats.append([margin_norm, 1.0 if wloc == "N" else 0.0,
                           1.0 if wloc == "H" else 0.0, day_scaled])
        edge_labels.append(1.0)  # Winner direction
        edge_days.append(float(g["DayNum"]))

        # Loser -> Winner edge
        edge_src.append(l_idx)
        edge_dst.append(w_idx)
        edge_feats.append([-margin_norm, 1.0 if wloc == "N" else 0.0,
                           1.0 if wloc == "A" else 0.0, day_scaled])
        edge_labels.append(0.0)  # Loser direction
        edge_days.append(float(g["DayNum"]))

    x = torch.ones((n_nodes, NODE_FEAT_DIM), dtype=torch.float32)
    edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    edge_attr = torch.tensor(edge_feats, dtype=torch.float32)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    return data, team_to_idx, idx_to_team, np.array(edge_labels), np.array(edge_days)


# ═══════════════════════════════════════════════════════════════════════════════
# GINE Embedding Network
# ═══════════════════════════════════════════════════════════════════════════════

class GINEEmbedder(nn.Module):
    """2-layer GINE for learning team embeddings from the game graph.

    No matchup head — just produces node embeddings.
    Edge prediction head is a simple dot-product + MLP on edge endpoints.
    """

    def __init__(self, hidden_dim=64, n_layers=2, dropout=0.15):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.dropout = dropout

        # Node projection (1-dim -> hidden)
        self.node_proj = nn.Sequential(
            nn.Linear(NODE_FEAT_DIM, hidden_dim),
            nn.ReLU(),
        )

        # GINE convolution layers
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(n_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINEConv(nn=mlp, edge_dim=EDGE_FEAT_DIM, train_eps=True))
            self.norms.append(nn.LayerNorm(hidden_dim))

        # Edge prediction head: predicts P(src beats dst) from edge endpoints
        self.edge_head = nn.Sequential(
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
        """Produce node embeddings from graph."""
        x = self.node_proj(data.x)
        for conv, norm in zip(self.convs, self.norms):
            x_new = conv(x, data.edge_index, data.edge_attr)
            x_new = norm(x_new)
            x_new = F.relu(x_new)
            x_new = F.dropout(x_new, p=self.dropout, training=self.training)
            x = x + x_new  # Residual
        return x

    def predict_edges(self, node_emb, edge_index):
        """Predict win probability for each directed edge."""
        src_emb = node_emb[edge_index[0]]
        dst_emb = node_emb[edge_index[1]]
        cat = torch.cat([src_emb, dst_emb], dim=-1)
        logits = self.edge_head(cat).squeeze(-1)
        return logits


# ═══════════════════════════════════════════════════════════════════════════════
# Training: Edge Prediction on Regular Season
# ═══════════════════════════════════════════════════════════════════════════════

def train_gnn_embedder(data_obj, edge_labels, edge_days, seed=42,
                       hidden_dim=64, n_layers=2, dropout=0.15,
                       lr=1e-3, weight_decay=1e-4, epochs=50, patience=15):
    """Train GINE on regular-season edge prediction.

    Split: edges with DayNum < LATE_DAY_CUTOFF = train,
           edges with DayNum >= LATE_DAY_CUTOFF = val.

    Returns trained model (eval mode).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cpu")  # CPU is fine for ~350 nodes
    data_obj = data_obj.to(device)

    # Split edges into train/val by day
    train_mask = edge_days < LATE_DAY_CUTOFF
    val_mask = edge_days >= LATE_DAY_CUTOFF

    if train_mask.sum() < 20 or val_mask.sum() < 10:
        # Not enough data for split — use all for training
        train_mask = np.ones(len(edge_days), dtype=bool)
        val_mask = train_mask.copy()

    train_labels = torch.tensor(edge_labels[train_mask], dtype=torch.float32, device=device)
    val_labels = torch.tensor(edge_labels[val_mask], dtype=torch.float32, device=device)

    # Edge indices for train/val subsets
    full_ei = data_obj.edge_index
    train_edge_idx = torch.arange(len(edge_labels), device=device)[torch.tensor(train_mask)]
    val_edge_idx = torch.arange(len(edge_labels), device=device)[torch.tensor(val_mask)]

    model = GINEEmbedder(hidden_dim=hidden_dim, n_layers=n_layers, dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    best_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        node_emb = model.encode(data_obj)
        logits_all = model.predict_edges(node_emb, full_ei)

        loss = criterion(logits_all[train_edge_idx], train_labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        # Validate
        model.eval()
        with torch.no_grad():
            node_emb_v = model.encode(data_obj)
            logits_v = model.predict_edges(node_emb_v, full_ei)
            val_loss = criterion(logits_v[val_edge_idx], val_labels).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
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
# Frozen Embeddings -> Tournament Features
# ═══════════════════════════════════════════════════════════════════════════════

def extract_embeddings(model, data_obj, team_to_idx):
    """Extract frozen embeddings: {team_id: np.ndarray(hidden_dim,)}."""
    model.eval()
    with torch.no_grad():
        node_emb = model.encode(data_obj.to(torch.device("cpu")))
    emb_np = node_emb.cpu().numpy()
    return {tid: emb_np[idx] for tid, idx in team_to_idx.items()}


def build_tournament_features(tourney_df, embeddings, seed_lookup, hidden_dim):
    """Build tournament matchup features from frozen embeddings.

    Features: [h_A - h_B (64), h_A * h_B (64), seed_diff (1)] = 129 dims
    """
    X, y, meta = [], [], []
    for _, g in tourney_df.iterrows():
        season = int(g["Season"])
        w, l = int(g["WTeamID"]), int(g["LTeamID"])
        team_a, team_b = min(w, l), max(w, l)

        if team_a not in embeddings or team_b not in embeddings:
            continue

        h_a = embeddings[team_a]
        h_b = embeddings[team_b]

        diff = h_a - h_b
        hadamard = h_a * h_b
        seed_a = seed_lookup.get((season, team_a), 8)
        seed_b = seed_lookup.get((season, team_b), 8)
        seed_diff = seed_a - seed_b

        feat = np.concatenate([diff, hadamard, [seed_diff / 16.0]])
        X.append(feat)
        y.append(1.0 if w == team_a else 0.0)
        meta.append((season, team_a, team_b))

    if not X:
        return np.array([]).reshape(0, hidden_dim * 2 + 1), np.array([]), []
    return np.array(X), np.array(y), meta


# ═══════════════════════════════════════════════════════════════════════════════
# Tournament Prediction: Ridge Logistic on Embeddings
# ═══════════════════════════════════════════════════════════════════════════════

def _manual_log_loss(y_true, y_pred):
    p = np.clip(y_pred, 1e-15, 1 - 1e-15)
    return -np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))


def fit_temperature(probs, labels, seasons):
    """Fit temperature via leave-one-season-out CV."""
    unique_s = sorted(set(seasons))
    if len(unique_s) < 2:
        return 1.0

    def neg_ll(T):
        total = 0.0
        n = 0
        for s in unique_s:
            mask = np.array(seasons) == s
            if mask.sum() == 0:
                continue
            train_mask = ~mask
            if train_mask.sum() == 0:
                continue
            # Apply temperature to held-out fold
            p_fold = expit(logit(np.clip(probs[mask], 0.001, 0.999)) / max(T, 0.1))
            total += _manual_log_loss(labels[mask], p_fold) * mask.sum()
            n += mask.sum()
        return total / max(n, 1)

    from scipy.optimize import minimize_scalar
    res = minimize_scalar(neg_ll, bounds=(0.5, 2.5), method="bounded")
    return res.x if res.success else 1.0


def fit_temperature_on_logits(raw_logits, labels):
    """Fit temperature T minimizing log-loss of sigmoid(logits / T)."""
    from scipy.optimize import minimize_scalar

    def neg_ll(T):
        probs = expit(raw_logits / max(T, 0.1))
        return _manual_log_loss(labels, probs)

    res = minimize_scalar(neg_ll, bounds=(0.3, 3.0), method="bounded")
    return res.x if res.success else 1.0


def predict_tournament_direct(model, graph_data, t2i, tourney_df):
    """Predict tournament outcomes directly via GNN edge prediction head.

    Uses antisymmetric averaging: logit = (f(h_A,h_B) - f(h_B,h_A)) / 2
    This enforces P(A beats B) + P(B beats A) = 1.
    """
    model.eval()
    with torch.no_grad():
        node_emb = model.encode(graph_data)

    logits, labels, game_ids = [], [], []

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
            logit_ab = model.edge_head(cat_ab).item()
            logit_ba = model.edge_head(cat_ba).item()

        # Antisymmetric average ensures consistency
        logit = (logit_ab - logit_ba) / 2.0

        logits.append(logit)
        labels.append(1.0 if w == team_a else 0.0)
        game_ids.append((int(g["Season"]), team_a, team_b))

    return np.array(logits), np.array(labels), game_ids


# ═══════════════════════════════════════════════════════════════════════════════
# Core Evaluation: v3.4 GNN per gender (direct edge prediction)
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_v34(data, gender, seeds=SEEDS):
    """Expanding-window evaluation for v3.4 GNN direct edge prediction.

    Phase 1: For each season with tournament data, train GNN(s) and predict
             tournament matchups directly via edge prediction head.
    Phase 2: Expanding-window temperature calibration across eval seasons.

    This avoids the cross-season embedding misalignment problem of the
    embedding + ridge logistic approach.
    """
    prefix = "m" if gender == "M" else "w"
    reg_compact = data[f"{prefix}_reg"]
    tourney_compact = data[f"{prefix}_tourney"]
    seeds_df = data[f"{prefix}_seeds"]

    if reg_compact is None or tourney_compact is None:
        return {"results": [], "overall_brier": 1.0, "overall_ll": 1.0}

    seed_lookup = build_seed_lookup(seeds_df)
    tourney_seasons = sorted(tourney_compact["Season"].unique())
    eval_seasons = [s for s in tourney_seasons if s >= EVAL_START_SEASON and s != 2020]

    hidden_dim = 64

    log.info("  %s v3.4 eval: %d eval seasons (%d-%d)", gender,
             len(eval_seasons), min(eval_seasons), max(eval_seasons))

    # ── Phase 1: Train GNN + predict for each season ─────────────────────
    season_predictions = {}  # season -> {logits, labels, game_ids}
    n_total_seasons = len([s for s in tourney_seasons if s != 2020])
    n_done = 0

    for season in tourney_seasons:
        if season == 2020:
            continue
        graph_data, t2i, i2t, elabels, edays = build_season_graph(
            reg_compact, season)
        if graph_data is None:
            continue

        # Multi-seed for eval seasons, single seed for prior-only seasons
        s_seeds = seeds if season in eval_seasons else [42]

        all_logits = []
        for sd in s_seeds:
            model = train_gnn_embedder(
                graph_data.clone(), elabels, edays, seed=sd,
                hidden_dim=hidden_dim, n_layers=2, dropout=0.15,
                lr=1e-3, weight_decay=1e-4, epochs=50, patience=15,
            )
            logits_s, labels_s, gids_s = predict_tournament_direct(
                model, graph_data, t2i,
                tourney_compact[tourney_compact["Season"] == season])
            all_logits.append(logits_s)
            del model

        if not all_logits or len(all_logits[0]) == 0:
            continue

        # Average logits across seeds
        avg_logits = np.mean(all_logits, axis=0)
        season_predictions[season] = {
            "logits": avg_logits,
            "labels": labels_s,
            "game_ids": gids_s,
        }
        n_done += 1
        if n_done % 10 == 0:
            log.info("    Phase 1: %d/%d seasons done", n_done, n_total_seasons)

    log.info("    Phase 1 complete: %d seasons with predictions", len(season_predictions))

    # ── Phase 2: Expanding-window temperature calibration ────────────────
    results = []

    for val_season in eval_seasons:
        if val_season not in season_predictions:
            continue

        # Gather prior seasons for temperature calibration
        prior_logits, prior_labels = [], []
        for s in sorted(season_predictions.keys()):
            if s >= val_season:
                break
            prior_logits.extend(season_predictions[s]["logits"].tolist())
            prior_labels.extend(season_predictions[s]["labels"].tolist())

        if len(prior_logits) < 30:
            T = 1.0
        else:
            T = fit_temperature_on_logits(
                np.array(prior_logits), np.array(prior_labels))

        raw_logits = season_predictions[val_season]["logits"]
        cal_probs = expit(raw_logits / max(T, 0.1))
        cal_probs = np.clip(cal_probs, CLIP_LO, CLIP_HI)

        labels = season_predictions[val_season]["labels"]
        game_ids = season_predictions[val_season]["game_ids"]
        brier = np.mean((cal_probs - labels) ** 2)
        ll = _manual_log_loss(labels, cal_probs)
        acc = np.mean((cal_probs > 0.5) == labels)

        results.append({
            "season": val_season,
            "preds": cal_probs,
            "labels": labels,
            "game_ids": game_ids,
            "n": len(labels),
            "brier": brier,
            "ll": ll,
            "acc": acc,
            "temperature": T,
        })

        log.info("  %s %d: Brier=%.4f | LL=%.4f | Acc=%.1f%% | T=%.3f | n=%d",
                 gender, val_season, brier, ll, acc * 100, T, len(labels))

    if not results:
        return {"results": [], "overall_brier": 1.0, "overall_ll": 1.0, "total_games": 0}

    total = sum(r["n"] for r in results)
    overall_brier = sum(r["brier"] * r["n"] for r in results) / total
    overall_ll = sum(r["ll"] * r["n"] for r in results) / total

    log.info("  %s v3.4 OVERALL: Brier=%.4f | LL=%.4f | games=%d",
             gender, overall_brier, overall_ll, total)

    return {
        "results": results,
        "overall_brier": overall_brier,
        "overall_ll": overall_ll,
        "total_games": total,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Blending with v3.0.3 (logit alpha)
# ═══════════════════════════════════════════════════════════════════════════════

def match_predictions(v30_results, v34_results):
    """Match game-level predictions between v3.0.3 and v3.4 by game_id."""
    v30_map = {}
    for sr in v30_results["season_results"]:
        for i, gid in enumerate(sr["game_ids"]):
            v30_map[gid] = (sr["preds"][i], sr["labels"][i], sr["season"])

    matched = []
    for sr in v34_results["results"]:
        for i, gid in enumerate(sr["game_ids"]):
            if gid in v30_map:
                p30, lab, season = v30_map[gid]
                p34 = sr["preds"][i]
                matched.append((season, p30, p34, lab, gid))
    return matched


def logit_blend(p1, p2, alpha):
    """Blend: sigma(alpha * logit(p1) + (1-alpha) * logit(p2))."""
    l1 = logit(np.clip(p1, 0.001, 0.999))
    l2 = logit(np.clip(p2, 0.001, 0.999))
    return expit(alpha * l1 + (1 - alpha) * l2)


def fit_alpha(p30_arr, p34_arr, labels):
    """Grid search alpha minimizing Brier."""
    best_a, best_b = 1.0, 1e9
    for a in np.arange(0.0, 1.01, 0.02):
        bp = logit_blend(p30_arr, p34_arr, a)
        b = np.mean((bp - labels) ** 2)
        if b < best_b:
            best_b = b
            best_a = a
    return best_a


def evaluate_blend(matched, gender):
    """Expanding-window blend evaluation."""
    seasons = sorted(set(m[0] for m in matched))
    MIN_HISTORY = 3
    season_results = []

    for si, val_s in enumerate(seasons):
        prior = [m for m in matched if m[0] < val_s]

        if len(prior) < MIN_HISTORY * 30:
            alpha = 0.50  # Fallback
            tag = "fallback"
        else:
            p30_prior = np.array([m[1] for m in prior])
            p34_prior = np.array([m[2] for m in prior])
            lab_prior = np.array([m[3] for m in prior])
            alpha = fit_alpha(p30_prior, p34_prior, lab_prior)
            tag = f"a={alpha:.2f}"

        val_games = [m for m in matched if m[0] == val_s]
        if not val_games:
            continue

        p30 = np.array([m[1] for m in val_games])
        p34 = np.array([m[2] for m in val_games])
        lab = np.array([m[3] for m in val_games])

        bp = logit_blend(p30, p34, alpha)
        bp = np.clip(bp, CLIP_LO, CLIP_HI)

        brier_blend = np.mean((bp - lab) ** 2)
        brier_v30 = np.mean((p30 - lab) ** 2)
        brier_v34 = np.mean((p34 - lab) ** 2)
        ll_blend = _manual_log_loss(lab, bp)

        season_results.append({
            "season": val_s, "blend_brier": brier_blend,
            "v30_brier": brier_v30, "v34_brier": brier_v34,
            "ll": ll_blend, "alpha": alpha, "n": len(val_games),
            "tag": tag,
        })

        log.info("  %s %d: blend=%.4f | v30=%.4f | v34=%.4f | LL=%.4f | %s | n=%d",
                 gender, val_s, brier_blend, brier_v30, brier_v34, ll_blend,
                 tag, len(val_games))

    return season_results


# ═══════════════════════════════════════════════════════════════════════════════
# Diversity Measurement
# ═══════════════════════════════════════════════════════════════════════════════

def measure_diversity(matched):
    """Compute correlation between logit(p_v30) and logit(p_v34)."""
    p30 = np.array([m[1] for m in matched])
    p34 = np.array([m[2] for m in matched])
    l30 = logit(np.clip(p30, 0.001, 0.999))
    l34 = logit(np.clip(p34, 0.001, 0.999))
    corr = np.corrcoef(l30, l34)[0, 1]
    return corr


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
    # v30 needs its own data load (includes detailed results, massey)
    v30_data = v30.load_data()
    log.info("Data loaded.")

    for gender in ["M", "W"]:
        log.info("=" * 60)
        log.info("[%s] Running v3.0.3...", gender)
        v30_results = v30.evaluate_expanding_window(v30_data, gender)
        log.info("[%s] v3.0.3 done.", gender)

        log.info("[%s] Running v3.4 (GNN embeddings)...", gender)
        v34_results = evaluate_v34(data, gender)
        log.info("[%s] v3.4 done.", gender)

        # Match and blend
        log.info("[%s] Running logit blend...", gender)
        matched = match_predictions(v30_results, v34_results)
        log.info("  Matched %d games across %d seasons",
                 len(matched), len(set(m[0] for m in matched)))

        if matched:
            # Diversity
            corr = measure_diversity(matched)
            log.info("  Logit correlation v30 vs v34: %.4f", corr)

            season_results = evaluate_blend(matched, gender)

            if season_results:
                total = sum(r["n"] for r in season_results)
                blend_brier = sum(r["blend_brier"] * r["n"]
                                  for r in season_results) / total
                v30_brier = sum(r["v30_brier"] * r["n"]
                                for r in season_results) / total
                v34_brier = sum(r["v34_brier"] * r["n"]
                                for r in season_results) / total
                blend_ll = sum(r["ll"] * r["n"] for r in season_results) / total

                log.info("  %s OVERALL: blend=%.4f | v30=%.4f | v34=%.4f | LL=%.4f | games=%d",
                         gender, blend_brier, v30_brier, v34_brier, blend_ll, total)

                # v2 window (2022-2025)
                v2_sr = [r for r in season_results if 2022 <= r["season"] <= 2025]
                if v2_sr:
                    v2_n = sum(r["n"] for r in v2_sr)
                    v2_blend = sum(r["blend_brier"] * r["n"] for r in v2_sr) / v2_n
                    v2_v30 = sum(r["v30_brier"] * r["n"] for r in v2_sr) / v2_n
                    log.info("  %s v2 window: blend=%.4f v30=%.4f (n=%d)",
                             gender, v2_blend, v2_v30, v2_n)

        log.info("[%s] Done.", gender)

    # ── Combined summary ──────────────────────────────────────────────────
    log.info("")
    log.info("=" * 60)
    log.info("       v3.4 GNN EMBEDDING BLEND RESULTS")
    log.info("=" * 60)
    log.info("  (See per-gender output above)")
    log.info("=" * 60)
    log.info("Total time reported above.")


if __name__ == "__main__":
    main()
