"""
GNN Data Engine — PROMETHEUS Framework
========================================
Patent-Pending: Graph Isomorphism Network with Edge Features (GINE)
Data Preparation for NCAA Basketball Tournament Prediction.

Transforms raw game-by-game results into graph representations where:
  - Nodes  = Teams (with season-summary features)
  - Edges  = Games played (with game-level statistics)

This graph structure captures the relational fabric of a basketball season,
enabling the GNN to learn from transitive opponent relationships, conference
connectivity, and strength-of-schedule patterns that sequential models miss.

Author  : Taiwo Feyijimi
Date    : March 2026
License : MIT
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_loader import DataStore
from config import (
    CURRENT_SEASON, MEN_DETAILED_START, WOMEN_DETAILED_START,
    MEN_ID_MIN, MEN_ID_MAX, WOMEN_ID_MIN, WOMEN_ID_MAX,
)

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# PyTorch Geometric Availability
# ═══════════════════════════════════════════════════════════════════════════════
try:
    import torch
    from torch_geometric.data import Data
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False
    logger.warning("torch-geometric not available. GNN pipeline will use fallback.")


# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════
EDGE_FEATURE_DIM = 10     # Features per directed edge (game)

# Per-edge features extracted from each game
EDGE_FEATURES = [
    "margin",              # Score margin (source node perspective, normalized)
    "score",               # Source node's score (normalized)
    "opp_score",           # Target node's score (normalized)
    "home",                # 1 if source node was at home
    "efg_pct",             # Source node effective FG%
    "to_rate",             # Source node turnover rate
    "orb_pct",             # Source node offensive rebound %
    "ft_rate",             # Source node free throw rate
    "opp_efg_pct",         # Target node effective FG%
    "day_frac",            # Game day as fraction of season [0, 1]
]


# ═══════════════════════════════════════════════════════════════════════════════
# Season Graph Container
# ═══════════════════════════════════════════════════════════════════════════════

class SeasonGraph:
    """Container for a season's graph representation with ID mappings.

    Attributes
    ----------
    season : int
        Season year.
    data : torch_geometric.data.Data or None
        PyG graph (x, edge_index, edge_attr).
    team_to_idx : dict
        Mapping team_id → node index.
    idx_to_team : dict
        Mapping node index → team_id.
    node_feature_dim : int
        Number of features per node.
    edge_feature_dim : int
        Number of features per edge.
    """

    def __init__(
        self,
        season: int,
        data,
        team_to_idx: Dict[int, int],
        idx_to_team: Dict[int, int],
        node_feature_dim: int,
        edge_feature_dim: int = EDGE_FEATURE_DIM,
    ):
        self.season = season
        self.data = data
        self.team_to_idx = team_to_idx
        self.idx_to_team = idx_to_team
        self.node_feature_dim = node_feature_dim
        self.edge_feature_dim = edge_feature_dim


# ═══════════════════════════════════════════════════════════════════════════════
# Detailed Stats Extraction Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _compute_game_four_factors(
    det_row: pd.Series,
) -> Tuple[float, float, float, float, float, float, float, float]:
    """Compute Four Factors efficiency metrics from a detailed result row.

    Returns
    -------
    w_efg, w_to, w_orb, w_ft, l_efg, l_to, l_orb, l_ft
        Winner and loser game-level efficiency metrics.
    """
    wfga = max(float(det_row["WFGA"]), 1)
    lfga = max(float(det_row["LFGA"]), 1)

    w_efg = (det_row["WFGM"] + 0.5 * det_row["WFGM3"]) / wfga
    l_efg = (det_row["LFGM"] + 0.5 * det_row["LFGM3"]) / lfga

    w_poss = wfga - det_row["WOR"] + det_row["WTO"] + 0.475 * det_row["WFTA"]
    l_poss = lfga - det_row["LOR"] + det_row["LTO"] + 0.475 * det_row["LFTA"]

    w_to = det_row["WTO"] / max(w_poss, 1)
    l_to = det_row["LTO"] / max(l_poss, 1)

    w_orb = det_row["WOR"] / max(det_row["WOR"] + det_row["LDR"], 1)
    l_orb = det_row["LOR"] / max(det_row["LOR"] + det_row["WDR"], 1)

    w_ft = det_row["WFTM"] / max(wfga, 1)
    l_ft = det_row["LFTM"] / max(lfga, 1)

    return w_efg, w_to, w_orb, w_ft, l_efg, l_to, l_orb, l_ft


# ═══════════════════════════════════════════════════════════════════════════════
# Season Graph Construction
# ═══════════════════════════════════════════════════════════════════════════════

def build_season_graphs(
    ds: DataStore,
    team_features: pd.DataFrame,
    gender: str = "M",
    seasons: Optional[List[int]] = None,
) -> Dict[int, SeasonGraph]:
    """Build per-season graph representations for the GINE model.

    Each season becomes a graph where:
      - Nodes = teams that played at least one game (with summary features)
      - Edges = directed game results (with per-game efficiency metrics)

    Multi-edges are allowed (teams may play each other multiple times).

    Parameters
    ----------
    ds : DataStore
        Loaded competition data.
    team_features : pd.DataFrame
        Pre-computed per-team season features (from feature_engine).
    gender : str
        'M' or 'W'.
    seasons : list of int, optional
        Specific seasons to include. If None, all available seasons.

    Returns
    -------
    dict
        Mapping season → SeasonGraph.
    """
    if not PYG_AVAILABLE:
        logger.warning("PyG not available. Returning empty graph dict.")
        return {}

    compact = ds.m_reg_compact if gender == "M" else ds.w_reg_compact
    detailed = ds.m_reg_detailed if gender == "M" else ds.w_reg_detailed

    if compact is None or compact.empty:
        logger.warning("No compact results for %s. Empty graph dict.", gender)
        return {}

    available_seasons = sorted(compact["Season"].unique())
    if seasons:
        available_seasons = [s for s in available_seasons if s in seasons]

    # Identify numeric feature columns from team_features
    key_cols = {"Season", "TeamID", "Games", "Wins", "Losses",
                "DetailGames", "IsPlayIn", "NumRankingSystems"}
    feature_cols = [
        c for c in team_features.columns
        if c not in key_cols
        and team_features[c].dtype in [np.float64, np.int64, float, int]
    ]
    node_feat_dim = len(feature_cols)

    # Pre-index detailed stats for fast lookup: (Season, DayNum, WTeamID, LTeamID) → row
    detailed_index = {}
    if detailed is not None and not detailed.empty:
        for _, dr in detailed.iterrows():
            key = (int(dr["Season"]), int(dr["DayNum"]),
                   int(dr["WTeamID"]), int(dr["LTeamID"]))
            detailed_index[key] = dr

    graphs = {}

    for season in available_seasons:
        season_compact = compact[compact["Season"] == season]
        season_tf = team_features[team_features["Season"] == season]

        if season_compact.empty:
            continue

        # ─── Identify all teams ──────────────────────────────────────
        team_ids = sorted(set(
            season_compact["WTeamID"].unique().tolist() +
            season_compact["LTeamID"].unique().tolist()
        ))

        if len(team_ids) < 2:
            continue

        team_to_idx = {int(tid): i for i, tid in enumerate(team_ids)}
        idx_to_team = {i: int(tid) for tid, i in team_to_idx.items()}
        n_nodes = len(team_ids)

        # ─── Node features ────────────────────────────────────────────
        node_feats = np.zeros((n_nodes, node_feat_dim), dtype=np.float32)
        tf_lookup = {}
        for _, row in season_tf.iterrows():
            tf_lookup[int(row["TeamID"])] = row[feature_cols].values.astype(np.float32)

        for tid, idx in team_to_idx.items():
            if tid in tf_lookup:
                node_feats[idx] = tf_lookup[tid]

        # Z-score normalization per feature across all nodes in this season
        feat_mean = node_feats.mean(axis=0, keepdims=True)
        feat_std = node_feats.std(axis=0, keepdims=True) + 1e-8
        node_feats = (node_feats - feat_mean) / feat_std

        # Replace any NaN/inf from normalization
        np.nan_to_num(node_feats, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        # ─── Edge construction ────────────────────────────────────────
        edge_src, edge_dst = [], []
        edge_feats_list = []

        for _, game in season_compact.iterrows():
            w_id = int(game["WTeamID"])
            l_id = int(game["LTeamID"])
            w_score = float(game["WScore"])
            l_score = float(game["LScore"])
            day_num = float(game["DayNum"])
            wloc = game.get("WLoc", "N")

            margin = w_score - l_score
            day_frac = day_num / 154.0  # 154 = championship day

            # Home indicators
            w_home = 1.0 if wloc == "H" else 0.0
            l_home = 1.0 if wloc == "A" else 0.0

            # Four Factors from detailed data (default to neutral values)
            efg_w, to_w, orb_w, ft_w = 0.5, 0.15, 0.30, 0.30
            efg_l, to_l, orb_l, ft_l = 0.5, 0.15, 0.30, 0.30

            det_key = (int(game["Season"]), int(game["DayNum"]),
                       int(game["WTeamID"]), int(game["LTeamID"]))
            if det_key in detailed_index:
                dr = detailed_index[det_key]
                efg_w, to_w, orb_w, ft_w, efg_l, to_l, orb_l, ft_l = (
                    _compute_game_four_factors(dr)
                )

            w_idx = team_to_idx[w_id]
            l_idx = team_to_idx[l_id]

            # Winner → Loser edge (from winner's perspective)
            edge_src.append(w_idx)
            edge_dst.append(l_idx)
            edge_feats_list.append([
                margin / 40.0,          # Normalized margin
                w_score / 100.0,        # Normalized score
                l_score / 100.0,        # Normalized opponent score
                w_home,                 # Home indicator
                float(efg_w),           # eFG%
                float(to_w),            # TO rate
                float(orb_w),           # ORB%
                float(ft_w),            # FT rate
                float(efg_l),           # Opponent eFG%
                day_frac,               # Day fraction
            ])

            # Loser → Winner edge (from loser's perspective)
            edge_src.append(l_idx)
            edge_dst.append(w_idx)
            edge_feats_list.append([
                -margin / 40.0,         # Negative margin (they lost)
                l_score / 100.0,        # Their score
                w_score / 100.0,        # Opponent's score
                l_home,                 # Their home indicator
                float(efg_l),           # Their eFG%
                float(to_l),            # Their TO rate
                float(orb_l),           # Their ORB%
                float(ft_l),            # Their FT rate
                float(efg_w),           # Opponent eFG%
                day_frac,               # Day fraction
            ])

        if not edge_src:
            continue

        # Build PyG Data object
        edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
        edge_attr = torch.tensor(edge_feats_list, dtype=torch.float32)
        x = torch.tensor(node_feats, dtype=torch.float32)

        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

        graphs[season] = SeasonGraph(
            season=season,
            data=data,
            team_to_idx=team_to_idx,
            idx_to_team=idx_to_team,
            node_feature_dim=node_feat_dim,
        )

    if graphs:
        min_nodes = min(len(g.team_to_idx) for g in graphs.values())
        max_nodes = max(len(g.team_to_idx) for g in graphs.values())
        total_edges = sum(g.data.edge_index.size(1) for g in graphs.values())
        logger.info(
            "Built %d season graphs for %s (nodes: %d–%d, total_edges: %d, "
            "node_feat=%d, edge_feat=%d)",
            len(graphs), gender, min_nodes, max_nodes, total_edges,
            node_feat_dim, EDGE_FEATURE_DIM,
        )
    else:
        logger.warning("No season graphs built for %s.", gender)

    return graphs


# ═══════════════════════════════════════════════════════════════════════════════
# Training Data for GNN
# ═══════════════════════════════════════════════════════════════════════════════

def create_gnn_training_data(
    ds: DataStore,
    season_graphs: Dict[int, SeasonGraph],
    gender: str = "M",
    seasons: Optional[List[int]] = None,
) -> Tuple[List, List[int], List[int], np.ndarray, np.ndarray]:
    """Create training data for the GINE model from historical tournaments.

    For each historical tournament game, we reference the season's graph
    and identify the two competing teams by their node indices.

    Parameters
    ----------
    ds : DataStore
        Loaded competition data.
    season_graphs : dict
        From build_season_graphs().
    gender : str
        'M' or 'W'.
    seasons : list of int, optional
        Training seasons.

    Returns
    -------
    graph_refs : list of SeasonGraph
        One per matchup, referencing the season graph.
    team_a_indices : list of int
        Node index for TeamA (lower ID) in the season graph.
    team_b_indices : list of int
        Node index for TeamB (higher ID) in the season graph.
    labels : np.ndarray of shape (N,)
        Binary labels (1 = TeamA won, 0 = TeamB won).
    season_ids : np.ndarray of shape (N,)
        Season for each sample.
    """
    tourney = ds.m_tourney_compact if gender == "M" else ds.w_tourney_compact
    if tourney is None or tourney.empty:
        return [], [], [], np.array([], dtype=np.float32), np.array([], dtype=np.int32)

    if seasons:
        tourney = tourney[tourney["Season"].isin(seasons)]

    graph_refs = []
    team_a_list = []
    team_b_list = []
    labels_list = []
    season_list = []

    for _, row in tourney.iterrows():
        season = int(row["Season"])
        if season not in season_graphs:
            continue

        sg = season_graphs[season]
        winner = int(row["WTeamID"])
        loser = int(row["LTeamID"])

        team_a = min(winner, loser)
        team_b = max(winner, loser)

        # Skip if either team is not in the graph (no regular season data)
        if team_a not in sg.team_to_idx or team_b not in sg.team_to_idx:
            continue

        label = 1.0 if winner == team_a else 0.0

        graph_refs.append(sg)
        team_a_list.append(sg.team_to_idx[team_a])
        team_b_list.append(sg.team_to_idx[team_b])
        labels_list.append(label)
        season_list.append(season)

    labels = np.array(labels_list, dtype=np.float32) if labels_list else np.array([], dtype=np.float32)
    season_ids = np.array(season_list, dtype=np.int32) if season_list else np.array([], dtype=np.int32)

    logger.info("GNN training data for %s: %d matchups across %d seasons",
                gender, len(labels), len(set(season_list)) if season_list else 0)

    return graph_refs, team_a_list, team_b_list, labels, season_ids


# ═══════════════════════════════════════════════════════════════════════════════
# Prediction Data for GNN
# ═══════════════════════════════════════════════════════════════════════════════

def create_gnn_prediction_data(
    season_graphs: Dict[int, SeasonGraph],
    sample_submission: pd.DataFrame,
    season: int = CURRENT_SEASON,
) -> Tuple[Optional[SeasonGraph], List[int], List[int], List[bool], pd.DataFrame]:
    """Create prediction data for the GINE model.

    Parameters
    ----------
    season_graphs : dict
        From build_season_graphs().
    sample_submission : pd.DataFrame
        Kaggle submission template.
    season : int
        Prediction season.

    Returns
    -------
    season_graph : SeasonGraph or None
        Graph for the prediction season.
    team_a_indices : list of int
        Node indices for TeamA (0 if not in graph).
    team_b_indices : list of int
        Node indices for TeamB (0 if not in graph).
    valid_mask : list of bool
        True if both teams are present in the season graph.
    template : pd.DataFrame
        Submission template with [ID, Pred] columns.
    """
    sub = sample_submission.copy()
    parts = sub["ID"].str.split("_", expand=True)
    sub["_season"] = parts[0].astype(int)
    sub["_teamA"] = parts[1].astype(int)
    sub["_teamB"] = parts[2].astype(int)
    sub = sub[sub["_season"] == season].copy()

    template = sub[["ID"]].copy()
    template["Pred"] = 0.5  # Default placeholder

    if season not in season_graphs:
        logger.warning("No graph for season %d. GNN predictions will be 0.5.", season)
        n = len(template)
        return None, [0] * n, [0] * n, [False] * n, template

    sg = season_graphs[season]
    team_a_list = []
    team_b_list = []
    valid_mask = []

    for _, row in sub.iterrows():
        ta = int(row["_teamA"])
        tb = int(row["_teamB"])

        if ta in sg.team_to_idx and tb in sg.team_to_idx:
            team_a_list.append(sg.team_to_idx[ta])
            team_b_list.append(sg.team_to_idx[tb])
            valid_mask.append(True)
        else:
            team_a_list.append(0)
            team_b_list.append(0)
            valid_mask.append(False)

    n_valid = sum(valid_mask)
    logger.info("GNN prediction data: %d matchups (%d with valid graph nodes, %d fallback)",
                len(template), n_valid, len(template) - n_valid)

    return sg, team_a_list, team_b_list, valid_mask, template
