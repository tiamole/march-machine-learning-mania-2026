"""
Neural Network Data Engine — PROMETHEUS Framework
===================================================
Patent-Pending: Temporal Attention Network (TAN) Data Preparation
for NCAA Basketball Tournament Prediction.

Transforms raw game-by-game results into sequential tensor representations
suitable for Transformer-based temporal modeling. Each team's season becomes
a chronologically-ordered sequence of game feature vectors, capturing
momentum, trajectory, and opponent-contextualized performance.

This module bridges the existing DataStore infrastructure with PyTorch
tensor formats, enabling the Neural Network pipeline to consume the same
underlying data as the ML ensemble while extracting fundamentally different
(sequential) patterns.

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
# Constants
# ═══════════════════════════════════════════════════════════════════════════════
MAX_SEQ_LEN = 35          # Max games per team per season to encode
GAME_FEATURE_DIM = 14     # Features per game in the sequence

# Per-game features extracted from detailed results
GAME_FEATURES = [
    "margin",              # Score margin (positive = won)
    "score",               # Own score (normalized)
    "opp_score",           # Opponent score (normalized)
    "won",                 # Binary win indicator
    "home",                # Home game indicator
    "away",                # Away game indicator
    "efg_pct",             # Effective FG% this game
    "to_rate",             # Turnover rate this game
    "orb_pct",             # Offensive rebound rate this game
    "ft_rate",             # Free throw rate this game
    "opp_efg_pct",         # Opponent eFG%
    "opp_to_rate",         # Opponent TO rate
    "day_frac",            # Day number as fraction of season [0,1]
    "opp_strength",        # Opponent's rolling win%
]


# ═══════════════════════════════════════════════════════════════════════════════
# Game Sequence Builder
# ═══════════════════════════════════════════════════════════════════════════════

def _build_detailed_game_log(
    compact: pd.DataFrame,
    detailed: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """Build a team-centric game log with per-game efficiency metrics.

    Each compact result row becomes two rows (winner and loser perspective).
    If detailed data is available, per-game Four Factors are computed.

    Parameters
    ----------
    compact : pd.DataFrame
        Compact results (Season, DayNum, WTeamID, LTeamID, WScore, LScore, WLoc).
    detailed : pd.DataFrame or None
        Detailed results with box score stats.

    Returns
    -------
    pd.DataFrame
        Team-centric game log with per-game features.
    """
    # Winner perspective
    w = compact[["Season", "DayNum", "WTeamID", "LTeamID",
                 "WScore", "LScore", "WLoc"]].copy()
    w.columns = ["Season", "DayNum", "TeamID", "OppID",
                 "Score", "OppScore", "WLoc"]
    w["Won"] = 1
    w["Home"] = (w["WLoc"] == "H").astype(float)
    w["Away"] = (w["WLoc"] == "A").astype(float)

    # Loser perspective
    l = compact[["Season", "DayNum", "WTeamID", "LTeamID",
                 "WScore", "LScore", "WLoc"]].copy()
    l.columns = ["Season", "DayNum", "OppID", "TeamID",
                 "OppScore", "Score", "WLoc"]
    l["Won"] = 0
    loc_map = {"H": 0.0, "A": 1.0, "N": 0.0}
    l["Home"] = l["WLoc"].map({"H": 0.0, "A": 1.0, "N": 0.0}).fillna(0.0)
    l["Away"] = l["WLoc"].map({"H": 1.0, "A": 0.0, "N": 0.0}).fillna(0.0)

    gl = pd.concat([w, l], ignore_index=True)
    gl["Margin"] = gl["Score"] - gl["OppScore"]
    gl = gl.sort_values(["Season", "TeamID", "DayNum"]).reset_index(drop=True)

    # Merge with detailed stats if available
    if detailed is not None and not detailed.empty:
        gl = _merge_detailed_stats(gl, detailed)
    else:
        # Fill with neutral values when no box scores available
        for col in ["eFGPct", "TORate", "ORBPct", "FTRate",
                     "OppeFGPct", "OppTORate"]:
            gl[col] = 0.5

    # Compute opponent rolling win percentage (proxy for opponent strength)
    gl = _add_opponent_strength(gl)

    # Normalize DayNum to [0, 1] fraction of season
    gl["DayFrac"] = gl["DayNum"] / 154.0  # 154 = championship day

    return gl


def _merge_detailed_stats(
    gl: pd.DataFrame,
    detailed: pd.DataFrame,
) -> pd.DataFrame:
    """Merge per-game efficiency metrics from detailed results.

    Computes game-level Four Factors for both the team and its opponent.
    """
    # Winner-perspective detailed stats
    det = detailed.copy()

    # Compute per-game metrics for winner
    det["W_eFGPct"] = np.where(
        det["WFGA"] > 0,
        (det["WFGM"] + 0.5 * det["WFGM3"]) / det["WFGA"],
        0.5
    )
    det["W_Poss"] = det["WFGA"] - det["WOR"] + det["WTO"] + 0.475 * det["WFTA"]
    det["W_TORate"] = np.where(det["W_Poss"] > 0, det["WTO"] / det["W_Poss"], 0.0)
    det["W_ORBPct"] = np.where(
        (det["WOR"] + det["LDR"]) > 0,
        det["WOR"] / (det["WOR"] + det["LDR"]),
        0.0
    )
    det["W_FTRate"] = np.where(det["WFGA"] > 0, det["WFTM"] / det["WFGA"], 0.0)

    # Same for loser
    det["L_eFGPct"] = np.where(
        det["LFGA"] > 0,
        (det["LFGM"] + 0.5 * det["LFGM3"]) / det["LFGA"],
        0.5
    )
    det["L_Poss"] = det["LFGA"] - det["LOR"] + det["LTO"] + 0.475 * det["LFTA"]
    det["L_TORate"] = np.where(det["L_Poss"] > 0, det["LTO"] / det["L_Poss"], 0.0)
    det["L_ORBPct"] = np.where(
        (det["LOR"] + det["WDR"]) > 0,
        det["LOR"] / (det["LOR"] + det["WDR"]),
        0.0
    )
    det["L_FTRate"] = np.where(det["LFGA"] > 0, det["LFTM"] / det["LFGA"], 0.0)

    # Join winner stats to winner rows
    w_stats = det[["Season", "DayNum", "WTeamID",
                   "W_eFGPct", "W_TORate", "W_ORBPct", "W_FTRate",
                   "L_eFGPct", "L_TORate"]].copy()
    w_stats.columns = ["Season", "DayNum", "TeamID",
                       "eFGPct", "TORate", "ORBPct", "FTRate",
                       "OppeFGPct", "OppTORate"]

    # Join loser stats to loser rows
    l_stats = det[["Season", "DayNum", "LTeamID",
                   "L_eFGPct", "L_TORate", "L_ORBPct", "L_FTRate",
                   "W_eFGPct", "W_TORate"]].copy()
    l_stats.columns = ["Season", "DayNum", "TeamID",
                       "eFGPct", "TORate", "ORBPct", "FTRate",
                       "OppeFGPct", "OppTORate"]

    stats = pd.concat([w_stats, l_stats], ignore_index=True)

    # Merge on (Season, DayNum, TeamID) — left join to keep all games
    gl = gl.merge(stats, on=["Season", "DayNum", "TeamID"], how="left")

    # Fill missing detailed stats with neutral values
    for col in ["eFGPct", "TORate", "ORBPct", "FTRate", "OppeFGPct", "OppTORate"]:
        gl[col] = gl[col].fillna(0.5 if "Pct" in col else 0.15)

    return gl


def _add_opponent_strength(gl: pd.DataFrame) -> pd.DataFrame:
    """Add rolling opponent strength (opponent's cumulative win%) to game log."""
    # Compute each team's cumulative win% up to each game
    gl = gl.sort_values(["Season", "TeamID", "DayNum"]).reset_index(drop=True)

    cumulative = gl.groupby(["Season", "TeamID"]).agg(
        total_wins=("Won", "sum"),
        total_games=("Won", "count"),
    ).reset_index()
    cumulative["CumWinPct"] = cumulative["total_wins"] / cumulative["total_games"].clip(1)

    # Map opponent's season win% to each game
    opp_strength = cumulative[["Season", "TeamID", "CumWinPct"]].rename(
        columns={"TeamID": "OppID", "CumWinPct": "OppStrength"}
    )
    gl = gl.merge(opp_strength, on=["Season", "OppID"], how="left")
    gl["OppStrength"] = gl["OppStrength"].fillna(0.5)

    return gl


# ═══════════════════════════════════════════════════════════════════════════════
# Sequence Tensor Construction
# ═══════════════════════════════════════════════════════════════════════════════

def build_game_sequences(
    ds: DataStore,
    gender: str = "M",
    max_seq_len: int = MAX_SEQ_LEN,
    seasons: Optional[List[int]] = None,
) -> Dict[Tuple[int, int], np.ndarray]:
    """Build per-team, per-season game sequences as numpy arrays.

    Each team-season produces a (max_seq_len, GAME_FEATURE_DIM) array
    representing their chronological game trajectory. Shorter seasons
    are zero-padded; longer seasons are truncated to the last max_seq_len games.

    Parameters
    ----------
    ds : DataStore
        Loaded competition data.
    gender : str
        'M' or 'W'.
    max_seq_len : int
        Maximum sequence length (games per season).
    seasons : list of int, optional
        Specific seasons to include.

    Returns
    -------
    dict
        Mapping (season, team_id) → np.ndarray of shape (max_seq_len, GAME_FEATURE_DIM).
    """
    compact = ds.m_reg_compact if gender == "M" else ds.w_reg_compact
    detailed = ds.m_reg_detailed if gender == "M" else ds.w_reg_detailed

    if compact is None or compact.empty:
        logger.warning("No compact results for %s. Empty sequences.", gender)
        return {}

    if seasons:
        compact = compact[compact["Season"].isin(seasons)]
        if detailed is not None:
            detailed = detailed[detailed["Season"].isin(seasons)]

    # Build the full game log
    gl = _build_detailed_game_log(compact, detailed)

    feature_cols = [
        "Margin", "Score", "OppScore", "Won", "Home", "Away",
        "eFGPct", "TORate", "ORBPct", "FTRate",
        "OppeFGPct", "OppTORate", "DayFrac", "OppStrength",
    ]

    # Normalize features to roughly [0, 1] range
    normalization = {
        "Margin": 40.0,      # Typical max margin
        "Score": 100.0,
        "OppScore": 100.0,
        "Won": 1.0,
        "Home": 1.0,
        "Away": 1.0,
        "eFGPct": 1.0,
        "TORate": 1.0,
        "ORBPct": 1.0,
        "FTRate": 1.0,
        "OppeFGPct": 1.0,
        "OppTORate": 1.0,
        "DayFrac": 1.0,
        "OppStrength": 1.0,
    }

    # Precompute normalization divisors as array for vectorized division
    norm_arr = np.array([normalization[c] for c in feature_cols], dtype=np.float32)

    sequences = {}

    for (season, team_id), group in gl.groupby(["Season", "TeamID"]):
        group = group.sort_values("DayNum")

        # Extract feature matrix and normalize in one vectorized op
        feat_matrix = group[feature_cols].values.astype(np.float32) / norm_arr

        # Truncate to last max_seq_len games (most informative for prediction)
        if len(feat_matrix) > max_seq_len:
            feat_matrix = feat_matrix[-max_seq_len:]

        # Zero-pad shorter sequences
        padded = np.zeros((max_seq_len, GAME_FEATURE_DIM), dtype=np.float32)
        actual_len = min(len(feat_matrix), max_seq_len)
        padded[-actual_len:] = feat_matrix[-actual_len:]  # Right-align (most recent last)

        sequences[(int(season), int(team_id))] = padded

    logger.info("Built %d team-season sequences for %s (dim=%d×%d)",
                len(sequences), gender, max_seq_len, GAME_FEATURE_DIM)

    return sequences


def get_sequence_length(
    sequences: Dict[Tuple[int, int], np.ndarray],
    season: int,
    team_id: int,
) -> int:
    """Get the actual (non-padded) sequence length for a team-season."""
    seq = sequences.get((season, team_id))
    if seq is None:
        return 0
    # Count non-zero rows (padding is all zeros)
    return int(np.any(seq != 0, axis=1).sum())


# ═══════════════════════════════════════════════════════════════════════════════
# Training Data for Neural Network
# ═══════════════════════════════════════════════════════════════════════════════

def create_nn_training_data(
    ds: DataStore,
    sequences: Dict[Tuple[int, int], np.ndarray],
    team_features: pd.DataFrame,
    gender: str = "M",
    seasons: Optional[List[int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create training data for the Neural Network.

    Combines game sequences (temporal) with summary features (static)
    for each matchup in historical tournament games.

    Parameters
    ----------
    ds : DataStore
        Loaded competition data.
    sequences : dict
        From build_game_sequences().
    team_features : pd.DataFrame
        Pre-computed per-team season features (same as ML pipeline).
    gender : str
        'M' or 'W'.
    seasons : list of int, optional
        Training seasons.

    Returns
    -------
    seq_a : np.ndarray of shape (N, max_seq_len, GAME_FEATURE_DIM)
        Game sequences for TeamA (lower ID).
    seq_b : np.ndarray of shape (N, max_seq_len, GAME_FEATURE_DIM)
        Game sequences for TeamB (higher ID).
    summary : np.ndarray of shape (N, num_summary_features)
        Static summary feature differences (A - B), same as ML pipeline.
    labels : np.ndarray of shape (N,)
        Binary labels (1 = TeamA won, 0 = TeamB won).
    season_ids : np.ndarray of shape (N,)
        Season for each sample.
    """
    tourney = ds.m_tourney_compact if gender == "M" else ds.w_tourney_compact
    if tourney is None or tourney.empty:
        return (np.array([]), np.array([]), np.array([]),
                np.array([]), np.array([]))

    if seasons:
        tourney = tourney[tourney["Season"].isin(seasons)]

    # Identify summary feature columns
    key_cols = {"Season", "TeamID", "Games", "Wins", "Losses",
                "DetailGames", "IsPlayIn", "NumRankingSystems"}
    feature_cols = [
        c for c in team_features.columns
        if c not in key_cols
        and team_features[c].dtype in [np.float64, np.int64, float, int]
    ]

    # Build feature lookup: (season, team_id) → feature vector using vectorized access
    feat_lookup = {}
    tf_seasons = team_features["Season"].values.astype(int)
    tf_teams = team_features["TeamID"].values.astype(int)
    tf_feats = team_features[feature_cols].values.astype(np.float32)
    for i in range(len(tf_seasons)):
        feat_lookup[(tf_seasons[i], tf_teams[i])] = tf_feats[i]

    feat_dim = len(feature_cols)
    seq_dim = GAME_FEATURE_DIM

    seq_a_list, seq_b_list, summary_list = [], [], []
    labels_list, season_list = [], []

    default_seq = np.zeros((MAX_SEQ_LEN, seq_dim), dtype=np.float32)
    default_feat = np.zeros(feat_dim, dtype=np.float32)

    for row in tourney.itertuples(index=False):
        season = int(row.Season)
        winner = int(row.WTeamID)
        loser = int(row.LTeamID)

        team_a = min(winner, loser)
        team_b = max(winner, loser)
        label = 1.0 if winner == team_a else 0.0

        # Get sequences
        s_a = sequences.get((season, team_a), default_seq)
        s_b = sequences.get((season, team_b), default_seq)

        # Get summary features
        f_a = feat_lookup.get((season, team_a), default_feat)
        f_b = feat_lookup.get((season, team_b), default_feat)

        # Summary difference (same as ML pipeline)
        summary_diff = f_a - f_b

        seq_a_list.append(s_a)
        seq_b_list.append(s_b)
        summary_list.append(summary_diff)
        labels_list.append(label)
        season_list.append(season)

    if not seq_a_list:
        return (np.array([]), np.array([]), np.array([]),
                np.array([]), np.array([]))

    seq_a = np.stack(seq_a_list)
    seq_b = np.stack(seq_b_list)
    summary = np.stack(summary_list)
    labels = np.array(labels_list, dtype=np.float32)
    season_ids = np.array(season_list, dtype=np.int32)

    # Replace any NaN/inf with 0
    for arr in [seq_a, seq_b, summary]:
        np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    logger.info("NN training data for %s: %d samples, seq=(%d,%d), summary=%d",
                gender, len(labels), MAX_SEQ_LEN, seq_dim, feat_dim)

    return seq_a, seq_b, summary, labels, season_ids


def create_nn_pretraining_data(
    ds: DataStore,
    sequences: Dict[Tuple[int, int], np.ndarray],
    team_features: pd.DataFrame,
    gender: str = "M",
    seasons: Optional[List[int]] = None,
    max_samples: int = 6000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create pretraining data from regular-season games.

    Generates (seq_a, seq_b, summary, labels, season_ids) tuples from
    regular-season results. Provides 3-5x more data than tournament-only
    training for effective multitask pretraining of the TAN.

    Parameters
    ----------
    ds : DataStore
        Loaded competition data.
    sequences : dict
        From build_game_sequences().
    team_features : pd.DataFrame
        Per-team season features.
    gender : str
        'M' or 'W'.
    seasons : list of int, optional
        Training seasons. If None, use all.
    max_samples : int
        Maximum number of regular-season game pairs to sample.
        Keeps pretraining fast while covering diverse matchups.

    Returns
    -------
    Same format as create_nn_training_data.
    """
    reg = ds.m_reg_compact if gender == "M" else ds.w_reg_compact
    if reg is None or reg.empty:
        return (np.array([]), np.array([]), np.array([]),
                np.array([]), np.array([]))

    if seasons:
        reg = reg[reg["Season"].isin(seasons)]

    # Identify summary feature columns
    key_cols = {"Season", "TeamID", "Games", "Wins", "Losses",
                "DetailGames", "IsPlayIn", "NumRankingSystems"}
    feature_cols = [
        c for c in team_features.columns
        if c not in key_cols
        and team_features[c].dtype in [np.float64, np.int64, float, int]
    ]

    # Build feature lookup
    feat_lookup = {}
    tf_seasons = team_features["Season"].values.astype(int)
    tf_teams = team_features["TeamID"].values.astype(int)
    tf_feats = team_features[feature_cols].values.astype(np.float32)
    for i in range(len(tf_seasons)):
        feat_lookup[(tf_seasons[i], tf_teams[i])] = tf_feats[i]

    feat_dim = len(feature_cols)
    seq_dim = GAME_FEATURE_DIM

    # Standardize: TeamA = lower ID, TeamB = higher ID
    games = reg.copy()
    games["TeamA"] = np.minimum(games["WTeamID"], games["LTeamID"])
    games["TeamB"] = np.maximum(games["WTeamID"], games["LTeamID"])
    games["Label"] = (games["WTeamID"] == games["TeamA"]).astype(np.float32)

    # Deduplicate: keep one game per (Season, TeamA, TeamB) pair
    games = games.drop_duplicates(subset=["Season", "TeamA", "TeamB"], keep="last")

    # Sample if too many
    if len(games) > max_samples:
        games = games.sample(n=max_samples, random_state=42)

    default_seq = np.zeros((MAX_SEQ_LEN, seq_dim), dtype=np.float32)
    default_feat = np.zeros(feat_dim, dtype=np.float32)

    seq_a_list, seq_b_list, summary_list = [], [], []
    labels_list, season_list = [], []

    for row in games.itertuples(index=False):
        season = int(row.Season)
        team_a = int(row.TeamA)
        team_b = int(row.TeamB)

        # Both teams must have sequences and features
        s_a = sequences.get((season, team_a))
        s_b = sequences.get((season, team_b))
        f_a = feat_lookup.get((season, team_a))
        f_b = feat_lookup.get((season, team_b))

        if s_a is None or s_b is None or f_a is None or f_b is None:
            continue

        seq_a_list.append(s_a)
        seq_b_list.append(s_b)
        summary_list.append(f_a - f_b)
        labels_list.append(float(row.Label))
        season_list.append(season)

    if not seq_a_list:
        return (np.array([]), np.array([]), np.array([]),
                np.array([]), np.array([]))

    seq_a = np.stack(seq_a_list)
    seq_b = np.stack(seq_b_list)
    summary = np.stack(summary_list)
    labels = np.array(labels_list, dtype=np.float32)
    season_ids = np.array(season_list, dtype=np.int32)

    for arr in [seq_a, seq_b, summary]:
        np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    logger.info("NN pretraining data for %s: %d reg-season samples, seq=(%d,%d), summary=%d",
                gender, len(labels), MAX_SEQ_LEN, seq_dim, feat_dim)

    return seq_a, seq_b, summary, labels, season_ids


def create_nn_prediction_data(
    sequences: Dict[Tuple[int, int], np.ndarray],
    team_features: pd.DataFrame,
    sample_submission: pd.DataFrame,
    season: int = CURRENT_SEASON,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Create prediction data for the Neural Network.

    Parameters
    ----------
    sequences : dict
        Team game sequences.
    team_features : pd.DataFrame
        Per-team season features.
    sample_submission : pd.DataFrame
        Kaggle submission template.
    season : int
        Prediction season.

    Returns
    -------
    seq_a, seq_b : np.ndarray
        Game sequences for each team in each matchup.
    summary : np.ndarray
        Summary feature differences.
    template : pd.DataFrame
        Submission template with IDs.
    """
    sub = sample_submission.copy()
    parts = sub["ID"].str.split("_", expand=True)
    sub["_season"] = parts[0].astype(int)
    sub["_teamA"] = parts[1].astype(int)
    sub["_teamB"] = parts[2].astype(int)
    sub = sub[sub["_season"] == season].copy()

    # Filter to only teams present in team_features (gender-specific)
    season_feats = team_features[team_features["Season"] == season]
    known_teams = set(season_feats["TeamID"].values.astype(int))
    if known_teams:
        sub = sub[sub["_teamA"].isin(known_teams) | sub["_teamB"].isin(known_teams)].copy()
    key_cols = {"Season", "TeamID", "Games", "Wins", "Losses",
                "DetailGames", "IsPlayIn", "NumRankingSystems"}
    feature_cols = [
        c for c in season_feats.columns
        if c not in key_cols
        and season_feats[c].dtype in [np.float64, np.int64, float, int]
    ]

    feat_lookup = {}
    sf_teams = season_feats["TeamID"].values.astype(int)
    sf_feats = season_feats[feature_cols].values.astype(np.float32)
    for i in range(len(sf_teams)):
        feat_lookup[sf_teams[i]] = sf_feats[i]

    feat_dim = len(feature_cols)
    default_seq = np.zeros((MAX_SEQ_LEN, GAME_FEATURE_DIM), dtype=np.float32)
    default_feat = np.zeros(feat_dim, dtype=np.float32)

    seq_a_list, seq_b_list, summary_list = [], [], []

    for _, row in sub.iterrows():
        team_a = int(row["_teamA"])
        team_b = int(row["_teamB"])

        s_a = sequences.get((season, team_a), default_seq)
        s_b = sequences.get((season, team_b), default_seq)
        f_a = feat_lookup.get(team_a, default_feat)
        f_b = feat_lookup.get(team_b, default_feat)

        seq_a_list.append(s_a)
        seq_b_list.append(s_b)
        summary_list.append(f_a - f_b)

    seq_a = np.stack(seq_a_list) if seq_a_list else np.zeros((0, MAX_SEQ_LEN, GAME_FEATURE_DIM))
    seq_b = np.stack(seq_b_list) if seq_b_list else np.zeros((0, MAX_SEQ_LEN, GAME_FEATURE_DIM))
    summary = np.stack(summary_list) if summary_list else np.zeros((0, feat_dim))

    for arr in [seq_a, seq_b, summary]:
        np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    template = sub[["ID"]].copy()
    template["Pred"] = 0.5  # placeholder

    logger.info("NN prediction data: %d matchups", len(template))
    return seq_a, seq_b, summary, template
