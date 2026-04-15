"""
v3.1 Game-Level Pairwise Probability Model
March Machine Learning Mania 2026

Core idea: Train on ~100K+ regular-season games (not 500 tournament games).
For each game, compute "as-of" cumulative team features using only prior games
within the same season. Then predict tournament matchups using "as-of Selection
Sunday" features.

Architecture:
  A) As-of cumulative feature engine (per-team, per-season, incrementally updated)
  B) LightGBM trained on regular-season games with logloss objective
  C) Domain adaptation: neutral-site weighting, recency weighting
  D) Tournament prediction with Massey + seed overlay + temperature calibration
"""

import argparse
import logging
import math
import os
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import brier_score_loss, log_loss

warnings.filterwarnings("ignore", category=UserWarning)

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────
RANDOM_SEED = 42
CLIP_LO = 0.02
CLIP_HI = 0.98
DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

# Minimum games a team must have played before we use their stats
MIN_GAMES_FOR_FEATURES = 5

# Massey ordinal top systems (men only)
TOP_RANK_SYSTEMS = [
    "POM", "SAG", "MOR", "DOL", "COL", "WLK", "AP", "USA",
    "RTH", "WOL", "SEL", "MAS", "DOK", "RPI",
]

# Selection Sunday cutoff day
SELECTION_SUNDAY_DAY = 133

# Blend weight: LightGBM vs seed prior for tournament prediction
BLEND_ALPHA = 0.65  # 65% model, 35% seed


# ──────────────────────────────────────────────────────────────────────
# Data Loading
# ──────────────────────────────────────────────────────────────────────
def load_data():
    """Load all required datasets."""
    data = {}
    files = {
        "m_reg_detail": "MRegularSeasonDetailedResults.csv",
        "w_reg_detail": "WRegularSeasonDetailedResults.csv",
        "m_reg_compact": "MRegularSeasonCompactResults.csv",
        "w_reg_compact": "WRegularSeasonCompactResults.csv",
        "m_tourney": "MNCAATourneyCompactResults.csv",
        "w_tourney": "WNCAATourneyCompactResults.csv",
        "m_seeds": "MNCAATourneySeeds.csv",
        "w_seeds": "WNCAATourneySeeds.csv",
        "m_massey": "MMasseyOrdinals.csv",
        "sample_sub": "SampleSubmissionStage1.csv",
    }
    for key, fname in files.items():
        path = DATA_DIR / fname
        if path.exists():
            df = pd.read_csv(path)
            data[key] = df
            log.info("Loaded %s: %d rows", fname, len(df))
        else:
            data[key] = None
            log.warning("Missing: %s", fname)
    return data


# ──────────────────────────────────────────────────────────────────────
# A) As-Of Cumulative Feature Engine
# ──────────────────────────────────────────────────────────────────────
def _normalize_games(df):
    """
    Convert winner/loser format to two rows per game (one per team perspective).
    Returns a DataFrame with columns:
      Season, DayNum, TeamID, OppID, Score, OppScore, Loc, NumOT,
      FGM, FGA, FGM3, FGA3, FTM, FTA, OR, DR, Ast, TO, Stl, Blk, PF,
      OppFGM, OppFGA, OppFGM3, OppFGA3, OppFTM, OppFTA, OppOR, OppDR,
      OppAst, OppTO, OppStl, OppBlk, OppPF, Win
    """
    is_detailed = "WFGM" in df.columns

    # Winner rows
    w = pd.DataFrame({
        "Season": df["Season"],
        "DayNum": df["DayNum"],
        "TeamID": df["WTeamID"],
        "OppID": df["LTeamID"],
        "Score": df["WScore"],
        "OppScore": df["LScore"],
        "NumOT": df["NumOT"],
        "Win": 1,
    })
    # Location for winner
    w["Loc"] = df["WLoc"].map({"H": 1, "A": -1, "N": 0}).fillna(0).astype(int)

    # Loser rows
    l = pd.DataFrame({
        "Season": df["Season"],
        "DayNum": df["DayNum"],
        "TeamID": df["LTeamID"],
        "OppID": df["WTeamID"],
        "Score": df["LScore"],
        "OppScore": df["WScore"],
        "NumOT": df["NumOT"],
        "Win": 0,
    })
    l["Loc"] = df["WLoc"].map({"H": -1, "A": 1, "N": 0}).fillna(0).astype(int)

    if is_detailed:
        box_cols_w = ["WFGM", "WFGA", "WFGM3", "WFGA3", "WFTM", "WFTA",
                      "WOR", "WDR", "WAst", "WTO", "WStl", "WBlk", "WPF"]
        box_cols_l = ["LFGM", "LFGA", "LFGM3", "LFGA3", "LFTM", "LFTA",
                      "LOR", "LDR", "LAst", "LTO", "LStl", "LBlk", "LPF"]
        clean_names = ["FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA",
                       "OR", "DR", "Ast", "TO", "Stl", "Blk", "PF"]
        opp_names = ["Opp" + n for n in clean_names]

        for col_w, col_l, cn in zip(box_cols_w, box_cols_l, clean_names):
            w[cn] = df[col_w].values
            l[cn] = df[col_l].values
        for col_w, col_l, cn in zip(box_cols_w, box_cols_l, opp_names):
            # Winner's opponent stats = loser's stats, and vice versa
            w[cn] = df[col_l].values
            l[cn] = df[col_w].values

    result = pd.concat([w, l], ignore_index=True)
    result.sort_values(["Season", "DayNum", "TeamID"], inplace=True)
    result.reset_index(drop=True, inplace=True)
    return result


def build_as_of_features(games_norm, max_season=None, elo_day=None):
    """
    For each game in games_norm, compute cumulative as-of features for both
    teams using only prior games within the same season.

    Returns a DataFrame aligned with games_norm (same index), with matchup
    features ready for modeling.

    The approach: for each season, sort by DayNum, compute cumulative stats
    per team, then look up each team's cumulative stats at the time of each game.
    """
    if max_season is not None:
        games_norm = games_norm[games_norm["Season"] <= max_season].copy()

    has_box = "FGM" in games_norm.columns

    # We'll build features season by season for efficiency
    all_features = []

    for season, sg in games_norm.groupby("Season"):
        sg = sg.sort_values("DayNum").reset_index(drop=True)
        teams = sg["TeamID"].unique()
        n_teams = len(teams)

        # Team-level cumulative accumulators
        # Core stats: games, wins, pts_for, pts_against
        team_stats = {}
        for t in teams:
            stats = {
                "games": 0, "wins": 0, "pts_for": 0, "pts_against": 0,
                "home_wins": 0, "home_games": 0,
                "away_wins": 0, "away_games": 0,
                "neutral_wins": 0, "neutral_games": 0,
                "last10_wins": 0, "last10_games": 0,
                "close_wins": 0, "close_games": 0,  # margin <= 5
                "ot_games": 0,
            }
            if has_box:
                for col in ["FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA",
                            "OR", "DR", "Ast", "TO", "Stl", "Blk", "PF",
                            "OppFGM", "OppFGA", "OppFGM3", "OppFGA3",
                            "OppFTM", "OppFTA", "OppOR", "OppDR",
                            "OppAst", "OppTO", "OppStl", "OppBlk", "OppPF"]:
                    stats[col] = 0
            team_stats[t] = stats

        # Recent results buffer (last 10 games per team)
        recent_results = {t: [] for t in teams}

        season_features = []

        # Process games in chronological order
        # Games on the same DayNum: snapshot BEFORE any of them, then update after all
        unique_days = sg["DayNum"].unique()

        for day in unique_days:
            day_games = sg[sg["DayNum"] == day]

            # For each game on this day, extract as-of features BEFORE updating
            day_feats = []
            for idx, row in day_games.iterrows():
                tid = row["TeamID"]
                oid = row["OppID"]
                ts = team_stats[tid]
                os_ = team_stats.get(oid, None)

                feat = _extract_team_features(ts, has_box, prefix="")
                if os_ is not None:
                    opp_feat = _extract_team_features(os_, has_box, prefix="opp_")
                else:
                    opp_feat = _extract_team_features(
                        {k: 0 for k in ts}, has_box, prefix="opp_"
                    )

                # Matchup features = diff
                matchup = {}
                for k in feat:
                    opp_k = "opp_" + k
                    if opp_k in opp_feat:
                        matchup["d_" + k] = feat[k] - opp_feat[opp_k]

                # Elo diff (from compact results, precomputed)
                if elo_day is not None:
                    elo_t = elo_day.get((season, tid, day), 1500.0)
                    elo_o = elo_day.get((season, oid, day), 1500.0)
                    matchup["d_elo"] = elo_t - elo_o
                else:
                    matchup["d_elo"] = 0.0

                # Add non-diff features
                matchup["loc"] = row["Loc"]
                matchup["games_played"] = ts["games"]
                matchup["opp_games_played"] = os_["games"] if os_ else 0
                matchup["day_num"] = day
                matchup["season"] = season

                # Label
                matchup["win"] = row["Win"]
                matchup["team_id"] = tid
                matchup["opp_id"] = oid
                matchup["margin"] = row["Score"] - row["OppScore"]

                day_feats.append(matchup)

            season_features.extend(day_feats)

            # Now update accumulators with all games on this day
            for _, row in day_games.iterrows():
                tid = row["TeamID"]
                ts = team_stats[tid]
                win = row["Win"]
                margin = row["Score"] - row["OppScore"]

                ts["games"] += 1
                ts["wins"] += win
                ts["pts_for"] += row["Score"]
                ts["pts_against"] += row["OppScore"]

                if row["Loc"] == 1:
                    ts["home_games"] += 1
                    ts["home_wins"] += win
                elif row["Loc"] == -1:
                    ts["away_games"] += 1
                    ts["away_wins"] += win
                else:
                    ts["neutral_games"] += 1
                    ts["neutral_wins"] += win

                if abs(margin) <= 5:
                    ts["close_games"] += 1
                    ts["close_wins"] += win
                if row["NumOT"] > 0:
                    ts["ot_games"] += 1

                # Last-10 tracking
                recent_results[tid].append(win)
                ts["last10_games"] = min(len(recent_results[tid]), 10)
                ts["last10_wins"] = sum(recent_results[tid][-10:])

                if has_box:
                    for col in ["FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA",
                                "OR", "DR", "Ast", "TO", "Stl", "Blk", "PF",
                                "OppFGM", "OppFGA", "OppFGM3", "OppFGA3",
                                "OppFTM", "OppFTA", "OppOR", "OppDR",
                                "OppAst", "OppTO", "OppStl", "OppBlk", "OppPF"]:
                        ts[col] += row[col]

        all_features.extend(season_features)

    return pd.DataFrame(all_features)


def _extract_team_features(stats, has_box, prefix=""):
    """Extract normalized per-game features from cumulative stats."""
    g = max(stats["games"], 1)
    feat = {}

    feat["win_pct"] = stats["wins"] / g
    feat["ppg"] = stats["pts_for"] / g
    feat["opp_ppg"] = stats["pts_against"] / g
    feat["margin_avg"] = (stats["pts_for"] - stats["pts_against"]) / g

    # Location splits
    ag = max(stats["away_games"], 1)
    ng = max(stats["neutral_games"], 1)
    feat["away_win_pct"] = stats["away_wins"] / ag if stats["away_games"] > 0 else 0.5
    feat["neutral_win_pct"] = stats["neutral_wins"] / ng if stats["neutral_games"] > 0 else 0.5

    # Recent form
    l10g = max(stats["last10_games"], 1)
    feat["last10_win_pct"] = stats["last10_wins"] / l10g if stats["last10_games"] > 0 else 0.5

    # Close games
    cg = max(stats["close_games"], 1)
    feat["close_win_pct"] = stats["close_wins"] / cg if stats["close_games"] > 0 else 0.5

    if has_box:
        feat["fg_pct"] = stats["FGM"] / max(stats["FGA"], 1)
        feat["fg3_pct"] = stats["FGM3"] / max(stats["FGA3"], 1)
        feat["ft_pct"] = stats["FTM"] / max(stats["FTA"], 1)
        feat["or_pg"] = stats["OR"] / g
        feat["dr_pg"] = stats["DR"] / g
        feat["ast_pg"] = stats["Ast"] / g
        feat["to_pg"] = stats["TO"] / g
        feat["stl_pg"] = stats["Stl"] / g
        feat["blk_pg"] = stats["Blk"] / g

        # Defensive stats (opponent shooting)
        feat["opp_fg_pct"] = stats["OppFGM"] / max(stats["OppFGA"], 1)
        feat["opp_fg3_pct"] = stats["OppFGM3"] / max(stats["OppFGA3"], 1)
        feat["opp_to_pg"] = stats["OppTO"] / g  # forced turnovers

        # Possession estimation (per game)
        poss = stats["FGA"] - stats["OR"] + stats["TO"] + 0.44 * stats["FTA"]
        opp_poss = stats["OppFGA"] - stats["OppOR"] + stats["OppTO"] + 0.44 * stats["OppFTA"]
        avg_poss = (poss + opp_poss) / 2
        pposs = max(avg_poss, 1)
        feat["off_eff"] = stats["pts_for"] / pposs * 100  # pts per 100 poss
        feat["def_eff"] = stats["pts_against"] / pposs * 100
        feat["net_eff"] = feat["off_eff"] - feat["def_eff"]
        feat["tempo"] = avg_poss / g

        # Assist/TO ratio
        feat["ast_to_ratio"] = stats["Ast"] / max(stats["TO"], 1)

    return {prefix + k: v for k, v in feat.items()}


def build_team_snapshots(games_norm, season, cutoff_day=SELECTION_SUNDAY_DAY,
                         elo_snap=None):
    """
    Build end-of-regular-season team feature snapshots for a given season.
    Uses all games in that season with DayNum <= cutoff_day.
    Returns {team_id: feature_dict}.
    """
    sg = games_norm[
        (games_norm["Season"] == season) & (games_norm["DayNum"] <= cutoff_day)
    ].copy()

    if len(sg) == 0:
        return {}

    has_box = "FGM" in sg.columns
    sg = sg.sort_values("DayNum")
    teams = sg["TeamID"].unique()

    # Accumulate all games
    team_stats = {}
    recent_results = {}
    for t in teams:
        stats = {
            "games": 0, "wins": 0, "pts_for": 0, "pts_against": 0,
            "home_wins": 0, "home_games": 0,
            "away_wins": 0, "away_games": 0,
            "neutral_wins": 0, "neutral_games": 0,
            "last10_wins": 0, "last10_games": 0,
            "close_wins": 0, "close_games": 0,
            "ot_games": 0,
        }
        if has_box:
            for col in ["FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA",
                        "OR", "DR", "Ast", "TO", "Stl", "Blk", "PF",
                        "OppFGM", "OppFGA", "OppFGM3", "OppFGA3",
                        "OppFTM", "OppFTA", "OppOR", "OppDR",
                        "OppAst", "OppTO", "OppStl", "OppBlk", "OppPF"]:
                stats[col] = 0
        team_stats[t] = stats
        recent_results[t] = []

    for _, row in sg.iterrows():
        tid = row["TeamID"]
        ts = team_stats[tid]
        win = row["Win"]
        margin = row["Score"] - row["OppScore"]

        ts["games"] += 1
        ts["wins"] += win
        ts["pts_for"] += row["Score"]
        ts["pts_against"] += row["OppScore"]

        if row["Loc"] == 1:
            ts["home_games"] += 1
            ts["home_wins"] += win
        elif row["Loc"] == -1:
            ts["away_games"] += 1
            ts["away_wins"] += win
        else:
            ts["neutral_games"] += 1
            ts["neutral_wins"] += win

        if abs(margin) <= 5:
            ts["close_games"] += 1
            ts["close_wins"] += win
        if row["NumOT"] > 0:
            ts["ot_games"] += 1

        recent_results[tid].append(win)
        ts["last10_games"] = min(len(recent_results[tid]), 10)
        ts["last10_wins"] = sum(recent_results[tid][-10:])

        if has_box:
            for col in ["FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA",
                        "OR", "DR", "Ast", "TO", "Stl", "Blk", "PF",
                        "OppFGM", "OppFGA", "OppFGM3", "OppFGA3",
                        "OppFTM", "OppFTA", "OppOR", "OppDR",
                        "OppAst", "OppTO", "OppStl", "OppBlk", "OppPF"]:
                ts[col] += row[col]

    # Extract features
    snapshots = {}
    for tid, ts in team_stats.items():
        if ts["games"] >= MIN_GAMES_FOR_FEATURES:
            snapshots[tid] = _extract_team_features(ts, has_box, prefix="")
            snapshots[tid]["games"] = ts["games"]
            if elo_snap is not None:
                snapshots[tid]["elo"] = elo_snap.get((season, tid), 1500.0)
            else:
                snapshots[tid]["elo"] = 1500.0
    return snapshots


# ──────────────────────────────────────────────────────────────────────
# Massey Ordinals
# ──────────────────────────────────────────────────────────────────────
def build_massey_snapshots(massey_df, max_season, max_day=SELECTION_SUNDAY_DAY):
    """Build pre-tournament average ranking from top systems."""
    if massey_df is None:
        return {}

    df = massey_df[
        (massey_df["Season"] <= max_season) &
        (massey_df["SystemName"].isin(TOP_RANK_SYSTEMS)) &
        (massey_df["RankingDayNum"] <= max_day)
    ].copy()

    if len(df) == 0:
        return {}

    # For each (season, system), find max day, keep all teams from that day
    max_days = df.groupby(["Season", "SystemName"])["RankingDayNum"].transform("max")
    latest = df[df["RankingDayNum"] == max_days]

    avg_rank = latest.groupby(["Season", "TeamID"])["OrdinalRank"].mean()

    snapshots = {}
    for (season, tid), rank in avg_rank.items():
        snapshots[(season, tid)] = rank
    return snapshots


# ──────────────────────────────────────────────────────────────────────
# Seed Utilities
# ──────────────────────────────────────────────────────────────────────
def build_seed_lookup(seeds_df):
    """Returns {(season, team_id): seed_int}."""
    if seeds_df is None:
        return {}
    lookup = {}
    for _, row in seeds_df.iterrows():
        seed_str = row["Seed"]
        seed_num = int(seed_str[1:3])
        lookup[(row["Season"], row["TeamID"])] = seed_num
    return lookup


# ──────────────────────────────────────────────────────────────────────
# Elo Ratings (from compact results)
# ──────────────────────────────────────────────────────────────────────
def compute_elo_ratings(compact_df, max_season,
                        k_base=32.0, k_decay=0.004, k_min=10.0,
                        home_adv=65.0, carryover=0.72, initial=1500.0):
    """
    Compute Elo ratings from compact results chronologically.

    Returns:
        elo_day: dict (season, team_id, day_num) -> Elo BEFORE any games on that day
        elo_snap: dict (season, team_id) -> end-of-regular-season Elo
    """
    ratings = {}      # team_id -> current rating
    games_ct = {}     # team_id -> games this season
    elo_day = {}      # (season, team_id, day_num) -> pre-game-day Elo
    elo_snap = {}     # (season, team_id) -> end-of-season Elo

    df = compact_df[compact_df["Season"] <= max_season].sort_values(
        ["Season", "DayNum"]
    )
    seasons = sorted(df["Season"].unique())

    for si, season in enumerate(seasons):
        # Season carryover: regress toward mean
        if si > 0:
            for tid in list(ratings.keys()):
                ratings[tid] = carryover * ratings[tid] + (1 - carryover) * initial
            games_ct = {}

        season_games = df[df["Season"] == season]

        for day, day_games in season_games.groupby("DayNum"):
            # Record pre-game-day Elo for all teams playing today
            for row in day_games.itertuples(index=False):
                for tid in (row.WTeamID, row.LTeamID):
                    if tid not in ratings:
                        ratings[tid] = initial
                        games_ct[tid] = 0
                    if (season, tid, day) not in elo_day:
                        elo_day[(season, tid, day)] = ratings[tid]

            # Now process all games and update ratings
            for row in day_games.itertuples(index=False):
                wid, lid = row.WTeamID, row.LTeamID
                loc = getattr(row, "WLoc", "N")

                venue = home_adv if loc == "H" else (-home_adv if loc == "A" else 0.0)
                exp_w = 1.0 / (1.0 + 10.0 ** ((ratings[lid] - ratings[wid] - venue) / 400.0))

                k_w = max(k_base * math.exp(-k_decay * games_ct.get(wid, 0)), k_min)
                k_l = max(k_base * math.exp(-k_decay * games_ct.get(lid, 0)), k_min)

                ratings[wid] += k_w * (1.0 - exp_w)
                ratings[lid] += k_l * (0.0 - (1.0 - exp_w))

                games_ct[wid] = games_ct.get(wid, 0) + 1
                games_ct[lid] = games_ct.get(lid, 0) + 1

        # End-of-season snapshot
        for tid, r in ratings.items():
            elo_snap[(season, tid)] = r

    return elo_day, elo_snap


# ──────────────────────────────────────────────────────────────────────
# B) Game-Level Training Pipeline
# ──────────────────────────────────────────────────────────────────────
# Feature columns used by the model (diff features)
DIFF_FEATURES = [
    "d_elo",
    "d_win_pct", "d_ppg", "d_opp_ppg", "d_margin_avg",
    "d_away_win_pct", "d_neutral_win_pct",
    "d_last10_win_pct", "d_close_win_pct",
]

DIFF_FEATURES_BOX = [
    "d_fg_pct", "d_fg3_pct", "d_ft_pct",
    "d_or_pg", "d_dr_pg", "d_ast_pg", "d_to_pg", "d_stl_pg", "d_blk_pg",
    "d_opp_fg_pct", "d_opp_fg3_pct", "d_opp_to_pg",
    "d_off_eff", "d_def_eff", "d_net_eff", "d_tempo",
    "d_ast_to_ratio",
]

CONTEXT_FEATURES = ["loc", "day_num"]


def get_feature_cols(has_box):
    """Return the list of feature columns based on whether box scores are available."""
    cols = DIFF_FEATURES.copy()
    if has_box:
        cols += DIFF_FEATURES_BOX
    cols += CONTEXT_FEATURES
    return cols


def prepare_training_data(feat_df, min_season, max_season, has_box,
                          weight_neutral=2.0, weight_recency=1.5,
                          recency_days=30):
    """
    Prepare training data from the feature DataFrame.
    Filters: both teams must have >= MIN_GAMES_FOR_FEATURES.
    Deduplicates: keep only games where TeamA < TeamB (each game appears twice).
    Adds sample weights for neutral games and late-season games.
    """
    df = feat_df[
        (feat_df["season"] >= min_season) &
        (feat_df["season"] <= max_season) &
        (feat_df["games_played"] >= MIN_GAMES_FOR_FEATURES) &
        (feat_df["opp_games_played"] >= MIN_GAMES_FOR_FEATURES) &
        (feat_df["team_id"] < feat_df["opp_id"])  # deduplicate
    ].copy()

    feature_cols = get_feature_cols(has_box)
    X = df[feature_cols].values.astype(np.float32)
    y = df["win"].values.astype(np.float32)

    # Sample weights
    weights = np.ones(len(df), dtype=np.float32)

    # Upweight neutral-site games (more similar to tournament)
    if weight_neutral > 1.0:
        neutral_mask = df["loc"].values == 0
        weights[neutral_mask] *= weight_neutral

    # Upweight late-season games (recency)
    if weight_recency > 1.0 and recency_days > 0:
        max_day = df["day_num"].max()
        late_mask = df["day_num"].values >= (max_day - recency_days)
        weights[late_mask] *= weight_recency

    meta = df[["season", "team_id", "opp_id", "day_num"]].copy()
    return X, y, weights, meta, feature_cols


def train_lgbm(X_train, y_train, weights, feature_cols,
               X_val=None, y_val=None, val_weights=None):
    """Train a LightGBM model."""
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "min_child_samples": 50,
        "lambda_l1": 0.1,
        "lambda_l2": 1.0,
        "verbose": -1,
        "seed": RANDOM_SEED,
        "n_jobs": -1,
    }

    dtrain = lgb.Dataset(X_train, label=y_train, weight=weights,
                         feature_name=feature_cols, free_raw_data=False)

    callbacks = [lgb.log_evaluation(period=0)]
    if X_val is not None:
        dval = lgb.Dataset(X_val, label=y_val, weight=val_weights,
                           feature_name=feature_cols, free_raw_data=False)
        callbacks.append(lgb.early_stopping(50, verbose=False))
        model = lgb.train(params, dtrain, num_boost_round=2000,
                          valid_sets=[dval], callbacks=callbacks)
    else:
        model = lgb.train(params, dtrain, num_boost_round=500,
                          callbacks=callbacks)

    return model


# ──────────────────────────────────────────────────────────────────────
# C) Temperature Calibration
# ──────────────────────────────────────────────────────────────────────
def temperature_scale(probs, T):
    """Apply temperature scaling to logits."""
    logits = np.log(np.clip(probs, 1e-15, 1 - 1e-15) /
                    np.clip(1 - probs, 1e-15, 1 - 1e-15))
    scaled = 1.0 / (1.0 + np.exp(-logits / T))
    return scaled


def fit_temperature(probs, labels, seasons=None):
    """
    Fit temperature using leave-one-season-out CV if seasons provided,
    otherwise fit on all data.
    """
    if seasons is not None and len(np.unique(seasons)) >= 3:
        unique_seasons = np.unique(seasons)
        best_temps = []
        for hold_season in unique_seasons:
            mask = seasons != hold_season
            if mask.sum() < 20:
                continue

            def neg_ll(T):
                sp = temperature_scale(probs[mask], T)
                sp = np.clip(sp, 1e-15, 1 - 1e-15)
                return -np.mean(labels[mask] * np.log(sp) +
                                (1 - labels[mask]) * np.log(1 - sp))

            res = minimize_scalar(neg_ll, bounds=(0.5, 3.0), method="bounded")
            best_temps.append(res.x)
        return float(np.median(best_temps)) if best_temps else 1.0
    else:
        def neg_ll(T):
            sp = temperature_scale(probs, T)
            sp = np.clip(sp, 1e-15, 1 - 1e-15)
            return -np.mean(labels * np.log(sp) + (1 - labels) * np.log(1 - sp))

        res = minimize_scalar(neg_ll, bounds=(0.5, 3.0), method="bounded")
        return float(res.x)


# ──────────────────────────────────────────────────────────────────────
# D) Tournament Prediction
# ──────────────────────────────────────────────────────────────────────
def build_tournament_features(team_a_snap, team_b_snap, has_box,
                              seed_a=None, seed_b=None,
                              massey_rank_a=None, massey_rank_b=None):
    """
    Build feature vector for a tournament matchup.
    Uses team snapshots (end-of-season features) to create diff features.
    Tournament games are neutral site, so loc=0.
    day_num = SELECTION_SUNDAY_DAY.
    """
    feat = {}

    # Diff features
    for k in team_a_snap:
        if k == "games":
            continue
        feat["d_" + k] = team_a_snap.get(k, 0) - team_b_snap.get(k, 0)

    feat["loc"] = 0  # neutral
    feat["day_num"] = SELECTION_SUNDAY_DAY

    return feat


def predict_tournament(model, feature_cols, team_a_snap, team_b_snap, has_box,
                       seed_a=None, seed_b=None,
                       massey_rank_a=None, massey_rank_b=None):
    """Predict P(teamA wins) for a tournament matchup."""
    feat = build_tournament_features(
        team_a_snap, team_b_snap, has_box,
        seed_a, seed_b, massey_rank_a, massey_rank_b
    )

    # Build array in correct column order
    x = np.array([[feat.get(c, 0.0) for c in feature_cols]], dtype=np.float32)
    prob = model.predict(x, num_iteration=model.best_iteration)[0]
    return prob


# ──────────────────────────────────────────────────────────────────────
# E) Evaluation
# ──────────────────────────────────────────────────────────────────────
def evaluate_expanding_window(data, gender, eval_start=2008, eval_end=2025,
                              weight_neutral=1.0, weight_recency=1.0):
    """
    Expanding-window evaluation:
    For each val_season in [eval_start, eval_end]:
      - Train on reg-season games from all prior seasons
      - Build team snapshots for val_season
      - Predict tournament games in val_season
      - Report LL and Brier
    """
    prefix = "m" if gender == "M" else "w"
    reg_detail = data[f"{prefix}_reg_detail"]
    tourney = data[f"{prefix}_tourney"]
    seeds_df = data[f"{prefix}_seeds"]
    massey_df = data.get("m_massey") if gender == "M" else None

    if reg_detail is None or tourney is None:
        log.warning("Missing data for %s", gender)
        return None

    seed_lookup = build_seed_lookup(seeds_df)

    # Compute Elo ratings from compact results (more history than detailed)
    reg_compact = data[f"{prefix}_reg_compact"]
    log.info("  Computing Elo ratings from compact results...")
    elo_day, elo_snap = compute_elo_ratings(reg_compact, eval_end)
    log.info("  Elo: %d per-game-day entries, %d end-of-season entries",
             len(elo_day), len(elo_snap))

    # Normalize all reg-season games once
    log.info("  Normalizing %s regular-season detailed games...", gender)
    games_norm = _normalize_games(reg_detail)
    has_box = "FGM" in games_norm.columns

    # Build as-of features for ALL seasons at once (with Elo)
    log.info("  Building as-of features for all seasons...")
    t0 = time.time()
    feat_df = build_as_of_features(games_norm, max_season=eval_end, elo_day=elo_day)
    log.info("  As-of features built: %d rows in %.1fs", len(feat_df), time.time() - t0)

    # Also build Massey snapshots once
    massey_snap = {}
    if massey_df is not None:
        massey_snap = build_massey_snapshots(massey_df, eval_end)
        log.info("  Massey snapshots: %d", len(massey_snap))

    # Build end-of-season team snapshots for all seasons (with Elo)
    log.info("  Building team snapshots for all eval seasons...")
    all_snapshots = {}
    for season in range(eval_start, eval_end + 1):
        all_snapshots[season] = build_team_snapshots(games_norm, season,
                                                      elo_snap=elo_snap)

    feature_cols = get_feature_cols(has_box)

    # Get all tournament seasons
    tourney_seasons = sorted(tourney["Season"].unique())
    eval_seasons = [s for s in tourney_seasons
                    if eval_start <= s <= eval_end and s != 2020]

    results = []

    for val_season in eval_seasons:
        # Determine training range
        min_train = reg_detail["Season"].min()
        max_train = val_season - 1

        if max_train < min_train:
            continue

        # Prepare training data
        X_train, y_train, w_train, meta_train, _ = prepare_training_data(
            feat_df, min_train, max_train, has_box,
            weight_neutral=weight_neutral, weight_recency=weight_recency,
        )

        if len(X_train) < 100:
            log.warning("  %s %d: insufficient training data (%d)", gender, val_season, len(X_train))
            continue

        # Use last available season as validation for early stopping
        val_mask = meta_train["season"].values == max_train
        if val_mask.sum() > 100 and (~val_mask).sum() > 100:
            X_es = X_train[val_mask]
            y_es = y_train[val_mask]
            w_es = w_train[val_mask]
            X_tr = X_train[~val_mask]
            y_tr = y_train[~val_mask]
            w_tr = w_train[~val_mask]
            model = train_lgbm(X_tr, y_tr, w_tr, feature_cols, X_es, y_es, w_es)
        else:
            model = train_lgbm(X_train, y_train, w_train, feature_cols)

        # Get team snapshots for val_season
        team_snaps = all_snapshots.get(val_season, {})
        if len(team_snaps) < 10:
            log.warning("  %s %d: insufficient team snapshots", gender, val_season)
            continue

        # Predict tournament games
        val_tourney = tourney[tourney["Season"] == val_season]
        if len(val_tourney) == 0:
            continue

        preds = []
        labels = []
        game_ids = []
        for _, game in val_tourney.iterrows():
            w_team = game["WTeamID"]
            l_team = game["LTeamID"]

            # Canonical order: lower ID = TeamA
            if w_team < l_team:
                teamA, teamB = w_team, l_team
                label = 1  # TeamA won
            else:
                teamA, teamB = l_team, w_team
                label = 0  # TeamA lost

            snap_a = team_snaps.get(teamA, None)
            snap_b = team_snaps.get(teamB, None)

            if snap_a is None or snap_b is None:
                # Fallback: use seed
                sa = seed_lookup.get((val_season, teamA), 8)
                sb = seed_lookup.get((val_season, teamB), 8)
                prob = 1.0 / (1.0 + 10 ** (-(sb - sa) * 0.15))
            else:
                lgbm_prob = predict_tournament(model, feature_cols, snap_a, snap_b, has_box)
                # Blend with seed prior
                sa = seed_lookup.get((val_season, teamA), 8)
                sb = seed_lookup.get((val_season, teamB), 8)
                seed_prob = 1.0 / (1.0 + 10 ** ((sa - sb) * 0.15))
                prob = BLEND_ALPHA * lgbm_prob + (1 - BLEND_ALPHA) * seed_prob

            preds.append(prob)
            labels.append(label)
            game_ids.append((val_season, teamA, teamB))

        preds = np.array(preds)
        labels = np.array(labels)

        # Temperature calibration using historical tournament data
        # Collect all prior tournament predictions for calibration
        # (simple: just use current season's raw for now, fit T across expanding window)
        # We'll collect predictions across seasons and fit T at the end
        raw_preds = preds.copy()

        # Clip
        preds_clipped = np.clip(preds, CLIP_LO, CLIP_HI)

        ll = log_loss(labels, preds_clipped)
        brier = brier_score_loss(labels, preds_clipped)
        acc = np.mean((preds_clipped > 0.5) == labels)

        results.append({
            "season": val_season,
            "ll": ll,
            "brier": brier,
            "acc": acc,
            "n": len(labels),
            "n_trees": model.best_iteration,
            "preds": raw_preds,
            "labels": labels,
            "game_ids": game_ids,
        })

        log.info("  %s %d: LL=%.4f | Brier=%.4f | Acc=%.1f%% | n=%d | trees=%d",
                 gender, val_season, ll, brier, acc * 100, len(labels),
                 model.best_iteration)

    if not results:
        return None

    # Now fit temperature across all accumulated predictions
    all_preds = np.concatenate([r["preds"] for r in results])
    all_labels = np.concatenate([r["labels"] for r in results])
    all_seasons = np.concatenate([
        np.full(r["n"], r["season"]) for r in results
    ])

    T = fit_temperature(all_preds, all_labels, seasons=all_seasons)
    log.info("  %s Temperature (LOOCV): %.3f", gender, T)

    # Re-evaluate with temperature
    total_ll = 0
    total_brier = 0
    total_n = 0

    for r in results:
        cal_preds = temperature_scale(r["preds"], T)
        cal_preds = np.clip(cal_preds, CLIP_LO, CLIP_HI)
        r["ll_cal"] = log_loss(r["labels"], cal_preds)
        r["brier_cal"] = brier_score_loss(r["labels"], cal_preds)
        total_ll += r["ll_cal"] * r["n"]
        total_brier += r["brier_cal"] * r["n"]
        total_n += r["n"]

    overall_ll = total_ll / total_n
    overall_brier = total_brier / total_n
    overall_acc = np.mean(all_preds > 0.5) == np.mean(all_labels)

    # Print calibrated results
    log.info("  --- Calibrated (T=%.3f) ---", T)
    for r in results:
        log.info("  %s %d: LL=%.4f (cal %.4f) | Brier=%.4f (cal %.4f) | n=%d",
                 gender, r["season"], r["ll"], r["ll_cal"],
                 r["brier"], r["brier_cal"], r["n"])

    log.info("  %s OVERALL: LL=%.4f (raw %.4f) | Brier=%.4f (raw %.4f) | games=%d",
             gender, overall_ll,
             sum(r["ll"] * r["n"] for r in results) / total_n,
             overall_brier,
             sum(r["brier"] * r["n"] for r in results) / total_n,
             total_n)

    return {
        "gender": gender,
        "results": results,
        "overall_ll": overall_ll,
        "overall_brier": overall_brier,
        "temperature": T,
        "total_games": total_n,
    }


# ──────────────────────────────────────────────────────────────────────
# F) Submission Generation
# ──────────────────────────────────────────────────────────────────────
def generate_submission(data, weight_neutral=1.0, weight_recency=1.0):
    """Generate Stage 1 submission CSV."""
    sample_sub = data["sample_sub"]
    if sample_sub is None:
        log.error("No sample submission file found")
        return None

    # Parse submission IDs
    ids = sample_sub["ID"].str.split("_", expand=True)
    sub_df = pd.DataFrame({
        "ID": sample_sub["ID"],
        "Season": ids[0].astype(int),
        "TeamA": ids[1].astype(int),
        "TeamB": ids[2].astype(int),
    })
    sub_df["Gender"] = np.where(sub_df["TeamA"] < 2000, "M", "W")

    predictions = {}
    massey_snap = {}
    if data.get("m_massey") is not None:
        massey_snap = build_massey_snapshots(data["m_massey"], 2026)

    for gender in ["M", "W"]:
        prefix = "m" if gender == "M" else "w"
        reg_detail = data[f"{prefix}_reg_detail"]
        tourney = data[f"{prefix}_tourney"]
        seeds_df = data[f"{prefix}_seeds"]

        if reg_detail is None:
            continue

        seed_lookup = build_seed_lookup(seeds_df)
        gender_sub = sub_df[sub_df["Gender"] == gender]
        if len(gender_sub) == 0:
            continue

        sub_seasons = sorted(gender_sub["Season"].unique())
        max_sub_season = max(sub_seasons)
        log.info("Generating %s submission for seasons: %s", gender, sub_seasons)

        # Normalize games
        games_norm = _normalize_games(reg_detail)
        has_box = "FGM" in games_norm.columns
        feature_cols = get_feature_cols(has_box)

        # Compute Elo from compact results
        reg_compact = data[f"{prefix}_reg_compact"]
        elo_day, elo_snap = compute_elo_ratings(reg_compact, max_sub_season)

        # Build as-of features for training (with Elo)
        feat_df = build_as_of_features(games_norm, max_season=max_sub_season,
                                        elo_day=elo_day)

        # Build team snapshots for all submission seasons (with Elo)
        team_snaps_by_season = {}
        for season in sub_seasons:
            team_snaps_by_season[season] = build_team_snapshots(
                games_norm, season, elo_snap=elo_snap)

        # For each submission season, train model on all prior seasons and predict
        for pred_season in sub_seasons:
            min_train = reg_detail["Season"].min()
            max_train = pred_season - 1

            # Prepare training data
            X_train, y_train, w_train, meta_train, _ = prepare_training_data(
                feat_df, min_train, max_train, has_box,
                weight_neutral=weight_neutral, weight_recency=weight_recency,
            )

            if len(X_train) < 100:
                log.warning("  Insufficient training data for %s %d", gender, pred_season)
                season_sub = gender_sub[gender_sub["Season"] == pred_season]
                for _, row in season_sub.iterrows():
                    sa = seed_lookup.get((pred_season, row["TeamA"]), 8)
                    sb = seed_lookup.get((pred_season, row["TeamB"]), 8)
                    predictions[row["ID"]] = 1.0 / (1.0 + 10 ** (-(sb - sa) * 0.15))
                continue

            # Early-stopping split
            val_mask = meta_train["season"].values == max_train
            if val_mask.sum() > 100 and (~val_mask).sum() > 100:
                model = train_lgbm(
                    X_train[~val_mask], y_train[~val_mask], w_train[~val_mask],
                    feature_cols,
                    X_train[val_mask], y_train[val_mask], w_train[val_mask],
                )
            else:
                model = train_lgbm(X_train, y_train, w_train, feature_cols)

            # Temperature from historical tournaments
            if tourney is not None:
                hist_tourney = tourney[tourney["Season"] < pred_season]
                if len(hist_tourney) > 50:
                    # Quick temperature fit on last few tournament seasons
                    t_preds = []
                    t_labels = []
                    for t_season in sorted(hist_tourney["Season"].unique())[-5:]:
                        t_snaps = build_team_snapshots(games_norm, t_season,
                                                        elo_snap=elo_snap)
                        for _, g in hist_tourney[hist_tourney["Season"] == t_season].iterrows():
                            w_team, l_team = g["WTeamID"], g["LTeamID"]
                            if w_team < l_team:
                                tA, tB, lab = w_team, l_team, 1
                            else:
                                tA, tB, lab = l_team, w_team, 0
                            sA = t_snaps.get(tA)
                            sB = t_snaps.get(tB)
                            if sA and sB:
                                p = predict_tournament(model, feature_cols, sA, sB, has_box)
                                t_preds.append(p)
                                t_labels.append(lab)
                    if len(t_preds) > 30:
                        T = fit_temperature(np.array(t_preds), np.array(t_labels))
                    else:
                        T = 1.0
                else:
                    T = 1.0
            else:
                T = 1.0

            # Predict all matchups for this season
            team_snaps = team_snaps_by_season[pred_season]
            season_sub = gender_sub[gender_sub["Season"] == pred_season]

            teamA = season_sub["TeamA"].values
            teamB = season_sub["TeamB"].values
            n = len(season_sub)

            # Build feature matrix vectorized
            rows = []
            for i in range(n):
                tA, tB = teamA[i], teamB[i]
                snapA = team_snaps.get(tA)
                snapB = team_snaps.get(tB)

                if snapA is not None and snapB is not None:
                    feat = build_tournament_features(snapA, snapB, has_box)
                    rows.append([feat.get(c, 0.0) for c in feature_cols])
                else:
                    # Fallback
                    sa = seed_lookup.get((pred_season, tA), 8)
                    sb = seed_lookup.get((pred_season, tB), 8)
                    fallback_prob = 1.0 / (1.0 + 10 ** (-(sb - sa) * 0.15))
                    predictions[season_sub.iloc[i]["ID"]] = fallback_prob
                    rows.append(None)

            # Predict in batch
            valid_indices = [i for i, r in enumerate(rows) if r is not None]
            if valid_indices:
                X_sub = np.array([rows[i] for i in valid_indices], dtype=np.float32)
                raw_probs = model.predict(X_sub, num_iteration=model.best_iteration)
                cal_probs = temperature_scale(raw_probs, T)

                # Blend with seed prior
                for j, idx in enumerate(valid_indices):
                    tA, tB = teamA[idx], teamB[idx]
                    sa = seed_lookup.get((pred_season, tA), 8)
                    sb = seed_lookup.get((pred_season, tB), 8)
                    seed_prob = 1.0 / (1.0 + 10 ** ((sa - sb) * 0.15))
                    blended = BLEND_ALPHA * cal_probs[j] + (1 - BLEND_ALPHA) * seed_prob
                    sid = season_sub.iloc[idx]["ID"]
                    predictions[sid] = np.clip(blended, CLIP_LO, CLIP_HI)

        log.info("  %s predictions: %d", gender, sum(1 for k in predictions
                                                       if sub_df.loc[sub_df["ID"] == k, "Gender"].values[0] == gender
                                                       ) if False else "done")

    # Build final submission
    result = sample_sub.copy()
    result["Pred"] = result["ID"].map(predictions).fillna(0.5)

    assert len(result) == len(sample_sub), "Row count mismatch"
    assert result["Pred"].between(0, 1).all(), "Predictions out of range"

    out_path = OUTPUT_DIR / "submission_v31_game_level.csv"
    result.to_csv(out_path, index=False)
    log.info("Submission saved: %s (%d rows)", out_path, len(result))
    log.info("  Pred mean: %.4f | std: %.4f | min: %.4f | max: %.4f",
             result["Pred"].mean(), result["Pred"].std(),
             result["Pred"].min(), result["Pred"].max())
    return result


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="v3.1 Game-Level Model")
    parser.add_argument("--eval-only", action="store_true",
                        help="Run evaluation only")
    parser.add_argument("--submit-only", action="store_true",
                        help="Generate submission only")
    parser.add_argument("--v2-compare", action="store_true",
                        help="Also show 2022-2025 window")
    parser.add_argument("--wn", type=float, default=2.0,
                        help="Neutral-site weight (default: 2.0)")
    parser.add_argument("--wr", type=float, default=1.5,
                        help="Recency weight (default: 1.5)")
    args = parser.parse_args()

    log.info("=" * 70)
    log.info("v3.1 Game-Level Pairwise Probability Model")
    log.info("=" * 70)

    data = load_data()

    if args.submit_only:
        generate_submission(data, weight_neutral=args.wn, weight_recency=args.wr)
        log.info("\nDone.")
        return

    # Evaluation
    log.info("")
    log.info("=" * 70)
    log.info("EXPANDING-WINDOW EVALUATION (2008-2025)")
    log.info("=" * 70)

    combined_ll = 0
    combined_brier = 0
    combined_n = 0

    for gender in ["M", "W"]:
        log.info("=== %s Evaluation ===", gender)
        result = evaluate_expanding_window(
            data, gender, eval_start=2008, eval_end=2025,
            weight_neutral=args.wn, weight_recency=args.wr,
        )
        if result:
            combined_ll += result["overall_ll"] * result["total_games"]
            combined_brier += result["overall_brier"] * result["total_games"]
            combined_n += result["total_games"]

    if combined_n > 0:
        log.info("")
        log.info("COMBINED (M+W): LL=%.4f | Brier=%.4f | games=%d",
                 combined_ll / combined_n, combined_brier / combined_n, combined_n)

    if args.v2_compare:
        log.info("")
        log.info("=" * 70)
        log.info("v2 COMPARISON WINDOW (2022-2025)")
        log.info("=" * 70)

        v2_ll = 0
        v2_brier = 0
        v2_n = 0

        for gender in ["M", "W"]:
            log.info("=== %s Evaluation (2022-2025) ===", gender)
            result = evaluate_expanding_window(
                data, gender, eval_start=2022, eval_end=2025,
                weight_neutral=args.wn, weight_recency=args.wr,
            )
            if result:
                v2_ll += result["overall_ll"] * result["total_games"]
                v2_brier += result["overall_brier"] * result["total_games"]
                v2_n += result["total_games"]

        if v2_n > 0:
            log.info("v2 WINDOW COMBINED: LL=%.4f | Brier=%.4f",
                     v2_ll / v2_n, v2_brier / v2_n)

    log.info("\nDone.")


if __name__ == "__main__":
    main()
