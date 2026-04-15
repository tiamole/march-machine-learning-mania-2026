"""
Feature Engine — March Machine Learning Mania 2026
===================================================
Computes per-team season-level features and pairwise matchup features
for training and prediction. Implements the Four Factors of Basketball
Success, strength of schedule, momentum, and ranking-based features.
"""

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from config import (
    PipelineConfig, FeatureConfig, CURRENT_SEASON,
    MEN_DETAILED_START, WOMEN_DETAILED_START,
)
from data_loader import DataStore, parse_seed
from elo_engine import build_elo_features
from oracle import SeedMatchupOracle

logger = logging.getLogger(__name__)

# Cache for game logs to avoid rebuilding 3x per gender
_game_log_cache: dict = {}
_detailed_game_log_cache: dict = {}


# ═══════════════════════════════════════════════════════════════════════════════
# PART 1: PER-TEAM SEASON FEATURES
# ═══════════════════════════════════════════════════════════════════════════════

def _build_game_log(compact_results: pd.DataFrame) -> pd.DataFrame:
    """Convert compact results into a team-centric game log.

    Each row in compact results becomes TWO rows: one from the winner's
    perspective and one from the loser's perspective.
    Uses a cache keyed by DataFrame identity to avoid rebuilding 3x.

    Returns DataFrame with columns:
        Season, TeamID, OppID, Score, OppScore, Won, Loc, DayNum, NumOT
    """
    cache_key = (len(compact_results), int(compact_results["Season"].iloc[0]),
                 int(compact_results["Season"].iloc[-1]),
                 int(compact_results["WTeamID"].iloc[0]))
    if cache_key in _game_log_cache:
        return _game_log_cache[cache_key]
    # Winner rows
    w = compact_results.rename(columns={
        "WTeamID": "TeamID", "LTeamID": "OppID",
        "WScore": "Score", "LScore": "OppScore",
    }).copy()
    w["Won"] = 1
    w["Loc"] = w["WLoc"]

    # Loser rows
    l = compact_results.rename(columns={
        "LTeamID": "TeamID", "WTeamID": "OppID",
        "LScore": "Score", "WScore": "OppScore",
    }).copy()
    l["Won"] = 0
    # Flip location for losing team
    loc_map = {"H": "A", "A": "H", "N": "N"}
    l["Loc"] = compact_results["WLoc"].map(loc_map)

    cols = ["Season", "DayNum", "TeamID", "OppID", "Score", "OppScore",
            "Won", "Loc", "NumOT"]
    result = pd.concat([w[cols], l[cols]], ignore_index=True)
    _game_log_cache[cache_key] = result
    return result


def compute_basic_season_stats(compact_results: pd.DataFrame) -> pd.DataFrame:
    """Compute basic season-level statistics from compact results.

    Features: Games, Wins, Losses, WinPct, PPG, PPG_Allowed,
              PointDiff, PointDiffStd, HomeWinPct, AwayWinPct, NeutralWinPct,
              OTGames, AvgScoreMargin
    """
    gl = _build_game_log(compact_results)

    # Pre-compute margin column to avoid slow lambda lookups
    gl["Margin"] = gl["Score"] - gl["OppScore"]
    gl["OTFlag"] = (gl["NumOT"] > 0).astype(int)

    # Vectorized aggregates (no lambdas)
    basic = gl.groupby(["Season", "TeamID"]).agg(
        Games=("Won", "count"),
        Wins=("Won", "sum"),
        PPG=("Score", "mean"),
        PPG_Allowed=("OppScore", "mean"),
        PointDiff=("Margin", "mean"),
        PointDiffStd=("Margin", "std"),
        AvgScoreMargin=("Margin", "mean"),
        OTGames=("OTFlag", "sum"),
    ).reset_index()

    basic["Losses"] = basic["Games"] - basic["Wins"]
    basic["WinPct"] = basic["Wins"] / basic["Games"]

    # v2.6 F1: Pythagorean Win Expectation (n=11.5 for college basketball, Dean Oliver)
    # More predictive than actual WinPct because it regresses out luck
    basic["PythagWin"] = np.where(
        (basic["PPG"] ** 11.5 + basic["PPG_Allowed"] ** 11.5) > 0,
        basic["PPG"] ** 11.5 / (basic["PPG"] ** 11.5 + basic["PPG_Allowed"] ** 11.5),
        0.5
    )

    # v2.6 F2: Close-game performance (margin <= 5) — tournament proxy
    gl["CloseGame"] = (gl["Margin"].abs() <= 5).astype(int)
    close_stats = gl[gl["CloseGame"] == 1].groupby(["Season", "TeamID"]).agg(
        CloseWinPct=("Won", "mean"),
        CloseGames=("Won", "count"),
    ).reset_index()
    basic = basic.merge(close_stats, on=["Season", "TeamID"], how="left")
    basic["CloseWinPct"] = basic["CloseWinPct"].fillna(0.5)
    basic["CloseGames"] = basic["CloseGames"].fillna(0).astype(int)

    # Location-specific win rates
    for loc_label, loc_code in [("Home", "H"), ("Away", "A"), ("Neutral", "N")]:
        loc_games = gl[gl["Loc"] == loc_code].groupby(["Season", "TeamID"]).agg(
            loc_games=("Won", "count"),
            loc_wins=("Won", "sum"),
        ).reset_index()
        loc_games[f"{loc_label}WinPct"] = np.where(
            loc_games["loc_games"] > 0,
            loc_games["loc_wins"] / loc_games["loc_games"],
            0.5
        )
        basic = basic.merge(
            loc_games[["Season", "TeamID", f"{loc_label}WinPct"]],
            on=["Season", "TeamID"], how="left"
        )
        basic[f"{loc_label}WinPct"] = basic[f"{loc_label}WinPct"].fillna(0.5)

    return basic


def compute_momentum(compact_results: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """Compute end-of-season momentum (last N games win rate & scoring trend).

    Uses vectorized tail-per-group via cumcount for performance.
    """
    gl = _build_game_log(compact_results)
    gl = gl.sort_values(["Season", "TeamID", "DayNum"])

    # Compute margin vectorized
    gl["Margin"] = gl["Score"] - gl["OppScore"]

    # Reverse cumcount: 0 = last game, 1 = second-to-last, etc.
    gl["_rev_rank"] = gl.groupby(["Season", "TeamID"]).cumcount(ascending=False)

    # Select only the last `window` games per team-season
    last_n = gl[gl["_rev_rank"] < window]

    # Vectorized aggregation
    momentum = last_n.groupby(["Season", "TeamID"]).agg(
        Last10WinPct=("Won", "mean"),
        Last10PPG=("Score", "mean"),
        Last10PPG_Allowed=("OppScore", "mean"),
        Last10PointDiff=("Margin", "mean"),
    ).reset_index()

    return momentum


def compute_strength_of_schedule(compact_results: pd.DataFrame) -> pd.DataFrame:
    """Compute strength of schedule based on opponents' win percentages."""
    gl = _build_game_log(compact_results)

    # First compute each team's win%
    team_winpct = gl.groupby(["Season", "TeamID"])["Won"].mean().reset_index()
    team_winpct.columns = ["Season", "TeamID", "WinPct"]

    # Then for each team, compute average opponent win%
    opp_data = gl[["Season", "TeamID", "OppID"]].merge(
        team_winpct.rename(columns={"TeamID": "OppID", "WinPct": "OppWinPct"}),
        on=["Season", "OppID"], how="left"
    )

    sos = opp_data.groupby(["Season", "TeamID"])["OppWinPct"].mean().reset_index()
    sos.columns = ["Season", "TeamID", "SOS"]

    # Also compute opponents' opponents' win% (2nd order SOS)
    opp_sos = opp_data.merge(
        sos.rename(columns={"TeamID": "OppID", "SOS": "OppSOS"}),
        on=["Season", "OppID"], how="left"
    )
    sos2 = opp_sos.groupby(["Season", "TeamID"])["OppSOS"].mean().reset_index()
    sos2.columns = ["Season", "TeamID", "SOS2"]

    return sos.merge(sos2, on=["Season", "TeamID"], how="left")


def compute_detailed_stats(detailed_results: pd.DataFrame) -> pd.DataFrame:
    """Compute advanced efficiency stats from detailed box scores.

    Implements Dean Oliver's Four Factors:
    1. Effective FG% (eFG%)
    2. Turnover Rate (TO%)
    3. Offensive Rebound Rate (ORB%)
    4. Free Throw Rate (FTRate)

    Also computes: True Shooting %, Assist Rate, Block Rate, Steal Rate,
                   Tempo (estimated possessions), 3-point rate.
    """
    if detailed_results is None or detailed_results.empty:
        return pd.DataFrame()

    # Build detailed game log (winner perspective + loser perspective)
    stat_cols_w = ["WFGM", "WFGA", "WFGM3", "WFGA3", "WFTM", "WFTA",
                   "WOR", "WDR", "WAst", "WTO", "WStl", "WBlk", "WPF"]
    stat_cols_l = ["LFGM", "LFGA", "LFGM3", "LFGA3", "LFTM", "LFTA",
                   "LOR", "LDR", "LAst", "LTO", "LStl", "LBlk", "LPF"]
    base_names = ["FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA",
                  "OR", "DR", "Ast", "TO", "Stl", "Blk", "PF"]

    # Winner rows
    w_rename = {old: new for old, new in zip(stat_cols_w, base_names)}
    w_opp_rename = {old: f"Opp{new}" for old, new in zip(stat_cols_l, base_names)}
    w = detailed_results.rename(columns={
        "WTeamID": "TeamID", "LTeamID": "OppID",
        "WScore": "Score", "LScore": "OppScore",
        **w_rename, **w_opp_rename
    }).copy()

    # Loser rows
    l_rename = {old: new for old, new in zip(stat_cols_l, base_names)}
    l_opp_rename = {old: f"Opp{new}" for old, new in zip(stat_cols_w, base_names)}
    l = detailed_results.rename(columns={
        "LTeamID": "TeamID", "WTeamID": "OppID",
        "LScore": "Score", "WScore": "OppScore",
        **l_rename, **l_opp_rename
    }).copy()

    keep_cols = (["Season", "DayNum", "TeamID", "OppID", "Score", "OppScore"]
                 + base_names
                 + [f"Opp{n}" for n in base_names])
    gl = pd.concat([w[keep_cols], l[keep_cols]], ignore_index=True)

    # Estimate possessions (Dean Oliver formula)
    gl["Poss"] = (gl["FGA"] - gl["OR"] + gl["TO"]
                  + 0.475 * gl["FTA"])
    gl["OppPoss"] = (gl["OppFGA"] - gl["OppOR"] + gl["OppTO"]
                     + 0.475 * gl["OppFTA"])

    # Aggregate per season per team
    agg = gl.groupby(["Season", "TeamID"]).agg(
        FGM=("FGM", "sum"), FGA=("FGA", "sum"),
        FGM3=("FGM3", "sum"), FGA3=("FGA3", "sum"),
        FTM=("FTM", "sum"), FTA=("FTA", "sum"),
        OR=("OR", "sum"), DR=("DR", "sum"),
        Ast=("Ast", "sum"), TO=("TO", "sum"),
        Stl=("Stl", "sum"), Blk=("Blk", "sum"),
        PF=("PF", "sum"),
        OppFGA=("OppFGA", "sum"), OppOR=("OppOR", "sum"),
        OppDR=("OppDR", "sum"), OppTO=("OppTO", "sum"),
        OppFTA=("OppFTA", "sum"), OppFGM=("OppFGM", "sum"),
        OppFGM3=("OppFGM3", "sum"), OppFGA3=("OppFGA3", "sum"),
        OppFTM=("OppFTM", "sum"),
        Poss=("Poss", "sum"), OppPoss=("OppPoss", "sum"),
        TotalScore=("Score", "sum"), TotalOppScore=("OppScore", "sum"),
        DetailGames=("Score", "count"),
    ).reset_index()

    # ─── Four Factors (Offense) ───────────────────────────────────────────
    agg["eFGPct"] = np.where(
        agg["FGA"] > 0,
        (agg["FGM"] + 0.5 * agg["FGM3"]) / agg["FGA"],
        0.0
    )
    agg["TORate"] = np.where(
        agg["Poss"] > 0,
        agg["TO"] / agg["Poss"],
        0.0
    )
    agg["ORBPct"] = np.where(
        (agg["OR"] + agg["OppDR"]) > 0,
        agg["OR"] / (agg["OR"] + agg["OppDR"]),
        0.0
    )
    agg["FTRate"] = np.where(
        agg["FGA"] > 0,
        agg["FTM"] / agg["FGA"],
        0.0
    )

    # ─── Four Factors (Defense — opponent's stats) ────────────────────────
    agg["OppeFGPct"] = np.where(
        agg["OppFGA"] > 0,
        (agg["OppFGM"] + 0.5 * agg["OppFGM3"]) / agg["OppFGA"],
        0.0
    )
    agg["OppTORate"] = np.where(
        agg["OppPoss"] > 0,
        agg["OppTO"] / agg["OppPoss"],
        0.0
    )
    agg["DRBPct"] = np.where(
        (agg["DR"] + agg["OppOR"]) > 0,
        agg["DR"] / (agg["DR"] + agg["OppOR"]),
        0.0
    )
    agg["OppFTRate"] = np.where(
        agg["OppFGA"] > 0,
        agg["OppFTM"] / agg["OppFGA"],
        0.0
    )

    # ─── Additional Advanced Stats ────────────────────────────────────────
    agg["TrueShootPct"] = np.where(
        (2 * (agg["FGA"] + 0.44 * agg["FTA"])) > 0,
        agg["TotalScore"] / (2 * (agg["FGA"] + 0.44 * agg["FTA"])),
        0.0
    )
    agg["ThreePtRate"] = np.where(
        agg["FGA"] > 0,
        agg["FGA3"] / agg["FGA"],
        0.0
    )
    agg["AstRate"] = np.where(
        agg["FGM"] > 0,
        agg["Ast"] / agg["FGM"],
        0.0
    )
    agg["Tempo"] = np.where(
        agg["DetailGames"] > 0,
        agg["Poss"] / agg["DetailGames"],
        0.0
    )
    agg["OPpg"] = np.where(
        agg["DetailGames"] > 0,
        agg["TotalOppScore"] / agg["DetailGames"],
        0.0
    )

    # Net efficiency
    agg["NetEff"] = agg["eFGPct"] - agg["OppeFGPct"]

    # v2.6 F3: Per-possession efficiency (KenPom core metric)
    # Offensive Rating = points scored per 100 possessions
    # Defensive Rating = points allowed per 100 possessions
    agg["OffRtg"] = np.where(
        agg["Poss"] > 0,
        agg["TotalScore"] / agg["Poss"] * 100,
        0.0
    )
    agg["DefRtg"] = np.where(
        agg["OppPoss"] > 0,
        agg["TotalOppScore"] / agg["OppPoss"] * 100,
        0.0
    )
    agg["NetRtg"] = agg["OffRtg"] - agg["DefRtg"]

    # v2.6 F4: Steal and Block rates (missed in previous versions)
    agg["StlRate"] = np.where(
        agg["OppPoss"] > 0,
        agg["Stl"] / agg["OppPoss"],
        0.0
    )
    agg["BlkRate"] = np.where(
        agg["OppFGA"] > 0,
        agg["Blk"] / agg["OppFGA"],
        0.0
    )

    feature_cols = [
        "Season", "TeamID", "DetailGames",
        "eFGPct", "TORate", "ORBPct", "FTRate",
        "OppeFGPct", "OppTORate", "DRBPct", "OppFTRate",
        "TrueShootPct", "ThreePtRate", "AstRate", "Tempo",
        "NetEff", "OPpg",
        "OffRtg", "DefRtg", "NetRtg",     # v2.6 F3: per-possession efficiency
        "StlRate", "BlkRate",               # v2.6 F4: steal/block rates
    ]
    return agg[feature_cols]


def compute_seed_features(tourney_seeds: pd.DataFrame) -> pd.DataFrame:
    """Extract numeric seed and region from tournament seed strings."""
    if tourney_seeds is None or tourney_seeds.empty:
        return pd.DataFrame()

    seeds = tourney_seeds.copy()
    seeds["SeedNum"] = seeds["Seed"].apply(parse_seed)
    seeds["SeedRegion"] = seeds["Seed"].str[0]
    seeds["IsPlayIn"] = seeds["Seed"].str.len() > 3

    return seeds[["Season", "TeamID", "SeedNum", "IsPlayIn"]]


def compute_ranking_features(
    massey_ordinals: pd.DataFrame,
    cfg: FeatureConfig,
) -> pd.DataFrame:
    """Compute ranking-based features from Massey ordinals.

    Uses the final pre-tournament rankings (RankingDayNum = 133) and
    averages across top ranking systems.
    """
    if massey_ordinals is None or massey_ordinals.empty:
        return pd.DataFrame()

    mo = massey_ordinals.copy()

    # Use the latest available rankings per season
    latest = mo.groupby(["Season", "SystemName"])["RankingDayNum"].max().reset_index()
    latest.columns = ["Season", "SystemName", "MaxDay"]
    mo = mo.merge(latest, on=["Season", "SystemName"])
    mo = mo[mo["RankingDayNum"] == mo["MaxDay"]]

    # Filter to priority systems if available
    priority = cfg.priority_systems
    available_systems = mo["SystemName"].unique()
    use_systems = [s for s in priority if s in available_systems]

    if len(use_systems) < 5:
        # Fall back to most common systems
        system_counts = mo["SystemName"].value_counts()
        use_systems = system_counts.head(cfg.top_ranking_systems).index.tolist()

    mo_filtered = mo[mo["SystemName"].isin(use_systems)]

    # Aggregate rankings per team per season
    rank_features = mo_filtered.groupby(["Season", "TeamID"]).agg(
        AvgRank=("OrdinalRank", "mean"),
        BestRank=("OrdinalRank", "min"),
        WorstRank=("OrdinalRank", "max"),
        RankStd=("OrdinalRank", "std"),
        NumRankingSystems=("SystemName", "nunique"),
    ).reset_index()

    rank_features["RankStd"] = rank_features["RankStd"].fillna(0)

    return rank_features


def compute_conference_strength(
    compact_results: pd.DataFrame,
    team_conferences: pd.DataFrame,
) -> pd.DataFrame:
    """Compute conference-level strength metrics."""
    if team_conferences is None or team_conferences.empty:
        return pd.DataFrame()

    gl = _build_game_log(compact_results)

    # Get each team's win%
    team_wp = gl.groupby(["Season", "TeamID"])["Won"].mean().reset_index()
    team_wp.columns = ["Season", "TeamID", "TeamWinPct"]

    # Merge with conference
    conf = team_conferences.merge(team_wp, on=["Season", "TeamID"], how="left")

    # Average win% per conference per season
    conf_strength = conf.groupby(["Season", "ConfAbbrev"])["TeamWinPct"].agg(
        ConfAvgWinPct="mean",
        ConfMedianWinPct="median",
        ConfNumTeams="count",
    ).reset_index()

    # Merge back to get each team's conference strength
    team_conf_strength = team_conferences.merge(
        conf_strength, on=["Season", "ConfAbbrev"], how="left"
    )[["Season", "TeamID", "ConfAvgWinPct", "ConfMedianWinPct"]]

    return team_conf_strength


def _compute_coach_features(
    coaches: pd.DataFrame,
    tourney_compact: pd.DataFrame,
) -> pd.DataFrame:
    """Compute coach-level tournament experience features.

    Novel feature: Captures coaching pedigree as a predictive signal.
    Coaches with more tournament experience tend to prepare teams better
    for the unique pressure of March Madness.

    Features:
    - CoachTourneyAppearances: How many times this coach has been in the tournament
    - CoachTourneyWins: Total tournament wins for this coach
    - CoachTourneyWinPct: Tournament win percentage
    """
    if coaches is None or coaches.empty or tourney_compact is None:
        return pd.DataFrame()

    # Get coach per team per season
    coach_df = coaches[["Season", "TeamID", "CoachName"]].copy()

    # Count historical tournament appearances and wins per coach
    # For each season, only count PRIOR seasons' experience
    # Vectorized approach: build cumulative stats via merge, no iterrows
    coach_history: dict = {}  # CoachName -> {"appearances": int, "wins": int, "losses": int}

    seasons = sorted(coach_df["Season"].unique())
    feature_rows = []

    for season in seasons:
        # Get coaches for this season — use vectorized operations
        season_coaches = coach_df[coach_df["Season"] == season]

        # Build feature rows in bulk using list comprehension
        coach_names = season_coaches["CoachName"].values
        team_ids = season_coaches["TeamID"].values
        for coach, team_id in zip(coach_names, team_ids):
            hist = coach_history.get(coach)
            if hist is None:
                feature_rows.append({
                    "Season": season, "TeamID": team_id,
                    "CoachTourneyApps": 0, "CoachTourneyWins": 0,
                    "CoachTourneyWinPct": 0.0,
                })
            else:
                total = hist[1] + hist[2]
                feature_rows.append({
                    "Season": season, "TeamID": team_id,
                    "CoachTourneyApps": hist[0],
                    "CoachTourneyWins": hist[1],
                    "CoachTourneyWinPct": hist[1] / max(total, 1),
                })

        # Update history with THIS season's tournament results (vectorized)
        if tourney_compact is not None:
            season_tourney = tourney_compact[tourney_compact["Season"] == season]
            if not season_tourney.empty:
                season_coach_map = dict(zip(
                    season_coaches["TeamID"].values,
                    season_coaches["CoachName"].values,
                ))

                # Track tourney appearances in bulk
                tourney_team_ids = set(season_tourney["WTeamID"].values) | set(season_tourney["LTeamID"].values)
                for tid in tourney_team_ids:
                    coach = season_coach_map.get(tid)
                    if coach:
                        if coach not in coach_history:
                            coach_history[coach] = [0, 0, 0]  # [apps, wins, losses]
                        coach_history[coach][0] += 1

                # Count wins/losses using numpy arrays (no iterrows)
                w_ids = season_tourney["WTeamID"].values
                l_ids = season_tourney["LTeamID"].values
                for w_id, l_id in zip(w_ids, l_ids):
                    w_coach = season_coach_map.get(w_id)
                    l_coach = season_coach_map.get(l_id)
                    if w_coach:
                        if w_coach not in coach_history:
                            coach_history[w_coach] = [0, 0, 0]
                        coach_history[w_coach][1] += 1
                    if l_coach:
                        if l_coach not in coach_history:
                            coach_history[l_coach] = [0, 0, 0]
                        coach_history[l_coach][2] += 1

    return pd.DataFrame(feature_rows)


# ═══════════════════════════════════════════════════════════════════════════════
# v2.26: ADVANCED FEATURE FAMILIES (Recency, Away/Neutral, SOS-Adjusted)
# ═══════════════════════════════════════════════════════════════════════════════

def _build_detailed_game_log(detailed_results: pd.DataFrame) -> pd.DataFrame:
    """Build per-game detailed log with per-game efficiency metrics.

    Each row in detailed results becomes TWO rows (winner + loser perspective).
    Adds per-game: Poss, OffRtg_g, DefRtg_g, NetRtg_g, eFGPct_g, TORate_g,
    ORBPct_g, FTRate_g, and defensive counterparts.

    Uses cache keyed by DataFrame shape to avoid rebuilding.
    """
    if detailed_results is None or detailed_results.empty:
        return pd.DataFrame()

    cache_key = (len(detailed_results), int(detailed_results["Season"].iloc[0]),
                 int(detailed_results["Season"].iloc[-1]))
    if cache_key in _detailed_game_log_cache:
        return _detailed_game_log_cache[cache_key]

    stat_cols_w = ["WFGM", "WFGA", "WFGM3", "WFGA3", "WFTM", "WFTA",
                   "WOR", "WDR", "WAst", "WTO", "WStl", "WBlk", "WPF"]
    stat_cols_l = ["LFGM", "LFGA", "LFGM3", "LFGA3", "LFTM", "LFTA",
                   "LOR", "LDR", "LAst", "LTO", "LStl", "LBlk", "LPF"]
    base_names = ["FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA",
                  "OR", "DR", "Ast", "TO", "Stl", "Blk", "PF"]

    # Winner rows
    w_rename = {old: new for old, new in zip(stat_cols_w, base_names)}
    w_opp_rename = {old: f"Opp{new}" for old, new in zip(stat_cols_l, base_names)}
    w = detailed_results.rename(columns={
        "WTeamID": "TeamID", "LTeamID": "OppID",
        "WScore": "Score", "LScore": "OppScore",
        **w_rename, **w_opp_rename
    }).copy()
    w["Won"] = 1
    w["Loc"] = w["WLoc"]

    # Loser rows
    l_rename = {old: new for old, new in zip(stat_cols_l, base_names)}
    l_opp_rename = {old: f"Opp{new}" for old, new in zip(stat_cols_w, base_names)}
    l = detailed_results.rename(columns={
        "LTeamID": "TeamID", "WTeamID": "OppID",
        "LScore": "Score", "WScore": "OppScore",
        **l_rename, **l_opp_rename
    }).copy()
    l["Won"] = 0
    loc_map = {"H": "A", "A": "H", "N": "N"}
    l["Loc"] = detailed_results["WLoc"].map(loc_map)

    keep_cols = (["Season", "DayNum", "TeamID", "OppID", "Score", "OppScore",
                  "Won", "Loc"]
                 + base_names + [f"Opp{n}" for n in base_names])
    gl = pd.concat([w[keep_cols], l[keep_cols]], ignore_index=True)

    # Per-game possessions (Dean Oliver formula)
    gl["Poss"] = gl["FGA"] - gl["OR"] + gl["TO"] + 0.475 * gl["FTA"]
    gl["OppPoss"] = gl["OppFGA"] - gl["OppOR"] + gl["OppTO"] + 0.475 * gl["OppFTA"]

    # Per-game efficiency metrics
    gl["OffRtg_g"] = np.where(gl["Poss"] > 0, gl["Score"] / gl["Poss"] * 100, 0.0)
    gl["DefRtg_g"] = np.where(gl["OppPoss"] > 0, gl["OppScore"] / gl["OppPoss"] * 100, 0.0)
    gl["NetRtg_g"] = gl["OffRtg_g"] - gl["DefRtg_g"]
    gl["Margin_g"] = gl["Score"] - gl["OppScore"]

    # Per-game Four Factors (offense)
    gl["eFGPct_g"] = np.where(
        gl["FGA"] > 0, (gl["FGM"] + 0.5 * gl["FGM3"]) / gl["FGA"], 0.0)
    gl["TORate_g"] = np.where(
        gl["Poss"] > 0, gl["TO"] / gl["Poss"], 0.0)
    gl["ORBPct_g"] = np.where(
        (gl["OR"] + gl["OppDR"]) > 0, gl["OR"] / (gl["OR"] + gl["OppDR"]), 0.0)
    gl["FTRate_g"] = np.where(
        gl["FGA"] > 0, gl["FTM"] / gl["FGA"], 0.0)

    # Per-game Four Factors (defense)
    gl["OppeFGPct_g"] = np.where(
        gl["OppFGA"] > 0,
        (gl["OppFGM"] + 0.5 * gl["OppFGM3"]) / gl["OppFGA"], 0.0)
    gl["OppTORate_g"] = np.where(
        gl["OppPoss"] > 0, gl["OppTO"] / gl["OppPoss"], 0.0)
    gl["DRBPct_g"] = np.where(
        (gl["DR"] + gl["OppOR"]) > 0, gl["DR"] / (gl["DR"] + gl["OppOR"]), 0.0)
    gl["OppFTRate_g"] = np.where(
        gl["OppFGA"] > 0, gl["OppFTM"] / gl["OppFGA"], 0.0)

    _detailed_game_log_cache[cache_key] = gl
    return gl


def compute_recency_weighted_stats(
    compact_results: pd.DataFrame,
    detailed_results: Optional[pd.DataFrame] = None,
    lam: float = 0.03,
    slim: bool = False,
) -> pd.DataFrame:
    """Compute exponentially recency-weighted season stats.

    Weight per game: w = exp(-λ * (max_DayNum_in_season - DayNum))
    Half-life ≈ ln(2)/λ ≈ 23 days for λ=0.03

    v2.26 Feature Family: *_rec (recency-weighted)

    From compact: WinPct_rec, Margin_rec, PPG_rec, PPG_Allowed_rec
    From detailed: OffRtg_rec, DefRtg_rec, NetRtg_rec, eFGPct_rec,
                   TORate_rec, ORBPct_rec, FTRate_rec,
                   OppeFGPct_rec, OppTORate_rec, DRBPct_rec, OppFTRate_rec
    """
    # --- Compact (basic) recency-weighted stats ---
    gl = _build_game_log(compact_results).copy()
    gl["Margin"] = gl["Score"] - gl["OppScore"]

    # Compute max DayNum per (Season, TeamID) = last game day
    max_days = gl.groupby(["Season", "TeamID"])["DayNum"].transform("max")
    gl["_weight"] = np.exp(-lam * (max_days - gl["DayNum"]))

    # Weighted products
    gl["_Won_w"] = gl["Won"] * gl["_weight"]
    gl["_Margin_w"] = gl["Margin"] * gl["_weight"]
    gl["_Score_w"] = gl["Score"] * gl["_weight"]
    gl["_OppScore_w"] = gl["OppScore"] * gl["_weight"]

    basic_rec = gl.groupby(["Season", "TeamID"]).agg(
        _w_sum=("_weight", "sum"),
        _Won_w=("_Won_w", "sum"),
        _Margin_w=("_Margin_w", "sum"),
        _Score_w=("_Score_w", "sum"),
        _OppScore_w=("_OppScore_w", "sum"),
    ).reset_index()

    basic_rec["WinPct_rec"] = basic_rec["_Won_w"] / basic_rec["_w_sum"]
    basic_rec["Margin_rec"] = basic_rec["_Margin_w"] / basic_rec["_w_sum"]
    basic_rec["PPG_rec"] = basic_rec["_Score_w"] / basic_rec["_w_sum"]
    basic_rec["PPG_Allowed_rec"] = basic_rec["_OppScore_w"] / basic_rec["_w_sum"]

    result = basic_rec[["Season", "TeamID",
                        "WinPct_rec", "Margin_rec", "PPG_rec", "PPG_Allowed_rec"]]

    # --- Detailed recency-weighted stats ---
    if detailed_results is not None and not detailed_results.empty:
        dgl = _build_detailed_game_log(detailed_results)
        if not dgl.empty:
            dgl = dgl.copy()
            max_days_d = dgl.groupby(["Season", "TeamID"])["DayNum"].transform("max")
            dgl["_weight"] = np.exp(-lam * (max_days_d - dgl["DayNum"]))

            detail_metrics = [
                "OffRtg_g", "DefRtg_g", "NetRtg_g",
                "eFGPct_g", "TORate_g", "ORBPct_g", "FTRate_g",
                "OppeFGPct_g", "OppTORate_g", "DRBPct_g", "OppFTRate_g",
            ]

            # Compute weighted columns
            for m in detail_metrics:
                dgl[f"_{m}_w"] = dgl[m] * dgl["_weight"]

            agg_dict = {"_wt_sum": ("_weight", "sum")}
            for m in detail_metrics:
                agg_dict[m] = (f"_{m}_w", "sum")

            detail_rec = dgl.groupby(["Season", "TeamID"]).agg(**agg_dict).reset_index()

            # Compute weighted averages with _rec suffix
            rec_col_names = []
            for m in detail_metrics:
                rec_name = m.replace("_g", "_rec")
                detail_rec[rec_name] = detail_rec[m] / detail_rec["_wt_sum"]
                rec_col_names.append(rec_name)

            result = result.merge(
                detail_rec[["Season", "TeamID"] + rec_col_names],
                on=["Season", "TeamID"], how="left",
            )

    # v2.27: Slim mode — return only the 4 most predictive features
    if slim:
        slim_cols = ["Season", "TeamID", "WinPct_rec"]
        for c in ["OffRtg_rec", "DefRtg_rec", "NetRtg_rec"]:
            if c in result.columns:
                slim_cols.append(c)
        result = result[slim_cols]

    return result


def compute_away_neutral_stats(
    compact_results: pd.DataFrame,
    detailed_results: Optional[pd.DataFrame] = None,
    shrink_k: float = 5.0,
) -> pd.DataFrame:
    """Compute efficiency stats for away + neutral games only.

    Tournament games are played on neutral courts, so performance away
    from home is a better tournament proxy than overall stats.

    v2.26 Feature Family: *_AN (away + neutral)
    v2.28b: (1) Baselines for Off/DefRtg are now possession-weighted
            (100 * Σpts/Σposs) to match AN aggregation — previously
            used mean(OffRtg_g) which was a per-game mean mismatch.
            (2) NetRtg_AN derived as OffRtg_AN − DefRtg_AN after
            shrinkage to preserve identity — previously shrunk
            independently, breaking Off − Def = Net.

    From compact: WinPct_AN, Margin_AN, Games_AN
    From detailed: OffRtg_AN, DefRtg_AN, NetRtg_AN, eFGPct_AN, OppeFGPct_AN
    """
    # --- Compact (basic) away+neutral stats ---
    gl = _build_game_log(compact_results)
    gl_an = gl[gl["Loc"] != "H"].copy()

    if gl_an.empty:
        return pd.DataFrame(columns=["Season", "TeamID"])

    gl_an["Margin"] = gl_an["Score"] - gl_an["OppScore"]

    basic_an = gl_an.groupby(["Season", "TeamID"]).agg(
        Games_AN=("Won", "count"),
        WinPct_AN=("Won", "mean"),
        Margin_AN=("Margin", "mean"),
    ).reset_index()

    result = basic_an

    # --- Detailed away+neutral stats ---
    if detailed_results is not None and not detailed_results.empty:
        dgl = _build_detailed_game_log(detailed_results)
        if not dgl.empty:
            dgl_an = dgl[dgl["Loc"] != "H"].copy()

            if not dgl_an.empty:
                # Aggregate from per-game possessions for correct OffRtg/DefRtg
                agg_an = dgl_an.groupby(["Season", "TeamID"]).agg(
                    _Score_sum=("Score", "sum"),
                    _OppScore_sum=("OppScore", "sum"),
                    _Poss_sum=("Poss", "sum"),
                    _OppPoss_sum=("OppPoss", "sum"),
                    eFGPct_AN=("eFGPct_g", "mean"),
                    OppeFGPct_AN=("OppeFGPct_g", "mean"),
                ).reset_index()

                agg_an["OffRtg_AN"] = np.where(
                    agg_an["_Poss_sum"] > 0,
                    agg_an["_Score_sum"] / agg_an["_Poss_sum"] * 100, 0.0)
                agg_an["DefRtg_AN"] = np.where(
                    agg_an["_OppPoss_sum"] > 0,
                    agg_an["_OppScore_sum"] / agg_an["_OppPoss_sum"] * 100, 0.0)
                agg_an["NetRtg_AN"] = agg_an["OffRtg_AN"] - agg_an["DefRtg_AN"]

                result = result.merge(
                    agg_an[["Season", "TeamID",
                            "OffRtg_AN", "DefRtg_AN", "NetRtg_AN",
                            "eFGPct_AN", "OppeFGPct_AN"]],
                    on=["Season", "TeamID"], how="left",
                )

    # v2.27: Min-sample shrinkage — blend AN stats toward all-games baselines
    #   β = n / (n + k) where n = Games_AN, k = shrink_k
    #   When n is small, β→0 (pure all-games); when n is large, β→1 (pure AN)
    if shrink_k > 0 and "Games_AN" in result.columns:
        beta = result["Games_AN"] / (result["Games_AN"] + shrink_k)

        # Compact baselines
        gl_all = _build_game_log(compact_results)
        gl_all["Margin"] = gl_all["Score"] - gl_all["OppScore"]
        all_base = gl_all.groupby(["Season", "TeamID"]).agg(
            _wp=("Won", "mean"), _mg=("Margin", "mean"),
        ).reset_index()
        result = result.merge(all_base, on=["Season", "TeamID"], how="left")
        result["WinPct_AN"] = beta * result["WinPct_AN"] + (1 - beta) * result["_wp"].fillna(0.5)
        result["Margin_AN"] = beta * result["Margin_AN"] + (1 - beta) * result["_mg"].fillna(0.0)
        result.drop(columns=["_wp", "_mg"], inplace=True, errors="ignore")

        # Detailed baselines (if present)
        if detailed_results is not None and not detailed_results.empty:
            has_detail = any(c in result.columns for c in
                             ["OffRtg_AN", "DefRtg_AN", "NetRtg_AN"])
            if has_detail:
                dgl = _build_detailed_game_log(detailed_results)
                if not dgl.empty:
                    # v2.28b fix (1/2): possession-weighted baselines for
                    # Off/DefRtg to match AN aggregation (100 * Σpts/Σposs).
                    # Previously used mean(OffRtg_g) which is a per-game mean
                    # — inconsistent with possession-weighted AN numerator.
                    # eFGPct baselines stay as mean(per-game) since AN uses
                    # the same method; no mismatch there.
                    full_m = dgl.groupby(["Season", "TeamID"]).agg(
                        _Score_sum=("Score", "sum"),
                        _OppScore_sum=("OppScore", "sum"),
                        _Poss_sum=("Poss", "sum"),
                        _OppPoss_sum=("OppPoss", "sum"),
                        _efg=("eFGPct_g", "mean"),
                        _oef=("OppeFGPct_g", "mean"),
                    ).reset_index()
                    full_m["_off"] = np.where(
                        full_m["_Poss_sum"] > 0,
                        full_m["_Score_sum"] / full_m["_Poss_sum"] * 100, 0.0)
                    full_m["_def"] = np.where(
                        full_m["_OppPoss_sum"] > 0,
                        full_m["_OppScore_sum"] / full_m["_OppPoss_sum"] * 100, 0.0)
                    full_m = full_m[["Season", "TeamID",
                                     "_off", "_def", "_efg", "_oef"]]
                    result = result.merge(full_m, on=["Season", "TeamID"], how="left")

                    # v2.28b fix (2/2): shrink Off/Def/eFG/OppeFG only;
                    # then derive NetRtg_AN = Off - Def post-shrinkage
                    # to preserve the identity (previously shrunk independently).
                    _m = {"OffRtg_AN": "_off", "DefRtg_AN": "_def",
                          "eFGPct_AN": "_efg", "OppeFGPct_AN": "_oef"}
                    for an_c, all_c in _m.items():
                        if an_c in result.columns and all_c in result.columns:
                            result[an_c] = (beta * result[an_c]
                                            + (1 - beta) * result[all_c])
                    result.drop(columns=list(_m.values()),
                                inplace=True, errors="ignore")
                    # Recompute net from shrunk components
                    if "OffRtg_AN" in result.columns and "DefRtg_AN" in result.columns:
                        result["NetRtg_AN"] = (result["OffRtg_AN"]
                                               - result["DefRtg_AN"])

    return result


def compute_sos_adjusted_efficiency(
    detailed_stats: pd.DataFrame,
    compact_results: pd.DataFrame,
    alpha: float = 0.5,
    winsorize_pct: float = 0.01,
) -> pd.DataFrame:
    """Compute SOS-adjusted offensive and defensive ratings.

    One-step shrinkage correction (stable KenPom approximation):
      AdjOffRtg = OffRtg - α × (mean_OppDefRtg − league_avg_DefRtg)
      AdjDefRtg = DefRtg - α × (mean_OppOffRtg − league_avg_OffRtg)

    If opponent defenses are weaker than average (high OppDefRtg), the
    team's OffRtg is adjusted downward — they scored against soft defenses.
    If opponent offenses are stronger than average, their DefRtg is
    adjusted downward (improved) — they held good offenses in check.

    v2.26 Feature Family: *_adj (SOS-adjusted)
    Features: AdjOffRtg, AdjDefRtg, AdjNetRtg
    """
    if detailed_stats is None or detailed_stats.empty:
        return pd.DataFrame(columns=["Season", "TeamID"])
    if "OffRtg" not in detailed_stats.columns:
        return pd.DataFrame(columns=["Season", "TeamID"])

    # Get raw efficiency per team
    team_eff = detailed_stats[["Season", "TeamID", "OffRtg", "DefRtg"]].copy()
    team_eff = team_eff.dropna(subset=["OffRtg", "DefRtg"])

    # Build opponent schedule from compact results
    gl = _build_game_log(compact_results)

    # For each team, compute average opponent OffRtg and DefRtg (only
    # opponents that have detailed stats — inner join drops the rest)
    opp_data = gl[["Season", "TeamID", "OppID"]].merge(
        team_eff.rename(columns={
            "TeamID": "OppID",
            "OffRtg": "OppOffRtg",
            "DefRtg": "OppDefRtg",
        }),
        on=["Season", "OppID"], how="inner",
    )

    opp_avg = opp_data.groupby(["Season", "TeamID"]).agg(
        MeanOppOffRtg=("OppOffRtg", "mean"),
        MeanOppDefRtg=("OppDefRtg", "mean"),
    ).reset_index()

    # League averages per season
    league_avg = team_eff.groupby("Season").agg(
        LeagueOffRtg=("OffRtg", "mean"),
        LeagueDefRtg=("DefRtg", "mean"),
    ).reset_index()

    # Merge and compute adjustments
    result = team_eff.merge(opp_avg, on=["Season", "TeamID"], how="left")
    result = result.merge(league_avg, on="Season", how="left")

    # One-step shrinkage correction
    result["AdjOffRtg"] = result["OffRtg"] - alpha * (
        result["MeanOppDefRtg"].fillna(result["LeagueDefRtg"]) - result["LeagueDefRtg"]
    )
    result["AdjDefRtg"] = result["DefRtg"] - alpha * (
        result["MeanOppOffRtg"].fillna(result["LeagueOffRtg"]) - result["LeagueOffRtg"]
    )
    result["AdjNetRtg"] = result["AdjOffRtg"] - result["AdjDefRtg"]

    # v2.27: Winsorize — clip extreme adjusted values per season (1st-99th pctl)
    if winsorize_pct > 0:
        for col in ["AdjOffRtg", "AdjDefRtg", "AdjNetRtg"]:
            for s in result["Season"].unique():
                mask = result["Season"] == s
                vals = result.loc[mask, col]
                if len(vals) > 2:
                    low = vals.quantile(winsorize_pct)
                    high = vals.quantile(1 - winsorize_pct)
                    result.loc[mask, col] = vals.clip(low, high)

    return result[["Season", "TeamID", "AdjOffRtg", "AdjDefRtg", "AdjNetRtg"]]


# ═══════════════════════════════════════════════════════════════════════════════
# PART 2: BUILD COMPLETE TEAM FEATURE TABLE
# ═══════════════════════════════════════════════════════════════════════════════

def build_team_features(
    ds: DataStore,
    cfg: FeatureConfig,
    gender: str = "M",
    feature_families: Optional[set] = None,
) -> pd.DataFrame:
    """Build the complete per-team, per-season feature table.

    Parameters
    ----------
    ds : DataStore
        Loaded competition data.
    cfg : FeatureConfig
        Feature engineering settings.
    gender : str
        'M' for men's or 'W' for women's.

    Returns
    -------
    pd.DataFrame
        Feature table indexed by (Season, TeamID).
    """
    logger.info("Building %s team features...", "Men's" if gender == "M" else "Women's")

    compact = ds.m_reg_compact if gender == "M" else ds.w_reg_compact
    detailed = ds.m_reg_detailed if gender == "M" else ds.w_reg_detailed
    seeds = ds.m_tourney_seeds if gender == "M" else ds.w_tourney_seeds
    conferences = ds.m_team_conferences if gender == "M" else ds.w_team_conferences

    if compact is None or compact.empty:
        logger.warning("No compact results found for %s", gender)
        return pd.DataFrame()

    # 1. Basic season stats
    features = compute_basic_season_stats(compact)
    logger.info("  Basic stats: %d rows", len(features))

    # 2. Momentum
    momentum = compute_momentum(compact, window=cfg.momentum_window)
    features = features.merge(momentum, on=["Season", "TeamID"], how="left")
    logger.info("  + Momentum features")

    # 3. Strength of schedule
    sos = compute_strength_of_schedule(compact)
    features = features.merge(sos, on=["Season", "TeamID"], how="left")
    logger.info("  + Strength of schedule")

    # 4. Detailed efficiency stats (if available)
    detail_feats = pd.DataFrame()
    if detailed is not None and not detailed.empty:
        detail_feats = compute_detailed_stats(detailed)
        features = features.merge(detail_feats, on=["Season", "TeamID"], how="left")
        logger.info("  + Detailed efficiency stats (%d rows)", len(detail_feats))

    # 4a. v2.27: Recency-weighted stats (controlled by feature_families)
    if feature_families is not None and "recency" in feature_families:
        rec_feats = compute_recency_weighted_stats(compact, detailed, slim=True)
        if not rec_feats.empty and len(rec_feats.columns) > 2:
            features = features.merge(rec_feats, on=["Season", "TeamID"], how="left")
            logger.info("  + v2.27 Recency-weighted stats (%d cols, slim)",
                        len(rec_feats.columns) - 2)

    # 4b. v2.28: Away + Neutral efficiency with min-sample shrinkage (k=5)
    if feature_families is not None and "away_neutral" in feature_families:
        an_feats = compute_away_neutral_stats(compact, detailed, shrink_k=5.0)
        if not an_feats.empty and len(an_feats.columns) > 2:
            features = features.merge(an_feats, on=["Season", "TeamID"], how="left")
            logger.info("  + v2.28 Away+Neutral stats (%d cols, shrink_k=5.0)",
                        len(an_feats.columns) - 2)

    # 4c. v2.27: SOS-adjusted efficiency with winsorization
    if feature_families is not None and "sos_adjust" in feature_families:
        if not detail_feats.empty:
            adj_feats = compute_sos_adjusted_efficiency(
                detail_feats, compact, winsorize_pct=0.01)
            if not adj_feats.empty and len(adj_feats.columns) > 2:
                features = features.merge(adj_feats, on=["Season", "TeamID"], how="left")
                logger.info("  + v2.27 SOS-adjusted efficiency "
                            "(AdjOffRtg, AdjDefRtg, AdjNetRtg, winsor=1%%)")

    # 5. Tournament seeds
    if seeds is not None and not seeds.empty:
        seed_feats = compute_seed_features(seeds)
        features = features.merge(seed_feats, on=["Season", "TeamID"], how="left")
        logger.info("  + Seed features")

    # 6. Rankings (men only)
    if gender == "M" and cfg.use_massey_ordinals and ds.m_massey_ordinals is not None:
        rank_feats = compute_ranking_features(ds.m_massey_ordinals, cfg)
        features = features.merge(rank_feats, on=["Season", "TeamID"], how="left")
        logger.info("  + Ranking features (%d rows)", len(rank_feats))

    # 7. Conference strength
    if conferences is not None:
        conf_feats = compute_conference_strength(compact, conferences)
        features = features.merge(conf_feats, on=["Season", "TeamID"], how="left")
        logger.info("  + Conference strength")

    # 8. Elo & Glicko-2 rating features (novel: MAEK-VCA engine)
    try:
        elo_feats = build_elo_features(ds, gender)
        if not elo_feats.empty:
            features = features.merge(elo_feats, on=["Season", "TeamID"], how="left")
            logger.info("  + Elo/Glicko-2 features (%d rows)", len(elo_feats))
    except Exception as e:
        logger.warning("  Elo features failed: %s", e)

    # 9. Seed-matchup historical win probabilities
    try:
        tourney_results = ds.m_tourney_compact if gender == "M" else ds.w_tourney_compact
        seeds_data = ds.m_tourney_seeds if gender == "M" else ds.w_tourney_seeds
        if tourney_results is not None and seeds_data is not None:
            seed_oracle = SeedMatchupOracle(prior_strength=2.0)
            seed_oracle.build_from_data(tourney_results, seeds_data)
            # Add historical upset rate per seed as a feature
            seed_feats_existing = features[features["SeedNum"].notna()].copy() if "SeedNum" in features.columns else pd.DataFrame()
            if not seed_feats_existing.empty:
                # Create seed-based features: historical win rate for each seed
                seed_win_rates = []
                for seed_num in range(1, 17):
                    total_wins = 0
                    total_games = 0
                    for (s_a, s_b), (wins, games) in seed_oracle._matchup_counts.items():
                        if s_a == seed_num:
                            total_wins += wins
                            total_games += games
                        elif s_b == seed_num:
                            total_wins += (games - wins)
                            total_games += games
                    rate = total_wins / max(total_games, 1)
                    seed_win_rates.append({"SeedNum": seed_num, "SeedHistWinRate": rate})
                seed_wr_df = pd.DataFrame(seed_win_rates)
                features = features.merge(seed_wr_df, on="SeedNum", how="left")
                logger.info("  + Seed matchup historical features")
    except Exception as e:
        logger.warning("  Seed matchup features failed: %s", e)

    # 10. Coach tournament experience (men only, data available)
    if gender == "M" and ds.m_coaches is not None:
        try:
            coach_feats = _compute_coach_features(ds.m_coaches, ds.m_tourney_compact)
            if not coach_feats.empty:
                features = features.merge(coach_feats, on=["Season", "TeamID"], how="left")
                logger.info("  + Coach tournament experience features")
        except Exception as e:
            logger.warning("  Coach features failed: %s", e)

    logger.info("Final %s feature table: %d rows × %d cols",
                gender, len(features), len(features.columns))

    return features


# ═══════════════════════════════════════════════════════════════════════════════
# v2.27: Feature Quality Diagnostics
# ═══════════════════════════════════════════════════════════════════════════════

def diagnose_feature_quality(
    men_feats: pd.DataFrame,
    women_feats: pd.DataFrame,
    config_name: str = "",
) -> None:
    """Log diagnostic stats for new v2.27 features per gender.

    Reports: missingness rate, mean, std, min, max, range.
    Used to detect systematic issues (sparse AN games for Women, etc.).
    """
    new_suffixes = ("_rec", "_AN", "_adj")
    special_cols = {"Games_AN", "AdjOffRtg", "AdjDefRtg", "AdjNetRtg"}

    for gender, feats in [("M", men_feats), ("W", women_feats)]:
        new_cols = [c for c in feats.columns
                    if any(c.endswith(s) for s in new_suffixes)
                    or c in special_cols]

        if not new_cols:
            logger.info("  [Diag %s %s] No new feature columns found", config_name, gender)
            continue

        n_seasons = feats["Season"].nunique()
        n_teams = len(feats)
        logger.info("  [Diag %s %s] %d new features, %d team-seasons, %d seasons",
                    config_name, gender, len(new_cols), n_teams, n_seasons)

        for col in sorted(new_cols):
            vals = feats[col]
            n_total = len(vals)
            n_nan = int(vals.isna().sum())
            pct_nan = 100 * n_nan / n_total if n_total > 0 else 0

            if n_nan < n_total:
                valid = vals.dropna()
                logger.info("    %-20s  nan=%5.1f%%  mean=%8.3f  std=%7.3f  "
                            "min=%8.3f  max=%8.3f",
                            col, pct_nan, valid.mean(), valid.std(),
                            valid.min(), valid.max())
            else:
                logger.info("    %-20s  nan=100.0%%  ALL MISSING", col)

        # Games_AN distribution (key sparsity indicator)
        if "Games_AN" in feats.columns:
            games_an = feats["Games_AN"].dropna()
            lt5 = int((games_an < 5).sum())
            lt10 = int((games_an < 10).sum())
            logger.info("    [Games_AN sparse]: <5 games: %d/%d (%.1f%%), "
                        "<10 games: %d/%d (%.1f%%)",
                        lt5, len(games_an), 100 * lt5 / max(len(games_an), 1),
                        lt10, len(games_an), 100 * lt10 / max(len(games_an), 1))


# ═══════════════════════════════════════════════════════════════════════════════
# PART 3: PAIRWISE MATCHUP FEATURES
# ═══════════════════════════════════════════════════════════════════════════════

def build_matchup_features(
    team_features: pd.DataFrame,
    team_a_id: str = "TeamA",
    team_b_id: str = "TeamB",
) -> pd.DataFrame:
    """Compute pairwise difference features for matchup prediction.

    Given a DataFrame with TeamA and TeamB columns (and Season), merge
    each team's features and compute differences (A − B).

    Parameters
    ----------
    team_features : pd.DataFrame
        Per-team feature table with Season, TeamID, and feature columns.
    team_a_id, team_b_id : str
        Column names for team A and team B IDs.

    Returns
    -------
    pd.DataFrame
        Matchup feature table with difference features.
    """
    # Identify numeric feature columns (exclude keys)
    key_cols = {"Season", "TeamID", "Games", "Wins", "Losses", "DetailGames",
                "IsPlayIn", "NumRankingSystems"}
    feature_cols = [
        c for c in team_features.columns
        if c not in key_cols and team_features[c].dtype in [np.float64, np.int64, float, int]
    ]

    return feature_cols


def create_training_data(
    ds: DataStore,
    team_features: pd.DataFrame,
    gender: str = "M",
    seasons: Optional[list] = None,
    diff_features_only: bool = True,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Create labeled training data from historical tournament results.

    Each tournament game becomes a training example:
    - Features: difference between TeamA and TeamB stats
    - Label: 1 if lower-ID team won, 0 otherwise

    Parameters
    ----------
    ds : DataStore
        Loaded competition data.
    team_features : pd.DataFrame
        Pre-computed per-team season features.
    gender : str
        'M' or 'W'.
    seasons : list, optional
        Specific seasons to include. If None, use all available.
    diff_features_only : bool
        If True, only use Diff_ features (A-B differences).
        Reduces feature count by ~66% and prevents overfitting.
        Set to False to include raw A_ and B_ features.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Binary labels (1 = lower-ID team won).
    seasons : pd.Series
        Season for each sample (aligned with X, y) for temporal CV.
    """
    tourney = ds.m_tourney_compact if gender == "M" else ds.w_tourney_compact
    if tourney is None or tourney.empty:
        return pd.DataFrame(), pd.Series(dtype=float)

    if seasons:
        tourney = tourney[tourney["Season"].isin(seasons)]

    # Use ONLY tournament games for training.
    # Regular-season performance is already captured in the team features;
    # training on tournament outcomes (with reg-season features) is the standard
    # and most effective approach for March Madness prediction.
    all_games = tourney

    # Standardize: TeamA = lower ID, TeamB = higher ID
    games = all_games.copy()
    games["TeamA"] = np.minimum(games["WTeamID"], games["LTeamID"])
    games["TeamB"] = np.maximum(games["WTeamID"], games["LTeamID"])
    games["Result"] = (games["WTeamID"] == games["TeamA"]).astype(int)

    # Merge team features for TeamA
    key_cols = {"Season", "TeamID"}
    feature_cols = [
        c for c in team_features.columns
        if c not in key_cols
        and c not in {"Games", "Wins", "Losses", "DetailGames", "IsPlayIn", "NumRankingSystems"}
        and team_features[c].dtype in [np.float64, np.int64, float, int]
    ]

    feat_a = team_features[["Season", "TeamID"] + feature_cols].rename(
        columns={c: f"A_{c}" for c in feature_cols}
    ).rename(columns={"TeamID": "TeamA"})

    feat_b = team_features[["Season", "TeamID"] + feature_cols].rename(
        columns={c: f"B_{c}" for c in feature_cols}
    ).rename(columns={"TeamID": "TeamB"})

    merged = games[["Season", "TeamA", "TeamB", "Result"]].merge(
        feat_a, on=["Season", "TeamA"], how="inner"
    ).merge(
        feat_b, on=["Season", "TeamB"], how="inner"
    )

    # Compute difference features (A - B)
    diff_cols = {}
    for c in feature_cols:
        diff_cols[f"Diff_{c}"] = merged[f"A_{c}"] - merged[f"B_{c}"]

    diff_df = pd.DataFrame(diff_cols)

    if diff_features_only:
        # Use ONLY difference features — reduces feature count by ~66%,
        # eliminates redundancy, and significantly reduces overfitting.
        # Tree models and logistic regression can learn the same patterns
        # from Diff_ alone since A-B captures the relative strength signal.
        X = diff_df
    else:
        # Keep raw features for both teams (models can learn interactions)
        X = pd.concat([
            merged[[f"A_{c}" for c in feature_cols]],
            merged[[f"B_{c}" for c in feature_cols]],
            diff_df,
        ], axis=1)

    y = merged["Result"]

    # Build matchup IDs: SSSS_XXXX_YYYY (standard Kaggle format)
    matchup_ids = (
        merged["Season"].astype(str) + "_"
        + merged["TeamA"].astype(str).str.zfill(4) + "_"
        + merged["TeamB"].astype(str).str.zfill(4)
    )

    # Drop rows with too many NaNs
    valid_mask = X.notna().sum(axis=1) >= (X.shape[1] * 0.5)
    X = X[valid_mask].reset_index(drop=True)
    y = y[valid_mask].reset_index(drop=True)

    # Fill remaining NaN with column median
    X = X.fillna(X.median())

    logger.info("Training data for %s: %d samples × %d features",
                gender, len(X), X.shape[1])

    # Return seasons aligned with rows for temporal CV
    seasons_aligned = merged["Season"][valid_mask].reset_index(drop=True)
    matchup_ids_aligned = matchup_ids[valid_mask].reset_index(drop=True)

    return X, y, seasons_aligned, matchup_ids_aligned


def create_prediction_pairs(
    team_features: pd.DataFrame,
    sample_submission: pd.DataFrame,
    season: int = CURRENT_SEASON,
    diff_features_only: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create feature matrix for all prediction pairs in the submission file.

    Parameters
    ----------
    team_features : pd.DataFrame
        Per-team season features (should include current season).
    sample_submission : pd.DataFrame
        Kaggle sample submission with ID column.
    season : int
        Season year to predict.

    Returns
    -------
    X_pred : pd.DataFrame
        Feature matrix for prediction.
    submission_template : pd.DataFrame
        Template with ID column for output.
    """
    # Parse submission IDs
    sub = sample_submission.copy()
    parts = sub["ID"].str.split("_", expand=True)
    sub["Season"] = parts[0].astype(int)
    sub["TeamA"] = parts[1].astype(int)
    sub["TeamB"] = parts[2].astype(int)

    sub = sub[sub["Season"] == season].copy()

    # Get features for this season
    season_feats = team_features[team_features["Season"] == season].copy()

    key_cols = {"Season", "TeamID"}
    feature_cols = [
        c for c in season_feats.columns
        if c not in key_cols
        and c not in {"Games", "Wins", "Losses", "DetailGames", "IsPlayIn", "NumRankingSystems"}
        and season_feats[c].dtype in [np.float64, np.int64, float, int]
    ]

    feat_a = season_feats[["Season", "TeamID"] + feature_cols].rename(
        columns={c: f"A_{c}" for c in feature_cols}
    ).rename(columns={"TeamID": "TeamA"})

    feat_b = season_feats[["Season", "TeamID"] + feature_cols].rename(
        columns={c: f"B_{c}" for c in feature_cols}
    ).rename(columns={"TeamID": "TeamB"})

    merged = sub[["ID", "Season", "TeamA", "TeamB"]].merge(
        feat_a, on=["Season", "TeamA"], how="left"
    ).merge(
        feat_b, on=["Season", "TeamB"], how="left"
    )

    # Compute difference features
    diff_cols = {}
    for c in feature_cols:
        diff_cols[f"Diff_{c}"] = merged[f"A_{c}"] - merged[f"B_{c}"]

    diff_df = pd.DataFrame(diff_cols)

    if diff_features_only:
        X_pred = diff_df
    else:
        X_pred = pd.concat([
            merged[[f"A_{c}" for c in feature_cols]],
            merged[[f"B_{c}" for c in feature_cols]],
            diff_df,
        ], axis=1)

    # Fill NaN with 0 (teams without features get neutral prediction)
    X_pred = X_pred.fillna(0)

    submission_template = merged[["ID"]].copy()

    logger.info("Prediction pairs: %d matchups × %d features",
                len(X_pred), X_pred.shape[1])

    return X_pred, submission_template
