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


# ═══════════════════════════════════════════════════════════════════════════════
# PART 1: PER-TEAM SEASON FEATURES
# ═══════════════════════════════════════════════════════════════════════════════

def _build_game_log(compact_results: pd.DataFrame) -> pd.DataFrame:
    """Convert compact results into a team-centric game log.

    Each row in compact results becomes TWO rows: one from the winner's
    perspective and one from the loser's perspective.

    Returns DataFrame with columns:
        Season, TeamID, OppID, Score, OppScore, Won, Loc, DayNum, NumOT
    """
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
    return pd.concat([w[cols], l[cols]], ignore_index=True)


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

    feature_cols = [
        "Season", "TeamID", "DetailGames",
        "eFGPct", "TORate", "ORBPct", "FTRate",
        "OppeFGPct", "OppTORate", "DRBPct", "OppFTRate",
        "TrueShootPct", "ThreePtRate", "AstRate", "Tempo",
        "NetEff", "OPpg",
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
    tourney_teams = set()
    coach_history: dict = {}  # CoachName -> {"appearances": int, "wins": int, "losses": int}

    seasons = sorted(coach_df["Season"].unique())
    feature_rows = []

    for season in seasons:
        # Get coaches for this season
        season_coaches = coach_df[coach_df["Season"] == season]

        for _, row in season_coaches.iterrows():
            coach = row["CoachName"]
            team_id = row["TeamID"]

            hist = coach_history.get(coach, {"appearances": 0, "wins": 0, "losses": 0})

            feature_rows.append({
                "Season": season,
                "TeamID": team_id,
                "CoachTourneyApps": hist["appearances"],
                "CoachTourneyWins": hist["wins"],
                "CoachTourneyWinPct": (
                    hist["wins"] / max(hist["wins"] + hist["losses"], 1)
                ),
            })

        # Update history with THIS season's tournament results
        if tourney_compact is not None:
            season_tourney = tourney_compact[tourney_compact["Season"] == season]
            season_coach_map = dict(zip(
                season_coaches["TeamID"], season_coaches["CoachName"]
            ))

            # Track which teams appeared in tourney
            tourney_team_ids = set(season_tourney["WTeamID"]) | set(season_tourney["LTeamID"])
            for tid in tourney_team_ids:
                coach = season_coach_map.get(tid)
                if coach:
                    if coach not in coach_history:
                        coach_history[coach] = {"appearances": 0, "wins": 0, "losses": 0}
                    coach_history[coach]["appearances"] += 1

            # Count wins and losses
            for _, game in season_tourney.iterrows():
                w_coach = season_coach_map.get(game["WTeamID"])
                l_coach = season_coach_map.get(game["LTeamID"])
                if w_coach:
                    if w_coach not in coach_history:
                        coach_history[w_coach] = {"appearances": 0, "wins": 0, "losses": 0}
                    coach_history[w_coach]["wins"] += 1
                if l_coach:
                    if l_coach not in coach_history:
                        coach_history[l_coach] = {"appearances": 0, "wins": 0, "losses": 0}
                    coach_history[l_coach]["losses"] += 1

    return pd.DataFrame(feature_rows)


# ═══════════════════════════════════════════════════════════════════════════════
# PART 2: BUILD COMPLETE TEAM FEATURE TABLE
# ═══════════════════════════════════════════════════════════════════════════════

def build_team_features(
    ds: DataStore,
    cfg: FeatureConfig,
    gender: str = "M",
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
    if detailed is not None and not detailed.empty:
        detail_feats = compute_detailed_stats(detailed)
        features = features.merge(detail_feats, on=["Season", "TeamID"], how="left")
        logger.info("  + Detailed efficiency stats (%d rows)", len(detail_feats))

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

    # Also keep raw features for both teams (models can learn interactions)
    X = pd.concat([
        merged[[f"A_{c}" for c in feature_cols]].rename(
            columns={f"A_{c}": f"A_{c}" for c in feature_cols}
        ),
        merged[[f"B_{c}" for c in feature_cols]].rename(
            columns={f"B_{c}": f"B_{c}" for c in feature_cols}
        ),
        diff_df,
    ], axis=1)

    y = merged["Result"]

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

    return X, y, seasons_aligned


def create_prediction_pairs(
    team_features: pd.DataFrame,
    sample_submission: pd.DataFrame,
    season: int = CURRENT_SEASON,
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
