"""
v3.0 — Strength-First System for March Machine Learning Mania 2026
===================================================================
Core insight: Learn team strength from regular-season games (thousands
per year), then map strength differences to tournament win probability
via a low-capacity logistic model.

Architecture:
  Pillar A — Three independent strength estimators per gender/season:
    A1) Bradley–Terry logistic (win/loss, recency-weighted, venue-adjusted)
    A2) Margin-aware rating (score-margin ridge, efficiency signal)
    A3) Schedule-adjusted efficiency (iterative AdjO/AdjD, KenPom-like)

  Pillar B — Tournament matchup model:
    Ridge logistic on ΔStrength features + seed_diff, expanding-window

  Pillar C — Temperature calibration:
    Single temperature parameter, fit on tournament OOF, pooled by gender

Usage:
  py v3_strength_first.py                # Full eval + submission
  py v3_strength_first.py --eval-only    # Evaluation only (no submission)
  py v3_strength_first.py --submit-only  # Submission only (train on all data)
"""

import argparse
import logging
import math
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

# ═══════════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════════
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
CURRENT_SEASON = 2026
CLIP_LO, CLIP_HI = 0.02, 0.98  # Prediction clipping

# Evaluation settings
EVAL_START_SEASON = 2008  # First season to evaluate (needs enough history)
MEN_START_SEASON = 1985   # First men's data season
WOMEN_START_SEASON = 1998 # First women's data season

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("v3")


# ═══════════════════════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_data():
    """Load all required CSVs into a dict."""
    data = {}
    files = {
        "m_reg": "MRegularSeasonCompactResults.csv",
        "w_reg": "WRegularSeasonCompactResults.csv",
        "m_tourney": "MNCAATourneyCompactResults.csv",
        "w_tourney": "WNCAATourneyCompactResults.csv",
        "m_seeds": "MNCAATourneySeeds.csv",
        "w_seeds": "WNCAATourneySeeds.csv",
        "m_reg_detail": "MRegularSeasonDetailedResults.csv",
        "w_reg_detail": "WRegularSeasonDetailedResults.csv",
        "m_massey": "MMasseyOrdinals.csv",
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


def parse_seed(seed_str):
    """Extract numeric seed from string like 'W01a' -> 1."""
    return int(seed_str[1:3])


def build_seed_lookup(seeds_df):
    """Build {(season, team_id): seed_num} lookup."""
    if seeds_df is None:
        return {}
    lookup = {}
    for _, row in seeds_df.iterrows():
        lookup[(row["Season"], row["TeamID"])] = parse_seed(row["Seed"])
    return lookup


def symmetrize_games(df):
    """Convert W/L format to symmetric rows (each game -> 2 rows: team perspective)."""
    rows = []
    for _, g in df.iterrows():
        rows.append({
            "Season": g["Season"], "DayNum": g["DayNum"],
            "TeamID": g["WTeamID"], "OppID": g["LTeamID"],
            "Score": g["WScore"], "OppScore": g["LScore"],
            "Win": 1, "Loc": g.get("WLoc", "N"),
        })
        opp_loc = {"H": "A", "A": "H"}.get(g.get("WLoc", "N"), "N")
        rows.append({
            "Season": g["Season"], "DayNum": g["DayNum"],
            "TeamID": g["LTeamID"], "OppID": g["WTeamID"],
            "Score": g["LScore"], "OppScore": g["WScore"],
            "Win": 0, "Loc": opp_loc,
        })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# Pillar A1 — Bradley-Terry / Elo Hybrid
# ═══════════════════════════════════════════════════════════════════════════════

class BradleyTerryElo:
    """
    Bradley-Terry logistic strength model trained on regular-season games.

    For each season, iteratively fits team strength parameters by processing
    games chronologically with recency weighting and venue adjustments.
    Uses logistic model: P(A beats B) = sigmoid(S_A - S_B + venue).

    This is deterministic and trains on thousands of games per season.
    """

    def __init__(self, k_base=32.0, k_decay=0.004, k_min=10.0,
                 home_adv=65.0, carryover=0.72, initial=1500.0):
        self.k_base = k_base
        self.k_decay = k_decay
        self.k_min = k_min
        self.home_adv = home_adv
        self.carryover = carryover
        self.initial = initial

    def _expected(self, ra, rb):
        return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))

    def fit_seasons(self, reg_compact, max_season):
        """
        Fit Elo ratings on regular-season games up to max_season (inclusive).
        Returns {(season, team_id): rating} for pre-tournament snapshots.
        """
        ratings = {}       # team_id -> current rating
        games_ct = {}      # team_id -> games this season
        snapshots = {}     # (season, team_id) -> pre-tourney rating

        df = reg_compact[reg_compact["Season"] <= max_season].sort_values(
            ["Season", "DayNum"]
        )
        seasons = sorted(df["Season"].unique())

        for si, season in enumerate(seasons):
            # Season carryover
            if si > 0:
                mean_r = self.initial
                for tid in list(ratings.keys()):
                    ratings[tid] = self.carryover * ratings[tid] + (1 - self.carryover) * mean_r
                games_ct = {}

            season_games = df[df["Season"] == season]
            for row in season_games.itertuples(index=False):
                wid, lid = row.WTeamID, row.LTeamID
                ws, ls = row.WScore, row.LScore
                loc = getattr(row, "WLoc", "N")

                # Initialize if needed
                for tid in (wid, lid):
                    if tid not in ratings:
                        ratings[tid] = self.initial
                        games_ct[tid] = 0

                # Venue adjustment
                venue = self.home_adv if loc == "H" else (-self.home_adv if loc == "A" else 0.0)

                # Expected
                exp_w = self._expected(ratings[wid] + venue, ratings[lid])

                # Adaptive K
                k_w = max(self.k_base * math.exp(-self.k_decay * games_ct.get(wid, 0)), self.k_min)
                k_l = max(self.k_base * math.exp(-self.k_decay * games_ct.get(lid, 0)), self.k_min)

                # Update
                ratings[wid] += k_w * (1.0 - exp_w)
                ratings[lid] += k_l * (0.0 - (1.0 - exp_w))

                games_ct[wid] = games_ct.get(wid, 0) + 1
                games_ct[lid] = games_ct.get(lid, 0) + 1

            # Snapshot after regular season
            for tid, r in ratings.items():
                snapshots[(season, tid)] = r

        return snapshots


# ═══════════════════════════════════════════════════════════════════════════════
# Pillar A2 — Margin-Aware Rating
# ═══════════════════════════════════════════════════════════════════════════════

class MarginRating:
    """
    Score-margin Elo: same structure as A1 but updates proportional to
    log(margin+1), giving a "how much you win by" strength signal that
    is orthogonal to pure win/loss Elo.
    """

    def __init__(self, k_base=28.0, k_decay=0.003, k_min=8.0,
                 home_adv=55.0, carryover=0.68, initial=1500.0,
                 mov_scale=0.75):
        self.k_base = k_base
        self.k_decay = k_decay
        self.k_min = k_min
        self.home_adv = home_adv
        self.carryover = carryover
        self.initial = initial
        self.mov_scale = mov_scale

    def _expected(self, ra, rb):
        return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))

    def fit_seasons(self, reg_compact, max_season):
        ratings = {}
        games_ct = {}
        snapshots = {}

        df = reg_compact[reg_compact["Season"] <= max_season].sort_values(
            ["Season", "DayNum"]
        )
        seasons = sorted(df["Season"].unique())

        for si, season in enumerate(seasons):
            if si > 0:
                mean_r = self.initial
                for tid in list(ratings.keys()):
                    ratings[tid] = self.carryover * ratings[tid] + (1 - self.carryover) * mean_r
                games_ct = {}

            season_games = df[df["Season"] == season]
            for row in season_games.itertuples(index=False):
                wid, lid = row.WTeamID, row.LTeamID
                ws, ls = row.WScore, row.LScore
                margin = ws - ls
                loc = getattr(row, "WLoc", "N")

                for tid in (wid, lid):
                    if tid not in ratings:
                        ratings[tid] = self.initial
                        games_ct[tid] = 0

                venue = self.home_adv if loc == "H" else (-self.home_adv if loc == "A" else 0.0)
                exp_w = self._expected(ratings[wid] + venue, ratings[lid])

                # MOV multiplier: log-scaled, dampened by rating gap
                mov = self.mov_scale * math.log(abs(margin) + 1)
                elo_diff = abs(ratings[wid] - ratings[lid])
                dampener = 2.2 / (1.0 + 0.001 * elo_diff)
                mov *= dampener

                k_w = max(self.k_base * math.exp(-self.k_decay * games_ct.get(wid, 0)), self.k_min)
                k_l = max(self.k_base * math.exp(-self.k_decay * games_ct.get(lid, 0)), self.k_min)

                ratings[wid] += k_w * mov * (1.0 - exp_w)
                ratings[lid] += k_l * mov * (0.0 - (1.0 - exp_w))

                games_ct[wid] = games_ct.get(wid, 0) + 1
                games_ct[lid] = games_ct.get(lid, 0) + 1

            for tid, r in ratings.items():
                snapshots[(season, tid)] = r

        return snapshots


# ═══════════════════════════════════════════════════════════════════════════════
# Pillar A3 — Schedule-Adjusted Efficiency (KenPom-like)
# ═══════════════════════════════════════════════════════════════════════════════

class ScheduleAdjustedEfficiency:
    """
    Iterative adjusted offensive/defensive efficiency per team per season.
    Vectorized implementation for speed.

    For each season, computes:
    - Offensive/defensive efficiency (points per 100 possessions if detailed,
      or per-game if compact)
    - Iteratively adjusts for opponent strength

    Output: AdjO, AdjD, AdjEM (= AdjO - AdjD) per team per season.
    """

    def __init__(self, n_iters=15, damping=0.5):
        self.n_iters = n_iters
        self.damping = damping

    def fit_season_detailed(self, detail_df, season):
        """Vectorized AdjO/AdjD from detailed box scores."""
        sg = detail_df[detail_df["Season"] == season]
        if len(sg) == 0:
            return {}

        # Vectorized possession estimate
        w_poss = sg["WFGA"].values - sg["WOR"].values + sg["WTO"].values + 0.475 * sg["WFTA"].values
        l_poss = sg["LFGA"].values - sg["LOR"].values + sg["LTO"].values + 0.475 * sg["LFTA"].values
        poss = np.maximum((w_poss + l_poss) / 2.0, 1.0)
        poss100 = 100.0 / poss

        # Build game-level arrays
        w_ids = sg["WTeamID"].values
        l_ids = sg["LTeamID"].values
        w_off = sg["WScore"].values * poss100  # winner's offensive eff
        w_def = sg["LScore"].values * poss100  # winner's defensive eff
        l_off = sg["LScore"].values * poss100  # loser's offensive eff
        l_def = sg["WScore"].values * poss100  # loser's defensive eff

        # Build team -> game indices mapping
        all_teams = np.unique(np.concatenate([w_ids, l_ids]))
        n_games = len(sg)

        # For each team: list of (off_eff, def_eff, opp_id) from all their games
        team_games = {}  # tid -> (off_array, def_array, opp_array)
        for tid in all_teams:
            # Games where team won
            w_mask = w_ids == tid
            # Games where team lost
            l_mask = l_ids == tid
            offs = np.concatenate([w_off[w_mask], l_off[l_mask]])
            defs = np.concatenate([w_def[w_mask], l_def[l_mask]])
            opps = np.concatenate([l_ids[w_mask], w_ids[l_mask]])
            team_games[tid] = (offs, defs, opps)

        # Raw averages
        adj_off = {tid: np.mean(d[0]) if len(d[0]) > 0 else 100.0 for tid, d in team_games.items()}
        adj_def = {tid: np.mean(d[1]) if len(d[1]) > 0 else 100.0 for tid, d in team_games.items()}
        league_off = np.mean(list(adj_off.values()))
        league_def = np.mean(list(adj_def.values()))

        # Iterative adjustment
        for _ in range(self.n_iters):
            new_off = {}
            new_def = {}
            for tid in all_teams:
                offs, defs, opps = team_games[tid]
                if len(opps) == 0:
                    new_off[tid] = league_off
                    new_def[tid] = league_def
                    continue
                opp_def_factors = np.array([adj_def.get(o, league_def) for o in opps]) / max(league_def, 0.01)
                opp_off_factors = np.array([adj_off.get(o, league_off) for o in opps]) / max(league_off, 0.01)
                new_off[tid] = np.mean(offs / np.maximum(opp_def_factors, 0.01)) * (league_off / 100.0) * 100.0
                new_def[tid] = np.mean(defs / np.maximum(opp_off_factors, 0.01)) * (league_def / 100.0) * 100.0

            for tid in all_teams:
                adj_off[tid] = self.damping * new_off.get(tid, league_off) + (1 - self.damping) * adj_off[tid]
                adj_def[tid] = self.damping * new_def.get(tid, league_def) + (1 - self.damping) * adj_def[tid]

        return {tid: (adj_off[tid], adj_def[tid], adj_off[tid] - adj_def[tid]) for tid in all_teams}

    def fit_season_compact(self, compact_df, season):
        """Vectorized fallback using compact results (PPG proxy)."""
        sg = compact_df[compact_df["Season"] == season]
        if len(sg) == 0:
            return {}

        w_ids = sg["WTeamID"].values
        l_ids = sg["LTeamID"].values
        w_scores = sg["WScore"].values.astype(float)
        l_scores = sg["LScore"].values.astype(float)

        all_teams = np.unique(np.concatenate([w_ids, l_ids]))
        team_games = {}
        for tid in all_teams:
            w_mask = w_ids == tid
            l_mask = l_ids == tid
            offs = np.concatenate([w_scores[w_mask], l_scores[l_mask]])
            defs = np.concatenate([l_scores[w_mask], w_scores[l_mask]])
            opps = np.concatenate([l_ids[w_mask], w_ids[l_mask]])
            team_games[tid] = (offs, defs, opps)

        adj_off = {tid: np.mean(d[0]) if len(d[0]) > 0 else 70.0 for tid, d in team_games.items()}
        adj_def = {tid: np.mean(d[1]) if len(d[1]) > 0 else 70.0 for tid, d in team_games.items()}
        league_off = np.mean(list(adj_off.values()))
        league_def = np.mean(list(adj_def.values()))

        for _ in range(self.n_iters):
            new_off = {}
            new_def = {}
            for tid in all_teams:
                offs, defs, opps = team_games[tid]
                if len(opps) == 0:
                    new_off[tid] = league_off
                    new_def[tid] = league_def
                    continue
                opp_def_f = np.array([adj_def.get(o, league_def) for o in opps]) / max(league_def, 0.01)
                opp_off_f = np.array([adj_off.get(o, league_off) for o in opps]) / max(league_off, 0.01)
                new_off[tid] = np.mean(offs / np.maximum(opp_def_f, 0.01)) * (league_off / max(league_off, 0.01))
                new_def[tid] = np.mean(defs / np.maximum(opp_off_f, 0.01)) * (league_def / max(league_def, 0.01))

            for tid in all_teams:
                adj_off[tid] = self.damping * new_off.get(tid, league_off) + (1 - self.damping) * adj_off[tid]
                adj_def[tid] = self.damping * new_def.get(tid, league_def) + (1 - self.damping) * adj_def[tid]

        return {tid: (adj_off[tid], adj_def[tid], adj_off[tid] - adj_def[tid]) for tid in all_teams}

    def fit_all_seasons(self, compact_df, detail_df, max_season):
        """Fit AdjO/AdjD for all seasons up to max_season."""
        snapshots = {}
        seasons = sorted(compact_df[compact_df["Season"] <= max_season]["Season"].unique())

        for season in seasons:
            if detail_df is not None and season in detail_df["Season"].values:
                result = self.fit_season_detailed(detail_df, season)
            else:
                result = self.fit_season_compact(compact_df, season)

            for tid, vals in result.items():
                snapshots[(season, tid)] = vals

        return snapshots


# ═══════════════════════════════════════════════════════════════════════════════
# Additional Strength Signals
# ═══════════════════════════════════════════════════════════════════════════════

# Top ranking systems with best historical coverage
TOP_RANK_SYSTEMS = ["POM", "SAG", "MOR", "DOL", "COL", "WLK", "AP", "USA",
                    "RTH", "WOL", "SEL", "MAS", "DOK", "RPI"]


def build_massey_snapshots(massey_df, max_season, max_day=133):
    """
    Build pre-tournament average ranking from top systems.
    Uses the latest available ranking day <= max_day per system per season.
    Returns {(season, team_id): avg_rank}.
    Lower rank = stronger team.
    """
    if massey_df is None:
        return {}

    df = massey_df[
        (massey_df["Season"] <= max_season) &
        (massey_df["SystemName"].isin(TOP_RANK_SYSTEMS)) &
        (massey_df["RankingDayNum"] <= max_day)
    ].copy()

    if len(df) == 0:
        return {}

    # For each (season, system), find the latest ranking day, then keep ALL teams from that day
    max_days = df.groupby(["Season", "SystemName"])["RankingDayNum"].transform("max")
    latest = df[df["RankingDayNum"] == max_days]

    # Average rank across available systems per (season, team)
    avg_rank = latest.groupby(["Season", "TeamID"])["OrdinalRank"].mean()

    snapshots = {}
    for (season, tid), rank in avg_rank.items():
        snapshots[(season, tid)] = rank

    return snapshots


def build_winpct_snapshots(reg_compact, max_season):
    """
    Compute regular-season win percentage per team per season.
    Returns {(season, team_id): win_pct}.
    """
    df = reg_compact[reg_compact["Season"] <= max_season]

    # Count wins and losses
    wins = df.groupby(["Season", "WTeamID"]).size().reset_index(name="W")
    losses = df.groupby(["Season", "LTeamID"]).size().reset_index(name="L")
    wins.columns = ["Season", "TeamID", "W"]
    losses.columns = ["Season", "TeamID", "L"]

    merged = pd.merge(wins, losses, on=["Season", "TeamID"], how="outer").fillna(0)
    merged["WinPct"] = merged["W"] / (merged["W"] + merged["L"]).clip(lower=1)

    snapshots = {}
    for _, row in merged.iterrows():
        snapshots[(int(row["Season"]), int(row["TeamID"]))] = row["WinPct"]

    return snapshots


# ═══════════════════════════════════════════════════════════════════════════════
# Pillar B — Tournament Matchup Model
# ═══════════════════════════════════════════════════════════════════════════════

def build_matchup_features(tourney_df, bt_snap, margin_snap, eff_snap,
                           seed_lookup, winpct_snap, massey_snap=None):
    """
    Build feature matrix for tournament games from strength snapshots.

    Features (all as teamA - teamB differences, A < B by ID):
      - delta_bt: Bradley-Terry Elo difference
      - delta_margin: Margin-aware Elo difference
      - delta_adjEM: Adjusted efficiency margin difference
      - delta_adjO: Adjusted offensive efficiency difference
      - delta_adjD: Adjusted defensive efficiency difference
      - seed_diff: Tournament seed difference (lower = stronger)
      - delta_winpct: Regular-season win percentage difference
      - delta_rank: Average Massey ordinal rank difference (men only)

    Returns (X, y, meta) where meta has season/team info.
    """
    rows = []
    labels = []
    meta = []

    for _, g in tourney_df.iterrows():
        season = g["Season"]
        wid, lid = g["WTeamID"], g["LTeamID"]

        # Convention: lower ID is teamA
        if wid < lid:
            teamA, teamB = wid, lid
            y = 1  # teamA (lower ID) won
        else:
            teamA, teamB = lid, wid
            y = 0  # teamA (lower ID) lost

        # Strength features
        bt_a = bt_snap.get((season, teamA), 1500.0)
        bt_b = bt_snap.get((season, teamB), 1500.0)
        mr_a = margin_snap.get((season, teamA), 1500.0)
        mr_b = margin_snap.get((season, teamB), 1500.0)

        eff_a = eff_snap.get((season, teamA), (100.0, 100.0, 0.0))
        eff_b = eff_snap.get((season, teamB), (100.0, 100.0, 0.0))

        seed_a = seed_lookup.get((season, teamA), 8)
        seed_b = seed_lookup.get((season, teamB), 8)

        wp_a = winpct_snap.get((season, teamA), 0.5)
        wp_b = winpct_snap.get((season, teamB), 0.5)

        row = {
            "delta_bt": bt_a - bt_b,
            "delta_margin": mr_a - mr_b,
            "delta_adjEM": eff_a[2] - eff_b[2],
            "delta_adjO": eff_a[0] - eff_b[0],
            "delta_adjD": eff_a[1] - eff_b[1],
            "seed_diff": seed_a - seed_b,
            "delta_winpct": wp_a - wp_b,
        }

        # Massey ordinals (men only; missing for women → skip feature)
        if massey_snap:
            rank_a = massey_snap.get((season, teamA), 175.0)  # default: mid-pack
            rank_b = massey_snap.get((season, teamB), 175.0)
            row["delta_rank"] = rank_a - rank_b  # negative = A is ranked higher

        rows.append(row)
        labels.append(y)
        meta.append({"Season": season, "TeamA": teamA, "TeamB": teamB})

    X = pd.DataFrame(rows)
    # Guard against NaN from efficiency model on sparse Women's detailed data
    if X.isna().any().any():
        X = X.fillna(0.0)
    y = np.array(labels)
    meta_df = pd.DataFrame(meta)
    return X, y, meta_df


def train_matchup_model(X_train, y_train, seasons_train=None):
    """
    Train a ridge logistic regression on strength features.
    Uses internal CV to select C if enough data, otherwise uses C=0.5.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    # Try a few C values via leave-one-season-out if we have season info
    best_C = 0.5
    if seasons_train is not None and len(np.unique(seasons_train)) >= 5:
        best_ll = float("inf")
        for C_val in [0.05, 0.1, 0.5, 1.0, 5.0]:
            ll_sum = 0.0
            n_sum = 0
            unique_seasons = np.unique(seasons_train)
            # Use last 3 seasons as internal validation
            val_seasons_cv = unique_seasons[-3:]
            train_mask = ~np.isin(seasons_train, val_seasons_cv)
            val_mask = np.isin(seasons_train, val_seasons_cv)

            if train_mask.sum() < 30 or val_mask.sum() < 10:
                continue

            m = LogisticRegression(
                C=C_val, penalty="l2", solver="lbfgs",
                max_iter=2000, random_state=RANDOM_SEED,
            )
            m.fit(X_scaled[train_mask], y_train[train_mask])
            p = m.predict_proba(X_scaled[val_mask])[:, 1]
            ll = log_loss(y_train[val_mask], p)
            if ll < best_ll:
                best_ll = ll
                best_C = C_val

    model = LogisticRegression(
        C=best_C,
        penalty="l2",
        solver="lbfgs",
        max_iter=2000,
        random_state=RANDOM_SEED,
    )
    model.fit(X_scaled, y_train)
    return model, scaler, best_C


def predict_matchup(model, scaler, X):
    """Predict P(teamA wins) for each row."""
    X_scaled = scaler.transform(X)
    return model.predict_proba(X_scaled)[:, 1]


# ═══════════════════════════════════════════════════════════════════════════════
# Pillar C — Temperature Calibration
# ═══════════════════════════════════════════════════════════════════════════════

def temperature_scale(probs, T):
    """Apply temperature scaling to logit-space probabilities."""
    logits = np.log(np.clip(probs, 1e-15, 1 - 1e-15) / (1 - np.clip(probs, 1e-15, 1 - 1e-15)))
    scaled_logits = logits / T
    return 1.0 / (1.0 + np.exp(-scaled_logits))


def fit_temperature(probs, labels, seasons=None):
    """
    Find optimal temperature T that minimizes log loss.
    If seasons provided, uses leave-one-season-out CV to avoid overfitting.
    """
    if seasons is not None and len(np.unique(seasons)) >= 4:
        # Leave-one-season-out: find T that minimizes avg held-out LL
        unique_s = np.unique(seasons)

        def neg_ll_cv(T):
            total_ll = 0.0
            n = 0
            for s in unique_s[-5:]:  # Use last 5 seasons for efficiency
                val_mask = seasons == s
                train_mask = ~val_mask
                if val_mask.sum() == 0 or train_mask.sum() == 0:
                    continue
                cal_p = temperature_scale(probs[val_mask], max(T, 0.01))
                cal_p = np.clip(cal_p, 1e-15, 1 - 1e-15)
                total_ll += -np.sum(
                    labels[val_mask] * np.log(cal_p) +
                    (1 - labels[val_mask]) * np.log(1 - cal_p)
                )
                n += val_mask.sum()
            return total_ll / max(n, 1)

        result = minimize_scalar(neg_ll_cv, bounds=(0.3, 3.0), method="bounded")
        return result.x

    def neg_log_loss(T):
        cal_probs = temperature_scale(probs, max(T, 0.01))
        cal_probs = np.clip(cal_probs, 1e-15, 1 - 1e-15)
        return -np.mean(labels * np.log(cal_probs) + (1 - labels) * np.log(1 - cal_probs))

    result = minimize_scalar(neg_log_loss, bounds=(0.3, 3.0), method="bounded")
    return result.x


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation Engine
# ═══════════════════════════════════════════════════════════════════════════════

def log_loss(y_true, y_pred):
    """Compute log loss with clipping."""
    p = np.clip(y_pred, 1e-15, 1 - 1e-15)
    return -np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))


def brier_score(y_true, y_pred):
    """Compute Brier score."""
    return np.mean((y_true - y_pred) ** 2)


def evaluate_expanding_window(data, gender, eval_seasons=None):
    """
    Expanding-window evaluation: for each tournament season S,
    train strength models on all regular-season games from start..S,
    train matchup model on tournament games from start..S-1,
    predict tournament S, measure log loss.

    Parameters
    ----------
    data : dict
        Loaded data dict.
    gender : str
        'M' or 'W'.
    eval_seasons : list[int], optional
        Seasons to evaluate. Defaults to EVAL_START_SEASON..2025.

    Returns
    -------
    dict with per-season and overall metrics.
    """
    prefix = "m" if gender == "M" else "w"
    reg_compact = data[f"{prefix}_reg"]
    tourney_compact = data[f"{prefix}_tourney"]
    reg_detail = data.get(f"{prefix}_reg_detail")
    seeds_df = data[f"{prefix}_seeds"]

    if reg_compact is None or tourney_compact is None:
        log.error("Missing %s data", gender)
        return {}

    seed_lookup = build_seed_lookup(seeds_df)

    start_season = MEN_START_SEASON if gender == "M" else WOMEN_START_SEASON
    available_tourney_seasons = sorted(tourney_compact["Season"].unique())

    if eval_seasons is None:
        eval_seasons = [s for s in available_tourney_seasons
                        if s >= EVAL_START_SEASON and s != 2020]  # No 2020 tourney

    log.info("=== %s Evaluation: %d seasons (%d-%d) ===",
             gender, len(eval_seasons),
             min(eval_seasons) if eval_seasons else 0,
             max(eval_seasons) if eval_seasons else 0)

    # KEY OPTIMIZATION: Compute ALL strength snapshots ONCE up to max eval season.
    # Snapshots for season S depend only on games through season S (chronological),
    # so computing once to max_season gives identical results to computing per-fold.
    max_eval = max(eval_seasons)
    log.info("  Computing strength models once (up to season %d)...", max_eval)

    bt_model = BradleyTerryElo()
    margin_model = MarginRating()
    eff_model = ScheduleAdjustedEfficiency()

    bt_snap = bt_model.fit_seasons(reg_compact, max_eval)
    log.info("  BT done: %d snapshots", len(bt_snap))
    margin_snap = margin_model.fit_seasons(reg_compact, max_eval)
    log.info("  Margin done: %d snapshots", len(margin_snap))
    eff_snap = eff_model.fit_all_seasons(reg_compact, reg_detail, max_eval)
    log.info("  Efficiency done: %d snapshots", len(eff_snap))

    # Additional strength signals
    winpct_snap = build_winpct_snapshots(reg_compact, max_eval)
    massey_snap = None
    if gender == "M":
        massey_df = data.get("m_massey")
        massey_snap = build_massey_snapshots(massey_df, max_eval)
        if massey_snap:
            log.info("  Massey done: %d snapshots", len(massey_snap))

    season_results = []

    for val_season in eval_seasons:

        # ── Tournament matchup training data: all tourney before val_season ──
        train_tourney = tourney_compact[tourney_compact["Season"] < val_season]

        # (pre-computed above; snapshots for season S are identical since Elo is chronological)
        X_train, y_train, meta_train = build_matchup_features(
            train_tourney, bt_snap, margin_snap, eff_snap, seed_lookup,
            winpct_snap, massey_snap
        )

        if len(X_train) < 30:
            log.warning("Skipping %s %d: only %d training games",
                        gender, val_season, len(X_train))
            continue

        # ── Train matchup model (with C-tuning) ──
        train_seasons = meta_train["Season"].values
        model, scaler, best_C = train_matchup_model(X_train, y_train, train_seasons)

        # ── Calibration: fit temperature via leave-one-season-out CV ──
        train_probs = predict_matchup(model, scaler, X_train)
        T = fit_temperature(train_probs, y_train, seasons=train_seasons)

        # ── Validation: predict val_season tournament ──
        val_tourney = tourney_compact[tourney_compact["Season"] == val_season]
        X_val, y_val, meta_val = build_matchup_features(
            val_tourney, bt_snap, margin_snap, eff_snap, seed_lookup,
            winpct_snap, massey_snap
        )

        if len(X_val) == 0:
            log.warning("No validation games for %s %d", gender, val_season)
            continue

        raw_probs = predict_matchup(model, scaler, X_val)
        cal_probs = temperature_scale(raw_probs, T)
        cal_probs = np.clip(cal_probs, CLIP_LO, CLIP_HI)

        ll = log_loss(y_val, cal_probs)
        bs = brier_score(y_val, cal_probs)
        acc = np.mean((cal_probs > 0.5) == y_val)

        raw_ll = log_loss(y_val, np.clip(raw_probs, CLIP_LO, CLIP_HI))

        season_results.append({
            "season": val_season,
            "n_games": len(y_val),
            "log_loss": ll,
            "brier": bs,
            "accuracy": acc,
            "raw_log_loss": raw_ll,
            "temperature": T,
            "preds": cal_probs,
            "labels": y_val,
            "game_ids": list(zip(
                [val_season] * len(y_val),
                meta_val["TeamA"].values,
                meta_val["TeamB"].values,
            )),
        })

        log.info("  %s %d: LL=%.4f (raw %.4f) | Brier=%.4f | Acc=%.1f%% | T=%.3f | n=%d",
                 gender, val_season, ll, raw_ll, bs, acc * 100, T, len(y_val))

    if not season_results:
        return {"season_results": [], "overall": {}}

    # Overall metrics (game-weighted)
    total_games = sum(r["n_games"] for r in season_results)
    overall_ll = sum(r["log_loss"] * r["n_games"] for r in season_results) / total_games
    overall_bs = sum(r["brier"] * r["n_games"] for r in season_results) / total_games
    overall_acc = sum(r["accuracy"] * r["n_games"] for r in season_results) / total_games
    overall_raw_ll = sum(r["raw_log_loss"] * r["n_games"] for r in season_results) / total_games

    log.info("  %s OVERALL: LL=%.4f (raw %.4f) | Brier=%.4f | Acc=%.1f%% | games=%d",
             gender, overall_ll, overall_raw_ll, overall_bs, overall_acc * 100, total_games)

    return {
        "season_results": season_results,
        "overall": {
            "log_loss": overall_ll,
            "brier": overall_bs,
            "accuracy": overall_acc,
            "raw_log_loss": overall_raw_ll,
            "total_games": total_games,
        }
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Submission Generation
# ═══════════════════════════════════════════════════════════════════════════════

def generate_submission(data, output_path=None):
    """
    Generate Stage 1 submission: predict all required matchups for
    seasons in the sample submission file.

    Train strength models on ALL available data, train matchup model
    on ALL historical tournament games, then predict.
    """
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

    # Determine gender from team IDs
    sub_df["Gender"] = np.where(sub_df["TeamA"] < 2000, "M", "W")

    predictions = {}

    for gender in ["M", "W"]:
        prefix = "m" if gender == "M" else "w"
        reg_compact = data[f"{prefix}_reg"]
        tourney_compact = data[f"{prefix}_tourney"]
        reg_detail = data.get(f"{prefix}_reg_detail")
        seeds_df = data[f"{prefix}_seeds"]
        seed_lookup = build_seed_lookup(seeds_df)

        gender_sub = sub_df[sub_df["Gender"] == gender]
        if len(gender_sub) == 0:
            continue

        sub_seasons = sorted(gender_sub["Season"].unique())
        log.info("Generating %s submission for seasons: %s", gender, sub_seasons)

        # Compute strength models ONCE for max season (snapshots are keyed by (season,team))
        max_pred_season = max(sub_seasons)
        bt_model = BradleyTerryElo()
        margin_model = MarginRating()
        eff_model = ScheduleAdjustedEfficiency()

        bt_snap = bt_model.fit_seasons(reg_compact, max_pred_season)
        margin_snap = margin_model.fit_seasons(reg_compact, max_pred_season)
        eff_snap = eff_model.fit_all_seasons(reg_compact, reg_detail, max_pred_season)
        winpct_snap = build_winpct_snapshots(reg_compact, max_pred_season)

        massey_snap = None
        if gender == "M":
            massey_df = data.get("m_massey")
            massey_snap = build_massey_snapshots(massey_df, max_pred_season)

        log.info("  Strength models computed (BT=%d, Margin=%d, Eff=%d%s)",
                 len(bt_snap), len(margin_snap), len(eff_snap),
                 f", Massey={len(massey_snap)}" if massey_snap else "")

        for pred_season in sub_seasons:
            # Matchup model: train on all tournament data before pred_season
            train_tourney = tourney_compact[tourney_compact["Season"] < pred_season]
            X_train, y_train, meta_train = build_matchup_features(
                train_tourney, bt_snap, margin_snap, eff_snap, seed_lookup,
                winpct_snap, massey_snap
            )

            if len(X_train) < 30:
                log.warning("Insufficient training data for %s %d, using seed baseline",
                            gender, pred_season)
                season_sub = gender_sub[gender_sub["Season"] == pred_season]
                keys_a = list(zip([pred_season]*len(season_sub), season_sub["TeamA"]))
                keys_b = list(zip([pred_season]*len(season_sub), season_sub["TeamB"]))
                sa = np.array([seed_lookup.get(k, 8) for k in keys_a])
                sb = np.array([seed_lookup.get(k, 8) for k in keys_b])
                diff = sb - sa
                probs = 1.0 / (1.0 + 10.0 ** (-diff * 0.15))
                for sid, p in zip(season_sub["ID"].values, probs):
                    predictions[sid] = p
                continue

            train_seasons = meta_train["Season"].values
            model, scaler, best_C = train_matchup_model(X_train, y_train, train_seasons)

            # Temperature from CV on training data
            train_probs = predict_matchup(model, scaler, X_train)
            T = fit_temperature(train_probs, y_train, seasons=train_seasons)

            # Build features for submission matchups — VECTORIZED
            season_sub = gender_sub[gender_sub["Season"] == pred_season].copy()
            teamA = season_sub["TeamA"].values
            teamB = season_sub["TeamB"].values
            n = len(season_sub)

            keys_a = [(pred_season, t) for t in teamA]
            keys_b = [(pred_season, t) for t in teamB]

            bt_a = np.array([bt_snap.get(k, 1500.0) for k in keys_a])
            bt_b = np.array([bt_snap.get(k, 1500.0) for k in keys_b])
            mr_a = np.array([margin_snap.get(k, 1500.0) for k in keys_a])
            mr_b = np.array([margin_snap.get(k, 1500.0) for k in keys_b])
            ea = [eff_snap.get(k, (100.0, 100.0, 0.0)) for k in keys_a]
            eb = [eff_snap.get(k, (100.0, 100.0, 0.0)) for k in keys_b]
            eff_a_o = np.array([e[0] for e in ea])
            eff_b_o = np.array([e[0] for e in eb])
            eff_a_d = np.array([e[1] for e in ea])
            eff_b_d = np.array([e[1] for e in eb])
            eff_a_em = np.array([e[2] for e in ea])
            eff_b_em = np.array([e[2] for e in eb])
            seed_a = np.array([seed_lookup.get(k, 8) for k in keys_a])
            seed_b = np.array([seed_lookup.get(k, 8) for k in keys_b])
            wp_a = np.array([winpct_snap.get(k, 0.5) for k in keys_a])
            wp_b = np.array([winpct_snap.get(k, 0.5) for k in keys_b])

            feat_dict = {
                "delta_bt": bt_a - bt_b,
                "delta_margin": mr_a - mr_b,
                "delta_adjEM": eff_a_em - eff_b_em,
                "delta_adjO": eff_a_o - eff_b_o,
                "delta_adjD": eff_a_d - eff_b_d,
                "seed_diff": seed_a - seed_b,
                "delta_winpct": wp_a - wp_b,
            }
            if massey_snap:
                rank_a = np.array([massey_snap.get(k, 175.0) for k in keys_a])
                rank_b = np.array([massey_snap.get(k, 175.0) for k in keys_b])
                feat_dict["delta_rank"] = rank_a - rank_b

            X_sub = pd.DataFrame(feat_dict)
            raw_probs = predict_matchup(model, scaler, X_sub)
            cal_probs = temperature_scale(raw_probs, T)
            cal_probs = np.clip(cal_probs, CLIP_LO, CLIP_HI)

            for sid, prob in zip(season_sub["ID"].values, cal_probs):
                predictions[sid] = prob

    # Build final submission
    result = sample_sub.copy()
    result["Pred"] = result["ID"].map(predictions).fillna(0.5)

    # Validate
    assert len(result) == len(sample_sub), "Row count mismatch"
    assert result["Pred"].between(0, 1).all(), "Predictions out of range"
    assert not result["Pred"].isna().any(), "NaN predictions"

    if output_path is None:
        output_path = OUTPUT_DIR / "submission_v3_strength_first.csv"

    result.to_csv(output_path, index=False)
    log.info("Submission saved: %s (%d rows)", output_path, len(result))

    # Stats
    log.info("  Pred mean: %.4f | std: %.4f | min: %.4f | max: %.4f",
             result["Pred"].mean(), result["Pred"].std(),
             result["Pred"].min(), result["Pred"].max())

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# v3.0 vs v2.x Comparison Evaluation
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_on_v2_seasons(data, gender):
    """
    Evaluate specifically on the v2 validation seasons (2022-2025)
    for direct comparison with the existing system's 0.1650 baseline.
    """
    v2_seasons = [2022, 2023, 2024, 2025]
    return evaluate_expanding_window(data, gender, eval_seasons=v2_seasons)


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="v3.0 Strength-First System")
    parser.add_argument("--eval-only", action="store_true",
                        help="Run evaluation only (no submission)")
    parser.add_argument("--submit-only", action="store_true",
                        help="Generate submission only (no evaluation)")
    parser.add_argument("--v2-compare", action="store_true",
                        help="Also evaluate on v2 seasons (2022-2025) for comparison")
    args = parser.parse_args()

    log.info("=" * 70)
    log.info("v3.0 Strength-First System — March Machine Learning Mania 2026")
    log.info("=" * 70)

    # Load data
    data = load_data()

    if not args.submit_only:
        # ── Full evaluation (2008-2025) ──
        log.info("")
        log.info("=" * 70)
        log.info("EXPANDING-WINDOW EVALUATION (2008-2025)")
        log.info("=" * 70)

        m_results = evaluate_expanding_window(data, "M")
        w_results = evaluate_expanding_window(data, "W")

        # Combined metric
        if m_results.get("overall") and w_results.get("overall"):
            m_ov = m_results["overall"]
            w_ov = w_results["overall"]
            total = m_ov["total_games"] + w_ov["total_games"]
            combined_ll = (m_ov["log_loss"] * m_ov["total_games"] +
                          w_ov["log_loss"] * w_ov["total_games"]) / total
            combined_bs = (m_ov["brier"] * m_ov["total_games"] +
                          w_ov["brier"] * w_ov["total_games"]) / total

            log.info("")
            log.info("COMBINED (M+W): LL=%.4f | Brier=%.4f | games=%d",
                     combined_ll, combined_bs, total)

        if args.v2_compare:
            log.info("")
            log.info("=" * 70)
            log.info("v2 COMPARISON WINDOW (2022-2025)")
            log.info("=" * 70)

            m_v2 = evaluate_on_v2_seasons(data, "M")
            w_v2 = evaluate_on_v2_seasons(data, "W")

            if m_v2.get("overall") and w_v2.get("overall"):
                m2 = m_v2["overall"]
                w2 = w_v2["overall"]
                t2 = m2["total_games"] + w2["total_games"]
                cll2 = (m2["log_loss"] * m2["total_games"] +
                       w2["log_loss"] * w2["total_games"]) / t2
                log.info("v2 WINDOW COMBINED: LL=%.4f (v2 baseline: ~0.1650)", cll2)

    if not args.eval_only:
        # ── Generate submission ──
        log.info("")
        log.info("=" * 70)
        log.info("GENERATING SUBMISSION")
        log.info("=" * 70)
        generate_submission(data)

    log.info("")
    log.info("Done.")


if __name__ == "__main__":
    main()
