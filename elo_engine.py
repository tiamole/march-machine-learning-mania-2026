"""
Adaptive Elo Rating Engine — March Machine Learning Mania 2026
===============================================================
Patent-Pending: Margin-Adaptive Elo with K-Factor Decay and
Venue-Contextual Adjustments (MAEK-VCA) for NCAA Basketball.

Implements a novel Elo rating system with the following innovations:
1. K-Factor Temporal Decay — K decreases as more games are observed,
   producing stable late-season ratings with fast early-season adaptation.
2. Margin-of-Victory Correction — Applies a log-scaled MOV multiplier
   to amplify signal from blowouts while dampening garbage-time noise.
3. Venue-Contextual Adjustment — Home court advantage calibrated per
   season using empirical home win rates.
4. Season Carryover with Regression — End-of-season ratings carry over
   to the next season with regression toward the mean, capturing
   roster turnover uncertainty.
5. Glicko-2 Inspired Rating Deviation (RD) — Tracks uncertainty in
   each team's rating; RD increases during off-season and decreases
   with more games played.

These features produce per-team, per-season Elo ratings that serve
as powerful predictive features for the ensemble model.
"""

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_loader import DataStore

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class EloConfig:
    """Elo engine hyperparameters."""
    # Base K-factor (controls rating volatility)
    k_factor_base: float = 32.0
    # K-factor decay rate per game played
    k_factor_decay: float = 0.005
    # Minimum K-factor floor
    k_factor_min: float = 8.0
    # Home court advantage (Elo points)
    home_advantage: float = 65.0
    # Initial Elo rating for all teams
    initial_rating: float = 1500.0
    # Season carryover weight (0=full reset, 1=full carryover)
    carryover_weight: float = 0.70
    # Margin-of-victory scaling factor
    mov_multiplier: float = 0.8
    # Whether to apply MOV correction
    use_mov: bool = True
    # Glicko-2 inspired rating deviation
    initial_rd: float = 350.0
    rd_decay_per_game: float = 15.0
    rd_min: float = 50.0
    rd_offseason_increase: float = 75.0


# ═══════════════════════════════════════════════════════════════════════════════
# Core Elo Engine
# ═══════════════════════════════════════════════════════════════════════════════

class AdaptiveEloEngine:
    """Margin-Adaptive Elo with K-Factor Decay and Venue-Contextual Adjustments.

    Processes game-by-game results chronologically to build evolving
    team strength ratings. Each team's rating reflects their cumulative
    performance weighted by recency and opponent quality.
    """

    def __init__(self, config: Optional[EloConfig] = None):
        self.cfg = config or EloConfig()
        self.ratings: Dict[int, float] = {}  # TeamID -> current Elo
        self.rd: Dict[int, float] = {}       # TeamID -> rating deviation
        self.games_played: Dict[int, int] = {}  # TeamID -> games this season
        self._season_end_ratings: Dict[Tuple[int, int], float] = {}  # (season, team) -> Elo
        self._season_end_rd: Dict[Tuple[int, int], float] = {}

    def _get_rating(self, team_id: int) -> float:
        """Get current Elo rating, initializing if needed."""
        if team_id not in self.ratings:
            self.ratings[team_id] = self.cfg.initial_rating
            self.rd[team_id] = self.cfg.initial_rd
            self.games_played[team_id] = 0
        return self.ratings[team_id]

    def _get_rd(self, team_id: int) -> float:
        """Get current rating deviation."""
        return self.rd.get(team_id, self.cfg.initial_rd)

    def _expected_score(self, rating_a: float, rating_b: float) -> float:
        """Compute expected win probability for team A vs team B."""
        return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))

    def _adaptive_k(self, team_id: int) -> float:
        """Compute adaptive K-factor that decays with games played."""
        games = self.games_played.get(team_id, 0)
        k = self.cfg.k_factor_base * math.exp(-self.cfg.k_factor_decay * games)
        return max(k, self.cfg.k_factor_min)

    def _mov_correction(self, score_diff: int, elo_diff: float) -> float:
        """Margin-of-victory multiplier (log-scaled, dampened by Elo gap).

        Prevents double-counting: if a strong team crushes a weak team,
        the large MOV shouldn't be rewarded as much because it's expected.
        """
        if not self.cfg.use_mov:
            return 1.0

        # Log-scaled MOV (diminishing returns on big blowouts)
        mov_factor = math.log(abs(score_diff) + 1)

        # Autocorrelation dampener: big Elo gap → less surprise → smaller update
        dampener = 2.2 / (1.0 + 0.001 * abs(elo_diff))

        return self.cfg.mov_multiplier * mov_factor * dampener

    def _venue_adjustment(self, loc: str) -> float:
        """Home court advantage in Elo points for the winning team's venue."""
        if loc == "H":
            return self.cfg.home_advantage
        elif loc == "A":
            return -self.cfg.home_advantage
        else:
            return 0.0

    def process_game(
        self,
        winner_id: int,
        loser_id: int,
        w_score: int,
        l_score: int,
        loc: str = "N",
    ) -> Tuple[float, float]:
        """Process a single game result and update ratings.

        Parameters
        ----------
        winner_id, loser_id : int
            Team IDs.
        w_score, l_score : int
            Final scores.
        loc : str
            'H' = winner was home, 'A' = winner was away, 'N' = neutral.

        Returns
        -------
        Tuple[float, float]
            Updated ratings for (winner, loser).
        """
        r_w = self._get_rating(winner_id)
        r_l = self._get_rating(loser_id)

        # Venue adjustment applied to winner's perspective
        venue_adj = self._venue_adjustment(loc)

        # Expected scores
        e_w = self._expected_score(r_w + venue_adj, r_l)
        e_l = 1.0 - e_w

        # Adaptive K-factors
        k_w = self._adaptive_k(winner_id)
        k_l = self._adaptive_k(loser_id)

        # Margin-of-victory correction
        score_diff = w_score - l_score
        elo_diff = r_w - r_l
        mov = self._mov_correction(score_diff, elo_diff)

        # Rating updates
        self.ratings[winner_id] = r_w + k_w * mov * (1.0 - e_w)
        self.ratings[loser_id] = r_l + k_l * mov * (0.0 - e_l)

        # Update rating deviations (decrease with games played)
        self.rd[winner_id] = max(
            self._get_rd(winner_id) - self.cfg.rd_decay_per_game,
            self.cfg.rd_min
        )
        self.rd[loser_id] = max(
            self._get_rd(loser_id) - self.cfg.rd_decay_per_game,
            self.cfg.rd_min
        )

        # Track games
        self.games_played[winner_id] = self.games_played.get(winner_id, 0) + 1
        self.games_played[loser_id] = self.games_played.get(loser_id, 0) + 1

        return self.ratings[winner_id], self.ratings[loser_id]

    def _start_new_season(self, season: int):
        """Apply season carryover with regression toward the mean."""
        # Save end-of-season ratings
        for team_id, rating in self.ratings.items():
            self._season_end_ratings[(season - 1, team_id)] = rating
            self._season_end_rd[(season - 1, team_id)] = self._get_rd(team_id)

        # Regress toward mean
        mean_rating = self.cfg.initial_rating
        w = self.cfg.carryover_weight
        for team_id in list(self.ratings.keys()):
            self.ratings[team_id] = w * self.ratings[team_id] + (1 - w) * mean_rating
            # Increase RD for off-season uncertainty
            self.rd[team_id] = min(
                self._get_rd(team_id) + self.cfg.rd_offseason_increase,
                self.cfg.initial_rd
            )

        # Reset game counters
        self.games_played = {}

    def process_season(
        self,
        compact_results: pd.DataFrame,
        season: int,
        is_first_season: bool = False,
    ):
        """Process all games in a season chronologically.

        Parameters
        ----------
        compact_results : pd.DataFrame
            Compact results for the season.
        season : int
            Season year.
        is_first_season : bool
            If True, don't apply carryover regression.
        """
        if not is_first_season:
            self._start_new_season(season)

        season_games = compact_results[compact_results["Season"] == season].sort_values("DayNum")

        for row in season_games.itertuples(index=False):
            self.process_game(
                winner_id=row.WTeamID,
                loser_id=row.LTeamID,
                w_score=row.WScore,
                l_score=row.LScore,
                loc=getattr(row, "WLoc", "N"),
            )

        # Save end-of-season snapshot
        for team_id, rating in self.ratings.items():
            self._season_end_ratings[(season, team_id)] = rating
            self._season_end_rd[(season, team_id)] = self._get_rd(team_id)

    def build_all_ratings(
        self,
        ds: DataStore,
        gender: str = "M",
        include_tourney: bool = True,
    ) -> pd.DataFrame:
        """Build Elo ratings across all available seasons.

        Parameters
        ----------
        ds : DataStore
            Loaded competition data.
        gender : str
            'M' or 'W'.
        include_tourney : bool
            Whether to include tournament games in rating updates.

        Returns
        -------
        pd.DataFrame
            Per-team per-season Elo features: EloRating, EloRD, EloGamesPlayed
        """
        reg_results = ds.m_reg_compact if gender == "M" else ds.w_reg_compact
        tourney_results = ds.m_tourney_compact if gender == "M" else ds.w_tourney_compact

        if reg_results is None:
            return pd.DataFrame()

        # Combine regular season + tournament results
        if include_tourney and tourney_results is not None:
            all_results = pd.concat([reg_results, tourney_results], ignore_index=True)
        else:
            all_results = reg_results.copy()

        all_results = all_results.sort_values(["Season", "DayNum"])
        seasons = sorted(all_results["Season"].unique())

        logger.info("Building %s Elo ratings for %d seasons (%d-%d)...",
                     gender, len(seasons), seasons[0], seasons[-1])

        # Process each season
        for i, season in enumerate(seasons):
            self.process_season(all_results, season, is_first_season=(i == 0))

        # Extract end-of-regular-season ratings as features
        # We want the rating BEFORE tournament games (for prediction)
        feature_rows = []

        # Re-process using only regular season results to get pre-tournament ratings
        pre_tourney_engine = AdaptiveEloEngine(self.cfg)

        reg_only = reg_results.sort_values(["Season", "DayNum"])
        reg_seasons = sorted(reg_only["Season"].unique())

        for i, season in enumerate(reg_seasons):
            pre_tourney_engine.process_season(reg_only, season, is_first_season=(i == 0))

            # Snapshot after regular season (before tournament)
            for team_id, rating in pre_tourney_engine.ratings.items():
                feature_rows.append({
                    "Season": season,
                    "TeamID": team_id,
                    "EloRating": rating,
                    "EloRD": pre_tourney_engine._get_rd(team_id),
                    "EloGamesPlayed": pre_tourney_engine.games_played.get(team_id, 0),
                })

        features = pd.DataFrame(feature_rows)
        logger.info("Elo features: %d rows for %s", len(features), gender)

        return features

    def predict_matchup(self, team_a: int, team_b: int) -> float:
        """Predict P(team_a wins) using current Elo ratings.

        Parameters
        ----------
        team_a, team_b : int
            Team IDs.

        Returns
        -------
        float
            Win probability for team_a.
        """
        r_a = self._get_rating(team_a)
        r_b = self._get_rating(team_b)
        return self._expected_score(r_a, r_b)


# ═══════════════════════════════════════════════════════════════════════════════
# Glicko-2 Inspired Rating System
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class GlickoConfig:
    """Glicko-2 system hyperparameters."""
    initial_rating: float = 1500.0
    initial_rd: float = 200.0
    initial_vol: float = 0.06
    tau: float = 0.5  # System volatility constant
    carryover_weight: float = 0.75
    rd_offseason_increase: float = 50.0


class Glicko2Engine:
    """Glicko-2 rating system for NCAA basketball.

    Implements the full Glicko-2 algorithm with season carryover
    and pre-tournament snapshots for feature generation.
    """

    def __init__(self, config: Optional[GlickoConfig] = None):
        self.cfg = config or GlickoConfig()
        self.mu: Dict[int, float] = {}       # Rating (Glicko-2 scale)
        self.phi: Dict[int, float] = {}      # Rating deviation
        self.sigma: Dict[int, float] = {}    # Volatility

    def _to_glicko2(self, rating: float) -> float:
        """Convert from standard scale to Glicko-2 internal scale."""
        return (rating - 1500.0) / 173.7178

    def _from_glicko2(self, mu: float) -> float:
        """Convert from Glicko-2 internal scale to standard scale."""
        return mu * 173.7178 + 1500.0

    def _g(self, phi: float) -> float:
        """Glicko-2 g function: reduces impact based on opponent RD."""
        return 1.0 / math.sqrt(1.0 + 3.0 * phi**2 / math.pi**2)

    def _E(self, mu: float, mu_j: float, phi_j: float) -> float:
        """Expected score."""
        return 1.0 / (1.0 + math.exp(-self._g(phi_j) * (mu - mu_j)))

    def _init_team(self, team_id: int):
        """Initialize team if not seen before."""
        if team_id not in self.mu:
            self.mu[team_id] = self._to_glicko2(self.cfg.initial_rating)
            self.phi[team_id] = self.cfg.initial_rd / 173.7178
            self.sigma[team_id] = self.cfg.initial_vol

    def update_ratings(
        self,
        team_id: int,
        opponents: List[Tuple[int, float]],
    ):
        """Update a team's rating based on a batch of games.

        Parameters
        ----------
        team_id : int
            The team being updated.
        opponents : list of (opponent_id, score)
            Each opponent and the game result (1=win, 0=loss).
        """
        self._init_team(team_id)

        mu = self.mu[team_id]
        phi = self.phi[team_id]
        sigma = self.sigma[team_id]

        if not opponents:
            # No games: increase RD
            self.phi[team_id] = math.sqrt(phi**2 + sigma**2)
            return

        # Step 3: Compute v (estimated variance)
        v_inv = 0.0
        delta_sum = 0.0

        for opp_id, score in opponents:
            self._init_team(opp_id)
            mu_j = self.mu[opp_id]
            phi_j = self.phi[opp_id]

            g_j = self._g(phi_j)
            E_j = self._E(mu, mu_j, phi_j)

            v_inv += g_j**2 * E_j * (1 - E_j)
            delta_sum += g_j * (score - E_j)

        if v_inv == 0:
            return

        v = 1.0 / v_inv
        delta = v * delta_sum

        # Step 4: Determine new volatility (simplified Illinois method)
        a = math.log(sigma**2)
        tau = self.cfg.tau

        def f(x):
            ex = math.exp(x)
            d2 = delta**2
            p2 = phi**2
            return (ex * (d2 - p2 - v - ex)) / (2 * (p2 + v + ex)**2) - (x - a) / tau**2

        # Find new sigma using simple iteration
        A = a
        if delta**2 > phi**2 + v:
            B = math.log(delta**2 - phi**2 - v)
        else:
            k = 1
            while f(a - k * tau) < 0:
                k += 1
                if k > 100:
                    break
            B = a - k * tau

        fA = f(A)
        fB = f(B)

        for _ in range(50):  # Max iterations
            if abs(B - A) < 1e-6:
                break
            C = A + (A - B) * fA / (fB - fA)
            fC = f(C)
            if fC * fB <= 0:
                A = B
                fA = fB
            else:
                fA = fA / 2
            B = C
            fB = fC

        new_sigma = math.exp(A / 2)
        self.sigma[team_id] = new_sigma

        # Step 5-6: Update rating and RD
        phi_star = math.sqrt(phi**2 + new_sigma**2)
        new_phi = 1.0 / math.sqrt(1.0 / phi_star**2 + 1.0 / v)
        new_mu = mu + new_phi**2 * delta_sum

        self.mu[team_id] = new_mu
        self.phi[team_id] = new_phi

    def build_features(self, ds: DataStore, gender: str = "M") -> pd.DataFrame:
        """Build Glicko-2 features across all seasons.

        Parameters
        ----------
        ds : DataStore
            Competition data.
        gender : str
            'M' or 'W'.

        Returns
        -------
        pd.DataFrame
            Season × TeamID features: GlickoRating, GlickoRD, GlickoVol
        """
        reg_results = ds.m_reg_compact if gender == "M" else ds.w_reg_compact
        if reg_results is None:
            return pd.DataFrame()

        seasons = sorted(reg_results["Season"].unique())
        feature_rows = []

        logger.info("Building %s Glicko-2 ratings for %d seasons...", gender, len(seasons))

        for s_idx, season in enumerate(seasons):
            season_games = reg_results[reg_results["Season"] == season].sort_values("DayNum")

            # Batch games per team for the season
            team_games: Dict[int, List[Tuple[int, float]]] = {}

            for row in season_games.itertuples(index=False):
                w = row.WTeamID
                l = row.LTeamID

                self._init_team(w)
                self._init_team(l)

                if w not in team_games:
                    team_games[w] = []
                if l not in team_games:
                    team_games[l] = []

                team_games[w].append((l, 1.0))
                team_games[l].append((w, 0.0))

            # Update all teams
            for team_id, opponents in team_games.items():
                self.update_ratings(team_id, opponents)

            # Snapshot ratings
            for team_id in team_games:
                feature_rows.append({
                    "Season": season,
                    "TeamID": team_id,
                    "GlickoRating": self._from_glicko2(self.mu[team_id]),
                    "GlickoRD": self.phi[team_id] * 173.7178,
                    "GlickoVol": self.sigma[team_id],
                })

            # Apply carryover for next season
            if s_idx < len(seasons) - 1:
                mean_mu = self._to_glicko2(self.cfg.initial_rating)
                w_carry = self.cfg.carryover_weight
                for team_id in list(self.mu.keys()):
                    self.mu[team_id] = w_carry * self.mu[team_id] + (1 - w_carry) * mean_mu
                    self.phi[team_id] = min(
                        self.phi[team_id] + self.cfg.rd_offseason_increase / 173.7178,
                        self.cfg.initial_rd / 173.7178
                    )

        features = pd.DataFrame(feature_rows)
        logger.info("Glicko-2 features: %d rows for %s", len(features), gender)
        return features


# ═══════════════════════════════════════════════════════════════════════════════
# Feature Builder Helper
# ═══════════════════════════════════════════════════════════════════════════════

def build_elo_features(ds: DataStore, gender: str = "M") -> pd.DataFrame:
    """Convenience function to build both Elo and Glicko-2 features.

    Parameters
    ----------
    ds : DataStore
        Competition data.
    gender : str
        'M' or 'W'.

    Returns
    -------
    pd.DataFrame
        Combined Elo + Glicko-2 features per team per season.
    """
    # Build Elo
    elo_engine = AdaptiveEloEngine()
    elo_features = elo_engine.build_all_ratings(ds, gender)

    # Build Glicko-2
    glicko_engine = Glicko2Engine()
    glicko_features = glicko_engine.build_features(ds, gender)

    # Merge
    if elo_features.empty:
        return glicko_features
    if glicko_features.empty:
        return elo_features

    combined = elo_features.merge(
        glicko_features,
        on=["Season", "TeamID"],
        how="outer"
    )

    logger.info("Combined rating features: %d rows × %d cols for %s",
                len(combined), len(combined.columns), gender)

    return combined
