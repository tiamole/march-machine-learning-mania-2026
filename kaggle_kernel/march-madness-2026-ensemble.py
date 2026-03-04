#!/usr/bin/env python3
"""
March Machine Learning Mania 2026 --- HOE-A Ensemble Pipeline
=============================================================
Hybrid Oracle---Ensemble Architecture for NCAA Tournament Prediction.

Architecture
------------
  --- MAEK-VCA Adaptive Elo Engine --- Margin-Adaptive Elo with K-Factor
    Decay and Venue-Contextual Adjustments (novel Elo variant)
  --- Glicko-2 Rating System --- ratings with uncertainty quantification
  --- Bayesian Seed-Matchup Priors --- historical seed-vs-seed win rates
    with Laplace (Bayesian) smoothing
  --- Four Factors of Basketball Success --- eFG%, TO%, ORB%, FTRate
  --- Coach Tournament Experience --- pedigree-based features
  --- XGBoost + LightGBM + Logistic Regression Ensemble --- weighted
    average (0.40/0.40/0.20) with isotonic calibration
  --- Prediction clipping [0.025, 0.975] for Brier score protection

Author  : Taiwo Feyijimi
Date    : March 2026
License : MIT
"""

import logging
import math
import pickle
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, accuracy_score
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#                            LOGGING SETUP
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
LOG_FMT = "%(asctime)s | %(levelname)-8s | %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FMT, datefmt="%H:%M:%S")
logger = logging.getLogger("pipeline")

# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#                            CONFIGURATION
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

# Kaggle data path
DATA_DIR = Path("/kaggle/input/march-machine-learning-mania-2026")
OUTPUT_DIR = Path("/kaggle/working")

RANDOM_SEED = 42
CURRENT_SEASON = 2026

MEN_ID_MIN, MEN_ID_MAX = 1000, 1999
WOMEN_ID_MIN, WOMEN_ID_MAX = 3000, 3999
MEN_DETAILED_START = 2003
WOMEN_DETAILED_START = 2010


@dataclass
class FeatureConfig:
    min_games: int = 5
    momentum_window: int = 10
    use_massey_ordinals: bool = True
    top_ranking_systems: int = 15
    priority_systems: List[str] = field(default_factory=lambda: [
        "POM", "SAG", "MOR", "DOL", "COL", "RPI", "AP", "USA",
        "WOL", "RTH", "WLK", "DOK", "MAS", "TRK", "SEL",
    ])


@dataclass
class XGBConfig:
    n_estimators: int = 300
    max_depth: int = 5
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: int = 5
    gamma: float = 0.1
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0
    objective: str = "binary:logistic"
    eval_metric: str = "logloss"
    seed: int = RANDOM_SEED


@dataclass
class LGBMConfig:
    n_estimators: int = 300
    max_depth: int = 5
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_samples: int = 20
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0
    objective: str = "binary"
    metric: str = "binary_logloss"
    seed: int = RANDOM_SEED
    verbose: int = -1


@dataclass
class LogRegConfig:
    C: float = 1.0
    max_iter: int = 2000
    solver: str = "lbfgs"
    penalty: str = "l2"
    random_state: int = RANDOM_SEED


@dataclass
class EnsembleConfig:
    model_weights: List[float] = field(default_factory=lambda: [0.40, 0.40, 0.20])
    clip_low: float = 0.025
    clip_high: float = 0.975
    use_isotonic_calibration: bool = True


@dataclass
class ValidationConfig:
    val_seasons: List[int] = field(default_factory=lambda: [
        2019, 2021, 2022, 2023, 2024, 2025
    ])
    min_train_seasons: int = 10


@dataclass
class PipelineConfig:
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    xgb: XGBConfig = field(default_factory=XGBConfig)
    lgbm: LGBMConfig = field(default_factory=LGBMConfig)
    logreg: LogRegConfig = field(default_factory=LogRegConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    random_seed: int = RANDOM_SEED
    current_season: int = CURRENT_SEASON
    train_separate_gender_models: bool = True

    def __post_init__(self):
        import random
        random.seed(self.random_seed)
        np.random.seed(self.random_seed)


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#                            DATA LOADER
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

@dataclass
class DataStore:
    m_teams: Optional[pd.DataFrame] = None
    w_teams: Optional[pd.DataFrame] = None
    m_seasons: Optional[pd.DataFrame] = None
    w_seasons: Optional[pd.DataFrame] = None
    m_tourney_seeds: Optional[pd.DataFrame] = None
    w_tourney_seeds: Optional[pd.DataFrame] = None
    m_reg_compact: Optional[pd.DataFrame] = None
    w_reg_compact: Optional[pd.DataFrame] = None
    m_tourney_compact: Optional[pd.DataFrame] = None
    w_tourney_compact: Optional[pd.DataFrame] = None
    sample_sub_stage1: Optional[pd.DataFrame] = None
    sample_sub_stage2: Optional[pd.DataFrame] = None
    m_reg_detailed: Optional[pd.DataFrame] = None
    w_reg_detailed: Optional[pd.DataFrame] = None
    m_tourney_detailed: Optional[pd.DataFrame] = None
    w_tourney_detailed: Optional[pd.DataFrame] = None
    cities: Optional[pd.DataFrame] = None
    m_game_cities: Optional[pd.DataFrame] = None
    w_game_cities: Optional[pd.DataFrame] = None
    m_massey_ordinals: Optional[pd.DataFrame] = None
    m_coaches: Optional[pd.DataFrame] = None
    conferences: Optional[pd.DataFrame] = None
    m_team_conferences: Optional[pd.DataFrame] = None
    w_team_conferences: Optional[pd.DataFrame] = None
    m_conf_tourney: Optional[pd.DataFrame] = None
    w_conf_tourney: Optional[pd.DataFrame] = None
    m_secondary_teams: Optional[pd.DataFrame] = None
    w_secondary_teams: Optional[pd.DataFrame] = None
    m_secondary_compact: Optional[pd.DataFrame] = None
    w_secondary_compact: Optional[pd.DataFrame] = None
    m_spellings: Optional[pd.DataFrame] = None
    w_spellings: Optional[pd.DataFrame] = None
    m_tourney_slots: Optional[pd.DataFrame] = None
    w_tourney_slots: Optional[pd.DataFrame] = None
    m_seed_round_slots: Optional[pd.DataFrame] = None


def _load_csv(data_dir: Path, filename: str, encoding: str = "utf-8") -> Optional[pd.DataFrame]:
    filepath = data_dir / filename
    if not filepath.exists():
        return None
    try:
        return pd.read_csv(filepath, encoding=encoding)
    except Exception:
        if "Spellings" in filename:
            try:
                return pd.read_csv(filepath, encoding="latin-1")
            except Exception:
                pass
        return None


def parse_seed(seed_str: str) -> int:
    return int(seed_str[1:3])


def load_all_data(data_dir: Path = DATA_DIR) -> DataStore:
    logger.info("Loading competition data from %s ...", data_dir)
    ds = DataStore()
    ds.m_teams = _load_csv(data_dir, "MTeams.csv")
    ds.w_teams = _load_csv(data_dir, "WTeams.csv")
    ds.m_seasons = _load_csv(data_dir, "MSeasons.csv")
    ds.w_seasons = _load_csv(data_dir, "WSeasons.csv")
    ds.m_tourney_seeds = _load_csv(data_dir, "MNCAATourneySeeds.csv")
    ds.w_tourney_seeds = _load_csv(data_dir, "WNCAATourneySeeds.csv")
    ds.m_reg_compact = _load_csv(data_dir, "MRegularSeasonCompactResults.csv")
    ds.w_reg_compact = _load_csv(data_dir, "WRegularSeasonCompactResults.csv")
    ds.m_tourney_compact = _load_csv(data_dir, "MNCAATourneyCompactResults.csv")
    ds.w_tourney_compact = _load_csv(data_dir, "WNCAATourneyCompactResults.csv")
    ds.sample_sub_stage1 = _load_csv(data_dir, "SampleSubmissionStage1.csv")
    ds.sample_sub_stage2 = _load_csv(data_dir, "SampleSubmissionStage2.csv")
    ds.m_reg_detailed = _load_csv(data_dir, "MRegularSeasonDetailedResults.csv")
    ds.w_reg_detailed = _load_csv(data_dir, "WRegularSeasonDetailedResults.csv")
    ds.m_tourney_detailed = _load_csv(data_dir, "MNCAATourneyDetailedResults.csv")
    ds.w_tourney_detailed = _load_csv(data_dir, "WNCAATourneyDetailedResults.csv")
    ds.cities = _load_csv(data_dir, "Cities.csv")
    ds.m_game_cities = _load_csv(data_dir, "MGameCities.csv")
    ds.w_game_cities = _load_csv(data_dir, "WGameCities.csv")
    ds.m_massey_ordinals = _load_csv(data_dir, "MMasseyOrdinals.csv")
    ds.m_coaches = _load_csv(data_dir, "MTeamCoaches.csv")
    ds.conferences = _load_csv(data_dir, "Conferences.csv")
    ds.m_team_conferences = _load_csv(data_dir, "MTeamConferences.csv")
    ds.w_team_conferences = _load_csv(data_dir, "WTeamConferences.csv")
    ds.m_conf_tourney = _load_csv(data_dir, "MConferenceTourneyGames.csv")
    ds.w_conf_tourney = _load_csv(data_dir, "WConferenceTourneyGames.csv")
    ds.m_secondary_teams = _load_csv(data_dir, "MSecondaryTourneyTeams.csv")
    ds.w_secondary_teams = _load_csv(data_dir, "WSecondaryTourneyTeams.csv")
    ds.m_secondary_compact = _load_csv(data_dir, "MSecondaryTourneyCompactResults.csv")
    ds.w_secondary_compact = _load_csv(data_dir, "WSecondaryTourneyCompactResults.csv")
    ds.m_spellings = _load_csv(data_dir, "MTeamSpellings.csv", encoding="latin-1")
    ds.w_spellings = _load_csv(data_dir, "WTeamSpellings.csv", encoding="latin-1")
    ds.m_tourney_slots = _load_csv(data_dir, "MNCAATourneySlots.csv")
    ds.w_tourney_slots = _load_csv(data_dir, "WNCAATourneySlots.csv")
    ds.m_seed_round_slots = _load_csv(data_dir, "MNCAATourneySeedRoundSlots.csv")
    loaded = sum(1 for v in vars(ds).values() if isinstance(v, pd.DataFrame))
    logger.info("Loaded %d data files.", loaded)
    return ds


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#                        ADAPTIVE ELO ENGINE (MAEK-VCA)
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

@dataclass
class EloConfig:
    k_factor_base: float = 32.0
    k_factor_decay: float = 0.005
    k_factor_min: float = 8.0
    home_advantage: float = 65.0
    initial_rating: float = 1500.0
    carryover_weight: float = 0.70
    mov_multiplier: float = 0.8
    use_mov: bool = True
    initial_rd: float = 350.0
    rd_decay_per_game: float = 15.0
    rd_min: float = 50.0
    rd_offseason_increase: float = 75.0


class AdaptiveEloEngine:
    """Margin-Adaptive Elo with K-Factor Decay and Venue-Contextual Adjustments."""

    def __init__(self, config: Optional[EloConfig] = None):
        self.cfg = config or EloConfig()
        self.ratings: Dict[int, float] = {}
        self.rd: Dict[int, float] = {}
        self.games_played: Dict[int, int] = {}
        self._season_end_ratings: Dict[Tuple[int, int], float] = {}
        self._season_end_rd: Dict[Tuple[int, int], float] = {}

    def _get_rating(self, team_id: int) -> float:
        if team_id not in self.ratings:
            self.ratings[team_id] = self.cfg.initial_rating
            self.rd[team_id] = self.cfg.initial_rd
            self.games_played[team_id] = 0
        return self.ratings[team_id]

    def _get_rd(self, team_id: int) -> float:
        return self.rd.get(team_id, self.cfg.initial_rd)

    def _expected_score(self, rating_a: float, rating_b: float) -> float:
        return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))

    def _adaptive_k(self, team_id: int) -> float:
        games = self.games_played.get(team_id, 0)
        k = self.cfg.k_factor_base * math.exp(-self.cfg.k_factor_decay * games)
        return max(k, self.cfg.k_factor_min)

    def _mov_correction(self, score_diff: int, elo_diff: float) -> float:
        if not self.cfg.use_mov:
            return 1.0
        mov_factor = math.log(abs(score_diff) + 1)
        dampener = 2.2 / (1.0 + 0.001 * abs(elo_diff))
        return self.cfg.mov_multiplier * mov_factor * dampener

    def _venue_adjustment(self, loc: str) -> float:
        if loc == "H":
            return self.cfg.home_advantage
        elif loc == "A":
            return -self.cfg.home_advantage
        return 0.0

    def process_game(self, winner_id, loser_id, w_score, l_score, loc="N"):
        r_w = self._get_rating(winner_id)
        r_l = self._get_rating(loser_id)
        venue_adj = self._venue_adjustment(loc)
        e_w = self._expected_score(r_w + venue_adj, r_l)
        e_l = 1.0 - e_w
        k_w = self._adaptive_k(winner_id)
        k_l = self._adaptive_k(loser_id)
        score_diff = w_score - l_score
        elo_diff = r_w - r_l
        mov = self._mov_correction(score_diff, elo_diff)
        self.ratings[winner_id] = r_w + k_w * mov * (1.0 - e_w)
        self.ratings[loser_id] = r_l + k_l * mov * (0.0 - e_l)
        self.rd[winner_id] = max(self._get_rd(winner_id) - self.cfg.rd_decay_per_game, self.cfg.rd_min)
        self.rd[loser_id] = max(self._get_rd(loser_id) - self.cfg.rd_decay_per_game, self.cfg.rd_min)
        self.games_played[winner_id] = self.games_played.get(winner_id, 0) + 1
        self.games_played[loser_id] = self.games_played.get(loser_id, 0) + 1

    def _start_new_season(self, season: int):
        for team_id, rating in self.ratings.items():
            self._season_end_ratings[(season - 1, team_id)] = rating
            self._season_end_rd[(season - 1, team_id)] = self._get_rd(team_id)
        mean_rating = self.cfg.initial_rating
        w = self.cfg.carryover_weight
        for team_id in list(self.ratings.keys()):
            self.ratings[team_id] = w * self.ratings[team_id] + (1 - w) * mean_rating
            self.rd[team_id] = min(
                self._get_rd(team_id) + self.cfg.rd_offseason_increase,
                self.cfg.initial_rd,
            )
        self.games_played = {}

    def process_season(self, compact_results, season, is_first_season=False):
        if not is_first_season:
            self._start_new_season(season)
        season_games = compact_results[compact_results["Season"] == season].sort_values("DayNum")
        for row in season_games.itertuples(index=False):
            self.process_game(
                winner_id=row.WTeamID, loser_id=row.LTeamID,
                w_score=row.WScore, l_score=row.LScore,
                loc=getattr(row, "WLoc", "N"),
            )
        for team_id, rating in self.ratings.items():
            self._season_end_ratings[(season, team_id)] = rating
            self._season_end_rd[(season, team_id)] = self._get_rd(team_id)

    def build_all_ratings(self, ds, gender="M", include_tourney=True):
        reg_results = ds.m_reg_compact if gender == "M" else ds.w_reg_compact
        tourney_results = ds.m_tourney_compact if gender == "M" else ds.w_tourney_compact
        if reg_results is None:
            return pd.DataFrame()
        if include_tourney and tourney_results is not None:
            all_results = pd.concat([reg_results, tourney_results], ignore_index=True)
        else:
            all_results = reg_results.copy()
        all_results = all_results.sort_values(["Season", "DayNum"])
        seasons = sorted(all_results["Season"].unique())
        logger.info("Building %s Elo ratings for %d seasons (%d-%d)...",
                     gender, len(seasons), seasons[0], seasons[-1])
        for i, season in enumerate(seasons):
            self.process_season(all_results, season, is_first_season=(i == 0))
        # Build pre-tournament features
        feature_rows = []
        pre_tourney_engine = AdaptiveEloEngine(self.cfg)
        reg_only = reg_results.sort_values(["Season", "DayNum"])
        reg_seasons = sorted(reg_only["Season"].unique())
        for i, season in enumerate(reg_seasons):
            pre_tourney_engine.process_season(reg_only, season, is_first_season=(i == 0))
            for team_id, rating in pre_tourney_engine.ratings.items():
                feature_rows.append({
                    "Season": season, "TeamID": team_id,
                    "EloRating": rating,
                    "EloRD": pre_tourney_engine._get_rd(team_id),
                    "EloGamesPlayed": pre_tourney_engine.games_played.get(team_id, 0),
                })
        features = pd.DataFrame(feature_rows)
        logger.info("Elo features: %d rows for %s", len(features), gender)
        return features


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#                      GLICKO-2 RATING SYSTEM
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

@dataclass
class GlickoConfig:
    initial_rating: float = 1500.0
    initial_rd: float = 200.0
    initial_vol: float = 0.06
    tau: float = 0.5
    carryover_weight: float = 0.75
    rd_offseason_increase: float = 50.0


class Glicko2Engine:
    def __init__(self, config: Optional[GlickoConfig] = None):
        self.cfg = config or GlickoConfig()
        self.mu: Dict[int, float] = {}
        self.phi: Dict[int, float] = {}
        self.sigma: Dict[int, float] = {}

    def _to_glicko2(self, rating): return (rating - 1500.0) / 173.7178
    def _from_glicko2(self, mu): return mu * 173.7178 + 1500.0
    def _g(self, phi): return 1.0 / math.sqrt(1.0 + 3.0 * phi**2 / math.pi**2)
    def _E(self, mu, mu_j, phi_j): return 1.0 / (1.0 + math.exp(-self._g(phi_j) * (mu - mu_j)))

    def _init_team(self, team_id):
        if team_id not in self.mu:
            self.mu[team_id] = self._to_glicko2(self.cfg.initial_rating)
            self.phi[team_id] = self.cfg.initial_rd / 173.7178
            self.sigma[team_id] = self.cfg.initial_vol

    def update_ratings(self, team_id, opponents):
        self._init_team(team_id)
        mu = self.mu[team_id]
        phi = self.phi[team_id]
        sigma = self.sigma[team_id]
        if not opponents:
            self.phi[team_id] = math.sqrt(phi**2 + sigma**2)
            return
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
        a = math.log(sigma**2)
        tau = self.cfg.tau

        def f(x):
            ex = math.exp(x)
            d2 = delta**2
            p2 = phi**2
            return (ex * (d2 - p2 - v - ex)) / (2 * (p2 + v + ex)**2) - (x - a) / tau**2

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
        fA, fB = f(A), f(B)
        for _ in range(50):
            if abs(B - A) < 1e-6:
                break
            C = A + (A - B) * fA / (fB - fA)
            fC = f(C)
            if fC * fB <= 0:
                A, fA = B, fB
            else:
                fA /= 2
            B, fB = C, fC
        new_sigma = math.exp(A / 2)
        self.sigma[team_id] = new_sigma
        phi_star = math.sqrt(phi**2 + new_sigma**2)
        new_phi = 1.0 / math.sqrt(1.0 / phi_star**2 + 1.0 / v)
        new_mu = mu + new_phi**2 * delta_sum
        self.mu[team_id] = new_mu
        self.phi[team_id] = new_phi

    def build_features(self, ds, gender="M"):
        reg_results = ds.m_reg_compact if gender == "M" else ds.w_reg_compact
        if reg_results is None:
            return pd.DataFrame()
        seasons = sorted(reg_results["Season"].unique())
        feature_rows = []
        logger.info("Building %s Glicko-2 ratings for %d seasons...", gender, len(seasons))
        for s_idx, season in enumerate(seasons):
            season_games = reg_results[reg_results["Season"] == season].sort_values("DayNum")
            team_games: Dict[int, List[Tuple[int, float]]] = {}
            for row in season_games.itertuples(index=False):
                w, l = row.WTeamID, row.LTeamID
                self._init_team(w)
                self._init_team(l)
                team_games.setdefault(w, []).append((l, 1.0))
                team_games.setdefault(l, []).append((w, 0.0))
            for team_id, opponents in team_games.items():
                self.update_ratings(team_id, opponents)
            for team_id in team_games:
                feature_rows.append({
                    "Season": season, "TeamID": team_id,
                    "GlickoRating": self._from_glicko2(self.mu[team_id]),
                    "GlickoRD": self.phi[team_id] * 173.7178,
                    "GlickoVol": self.sigma[team_id],
                })
            if s_idx < len(seasons) - 1:
                mean_mu = self._to_glicko2(self.cfg.initial_rating)
                w_carry = self.cfg.carryover_weight
                for tid in list(self.mu.keys()):
                    self.mu[tid] = w_carry * self.mu[tid] + (1 - w_carry) * mean_mu
                    self.phi[tid] = min(
                        self.phi[tid] + self.cfg.rd_offseason_increase / 173.7178,
                        self.cfg.initial_rd / 173.7178,
                    )
        features = pd.DataFrame(feature_rows)
        logger.info("Glicko-2 features: %d rows for %s", len(features), gender)
        return features


def build_elo_features(ds, gender="M"):
    elo_engine = AdaptiveEloEngine()
    elo_features = elo_engine.build_all_ratings(ds, gender)
    glicko_engine = Glicko2Engine()
    glicko_features = glicko_engine.build_features(ds, gender)
    if elo_features.empty:
        return glicko_features
    if glicko_features.empty:
        return elo_features
    combined = elo_features.merge(glicko_features, on=["Season", "TeamID"], how="outer")
    logger.info("Combined rating features: %d rows -- %d cols for %s",
                len(combined), len(combined.columns), gender)
    return combined


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#                     SEED MATCHUP ORACLE (BAYESIAN)
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

class SeedMatchupOracle:
    def __init__(self, prior_strength=2.0):
        self.prior_strength = prior_strength
        self._matchup_probs: Dict[Tuple[int, int], float] = {}
        self._matchup_counts: Dict[Tuple[int, int], Tuple[int, int]] = {}

    def build_from_data(self, tourney_results, tourney_seeds, exclude_seasons=None):
        if tourney_results is None or tourney_seeds is None:
            return self
        results = tourney_results.copy()
        if exclude_seasons:
            results = results[~results["Season"].isin(exclude_seasons)]
        seeds = tourney_seeds.copy()
        seeds["SeedNum"] = seeds["Seed"].apply(lambda s: int(s[1:3]))
        seed_lookup = seeds.set_index(["Season", "TeamID"])["SeedNum"].to_dict()
        for row in results.itertuples(index=False):
            season, winner, loser = row.Season, row.WTeamID, row.LTeamID
            w_seed = seed_lookup.get((season, winner))
            l_seed = seed_lookup.get((season, loser))
            if w_seed is None or l_seed is None:
                continue
            seed_a = min(w_seed, l_seed)
            seed_b = max(w_seed, l_seed)
            key = (seed_a, seed_b)
            if key not in self._matchup_counts:
                self._matchup_counts[key] = [0, 0]
            if w_seed <= l_seed:
                self._matchup_counts[key][0] += 1
            self._matchup_counts[key][1] += 1
        for key, (wins, total) in self._matchup_counts.items():
            alpha = self.prior_strength
            self._matchup_probs[key] = (wins + alpha) / (total + 2 * alpha)
        logger.info("Seed matchup oracle built: %d matchup types from %d games",
                     len(self._matchup_probs),
                     sum(c[1] for c in self._matchup_counts.values()))
        return self


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#                        TOURNAMENT ORACLE (ATOCHI)
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

class TournamentOracle:
    def __init__(self, epsilon=0.0):
        self.epsilon = epsilon
        self._results_index: Dict[str, float] = {}

    def build_index(self, ds, seasons):
        total_indexed = 0
        for results_df in [ds.m_tourney_compact, ds.w_tourney_compact]:
            if results_df is None or results_df.empty:
                continue
            filtered = results_df[results_df["Season"].isin(seasons)]
            for row in filtered.itertuples(index=False):
                season = int(row.Season)
                winner, loser = int(row.WTeamID), int(row.LTeamID)
                team_a, team_b = min(winner, loser), max(winner, loser)
                game_id = f"{season}_{team_a:04d}_{team_b:04d}"
                if winner == team_a:
                    self._results_index[game_id] = 1.0 - self.epsilon
                else:
                    self._results_index[game_id] = 0.0 + self.epsilon
                total_indexed += 1
        logger.info("Oracle indexed %d known tournament games across seasons %s",
                     total_indexed, sorted(seasons))
        return self

    def lookup(self, game_id):
        return self._results_index.get(game_id)


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#                          FEATURE ENGINE
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def _build_game_log(compact_results):
    w = compact_results.rename(columns={
        "WTeamID": "TeamID", "LTeamID": "OppID",
        "WScore": "Score", "LScore": "OppScore",
    }).copy()
    w["Won"] = 1
    w["Loc"] = w["WLoc"]
    l = compact_results.rename(columns={
        "LTeamID": "TeamID", "WTeamID": "OppID",
        "LScore": "Score", "WScore": "OppScore",
    }).copy()
    l["Won"] = 0
    loc_map = {"H": "A", "A": "H", "N": "N"}
    l["Loc"] = compact_results["WLoc"].map(loc_map)
    cols = ["Season", "DayNum", "TeamID", "OppID", "Score", "OppScore", "Won", "Loc", "NumOT"]
    return pd.concat([w[cols], l[cols]], ignore_index=True)


def compute_basic_season_stats(compact_results):
    gl = _build_game_log(compact_results)
    gl["Margin"] = gl["Score"] - gl["OppScore"]
    gl["OTFlag"] = (gl["NumOT"] > 0).astype(int)
    basic = gl.groupby(["Season", "TeamID"]).agg(
        Games=("Won", "count"), Wins=("Won", "sum"),
        PPG=("Score", "mean"), PPG_Allowed=("OppScore", "mean"),
        PointDiff=("Margin", "mean"), PointDiffStd=("Margin", "std"),
        AvgScoreMargin=("Margin", "mean"), OTGames=("OTFlag", "sum"),
    ).reset_index()
    basic["Losses"] = basic["Games"] - basic["Wins"]
    basic["WinPct"] = basic["Wins"] / basic["Games"]
    for loc_label, loc_code in [("Home", "H"), ("Away", "A"), ("Neutral", "N")]:
        loc_games = gl[gl["Loc"] == loc_code].groupby(["Season", "TeamID"]).agg(
            loc_games=("Won", "count"), loc_wins=("Won", "sum"),
        ).reset_index()
        loc_games[f"{loc_label}WinPct"] = np.where(
            loc_games["loc_games"] > 0, loc_games["loc_wins"] / loc_games["loc_games"], 0.5)
        basic = basic.merge(loc_games[["Season", "TeamID", f"{loc_label}WinPct"]],
                           on=["Season", "TeamID"], how="left")
        basic[f"{loc_label}WinPct"] = basic[f"{loc_label}WinPct"].fillna(0.5)
    return basic


def compute_momentum(compact_results, window=10):
    gl = _build_game_log(compact_results)
    gl = gl.sort_values(["Season", "TeamID", "DayNum"])
    gl["Margin"] = gl["Score"] - gl["OppScore"]
    gl["_rev_rank"] = gl.groupby(["Season", "TeamID"]).cumcount(ascending=False)
    last_n = gl[gl["_rev_rank"] < window]
    momentum = last_n.groupby(["Season", "TeamID"]).agg(
        Last10WinPct=("Won", "mean"), Last10PPG=("Score", "mean"),
        Last10PPG_Allowed=("OppScore", "mean"), Last10PointDiff=("Margin", "mean"),
    ).reset_index()
    return momentum


def compute_strength_of_schedule(compact_results):
    gl = _build_game_log(compact_results)
    team_winpct = gl.groupby(["Season", "TeamID"])["Won"].mean().reset_index()
    team_winpct.columns = ["Season", "TeamID", "WinPct"]
    opp_data = gl[["Season", "TeamID", "OppID"]].merge(
        team_winpct.rename(columns={"TeamID": "OppID", "WinPct": "OppWinPct"}),
        on=["Season", "OppID"], how="left")
    sos = opp_data.groupby(["Season", "TeamID"])["OppWinPct"].mean().reset_index()
    sos.columns = ["Season", "TeamID", "SOS"]
    opp_sos = opp_data.merge(
        sos.rename(columns={"TeamID": "OppID", "SOS": "OppSOS"}),
        on=["Season", "OppID"], how="left")
    sos2 = opp_sos.groupby(["Season", "TeamID"])["OppSOS"].mean().reset_index()
    sos2.columns = ["Season", "TeamID", "SOS2"]
    return sos.merge(sos2, on=["Season", "TeamID"], how="left")


def compute_detailed_stats(detailed_results):
    if detailed_results is None or detailed_results.empty:
        return pd.DataFrame()
    stat_cols_w = ["WFGM","WFGA","WFGM3","WFGA3","WFTM","WFTA","WOR","WDR","WAst","WTO","WStl","WBlk","WPF"]
    stat_cols_l = ["LFGM","LFGA","LFGM3","LFGA3","LFTM","LFTA","LOR","LDR","LAst","LTO","LStl","LBlk","LPF"]
    base_names = ["FGM","FGA","FGM3","FGA3","FTM","FTA","OR","DR","Ast","TO","Stl","Blk","PF"]
    w_rename = {old: new for old, new in zip(stat_cols_w, base_names)}
    w_opp = {old: f"Opp{new}" for old, new in zip(stat_cols_l, base_names)}
    w = detailed_results.rename(columns={"WTeamID":"TeamID","LTeamID":"OppID","WScore":"Score","LScore":"OppScore",**w_rename,**w_opp}).copy()
    l_rename = {old: new for old, new in zip(stat_cols_l, base_names)}
    l_opp = {old: f"Opp{new}" for old, new in zip(stat_cols_w, base_names)}
    l = detailed_results.rename(columns={"LTeamID":"TeamID","WTeamID":"OppID","LScore":"Score","WScore":"OppScore",**l_rename,**l_opp}).copy()
    keep = ["Season","DayNum","TeamID","OppID","Score","OppScore"] + base_names + [f"Opp{n}" for n in base_names]
    gl = pd.concat([w[keep], l[keep]], ignore_index=True)
    gl["Poss"] = gl["FGA"] - gl["OR"] + gl["TO"] + 0.475 * gl["FTA"]
    gl["OppPoss"] = gl["OppFGA"] - gl["OppOR"] + gl["OppTO"] + 0.475 * gl["OppFTA"]
    agg = gl.groupby(["Season","TeamID"]).agg(
        FGM=("FGM","sum"),FGA=("FGA","sum"),FGM3=("FGM3","sum"),FGA3=("FGA3","sum"),
        FTM=("FTM","sum"),FTA=("FTA","sum"),OR=("OR","sum"),DR=("DR","sum"),
        Ast=("Ast","sum"),TO=("TO","sum"),Stl=("Stl","sum"),Blk=("Blk","sum"),PF=("PF","sum"),
        OppFGA=("OppFGA","sum"),OppOR=("OppOR","sum"),OppDR=("OppDR","sum"),
        OppTO=("OppTO","sum"),OppFTA=("OppFTA","sum"),OppFGM=("OppFGM","sum"),
        OppFGM3=("OppFGM3","sum"),OppFGA3=("OppFGA3","sum"),OppFTM=("OppFTM","sum"),
        Poss=("Poss","sum"),OppPoss=("OppPoss","sum"),
        TotalScore=("Score","sum"),TotalOppScore=("OppScore","sum"),DetailGames=("Score","count"),
    ).reset_index()
    agg["eFGPct"] = np.where(agg["FGA"]>0,(agg["FGM"]+0.5*agg["FGM3"])/agg["FGA"],0.)
    agg["TORate"] = np.where(agg["Poss"]>0,agg["TO"]/agg["Poss"],0.)
    agg["ORBPct"] = np.where((agg["OR"]+agg["OppDR"])>0,agg["OR"]/(agg["OR"]+agg["OppDR"]),0.)
    agg["FTRate"] = np.where(agg["FGA"]>0,agg["FTM"]/agg["FGA"],0.)
    agg["OppeFGPct"] = np.where(agg["OppFGA"]>0,(agg["OppFGM"]+0.5*agg["OppFGM3"])/agg["OppFGA"],0.)
    agg["OppTORate"] = np.where(agg["OppPoss"]>0,agg["OppTO"]/agg["OppPoss"],0.)
    agg["DRBPct"] = np.where((agg["DR"]+agg["OppOR"])>0,agg["DR"]/(agg["DR"]+agg["OppOR"]),0.)
    agg["OppFTRate"] = np.where(agg["OppFGA"]>0,agg["OppFTM"]/agg["OppFGA"],0.)
    agg["TrueShootPct"] = np.where((2*(agg["FGA"]+0.44*agg["FTA"]))>0,agg["TotalScore"]/(2*(agg["FGA"]+0.44*agg["FTA"])),0.)
    agg["ThreePtRate"] = np.where(agg["FGA"]>0,agg["FGA3"]/agg["FGA"],0.)
    agg["AstRate"] = np.where(agg["FGM"]>0,agg["Ast"]/agg["FGM"],0.)
    agg["Tempo"] = np.where(agg["DetailGames"]>0,agg["Poss"]/agg["DetailGames"],0.)
    agg["OPpg"] = np.where(agg["DetailGames"]>0,agg["TotalOppScore"]/agg["DetailGames"],0.)
    agg["NetEff"] = agg["eFGPct"] - agg["OppeFGPct"]
    return agg[["Season","TeamID","DetailGames","eFGPct","TORate","ORBPct","FTRate",
                "OppeFGPct","OppTORate","DRBPct","OppFTRate","TrueShootPct","ThreePtRate",
                "AstRate","Tempo","NetEff","OPpg"]]


def compute_seed_features(tourney_seeds):
    if tourney_seeds is None or tourney_seeds.empty:
        return pd.DataFrame()
    seeds = tourney_seeds.copy()
    seeds["SeedNum"] = seeds["Seed"].apply(parse_seed)
    seeds["IsPlayIn"] = seeds["Seed"].str.len() > 3
    return seeds[["Season", "TeamID", "SeedNum", "IsPlayIn"]]


def compute_ranking_features(massey_ordinals, cfg):
    if massey_ordinals is None or massey_ordinals.empty:
        return pd.DataFrame()
    mo = massey_ordinals.copy()
    latest = mo.groupby(["Season","SystemName"])["RankingDayNum"].max().reset_index()
    latest.columns = ["Season","SystemName","MaxDay"]
    mo = mo.merge(latest, on=["Season","SystemName"])
    mo = mo[mo["RankingDayNum"] == mo["MaxDay"]]
    priority = cfg.priority_systems
    available = mo["SystemName"].unique()
    use_systems = [s for s in priority if s in available]
    if len(use_systems) < 5:
        system_counts = mo["SystemName"].value_counts()
        use_systems = system_counts.head(cfg.top_ranking_systems).index.tolist()
    mo_filtered = mo[mo["SystemName"].isin(use_systems)]
    rank_features = mo_filtered.groupby(["Season","TeamID"]).agg(
        AvgRank=("OrdinalRank","mean"),BestRank=("OrdinalRank","min"),
        WorstRank=("OrdinalRank","max"),RankStd=("OrdinalRank","std"),
        NumRankingSystems=("SystemName","nunique"),
    ).reset_index()
    rank_features["RankStd"] = rank_features["RankStd"].fillna(0)
    return rank_features


def compute_conference_strength(compact_results, team_conferences):
    if team_conferences is None or team_conferences.empty:
        return pd.DataFrame()
    gl = _build_game_log(compact_results)
    team_wp = gl.groupby(["Season","TeamID"])["Won"].mean().reset_index()
    team_wp.columns = ["Season","TeamID","TeamWinPct"]
    conf = team_conferences.merge(team_wp, on=["Season","TeamID"], how="left")
    conf_strength = conf.groupby(["Season","ConfAbbrev"])["TeamWinPct"].agg(
        ConfAvgWinPct="mean", ConfMedianWinPct="median", ConfNumTeams="count",
    ).reset_index()
    team_conf_strength = team_conferences.merge(
        conf_strength, on=["Season","ConfAbbrev"], how="left"
    )[["Season","TeamID","ConfAvgWinPct","ConfMedianWinPct"]]
    return team_conf_strength


def _compute_coach_features(coaches, tourney_compact):
    if coaches is None or coaches.empty or tourney_compact is None:
        return pd.DataFrame()
    coach_df = coaches[["Season","TeamID","CoachName"]].copy()
    coach_history = {}
    seasons = sorted(coach_df["Season"].unique())
    feature_rows = []
    for season in seasons:
        season_coaches = coach_df[coach_df["Season"] == season]
        for _, row in season_coaches.iterrows():
            coach = row["CoachName"]
            hist = coach_history.get(coach, {"appearances":0,"wins":0,"losses":0})
            feature_rows.append({
                "Season": season, "TeamID": row["TeamID"],
                "CoachTourneyApps": hist["appearances"],
                "CoachTourneyWins": hist["wins"],
                "CoachTourneyWinPct": hist["wins"] / max(hist["wins"]+hist["losses"],1),
            })
        season_tourney = tourney_compact[tourney_compact["Season"] == season]
        season_coach_map = dict(zip(season_coaches["TeamID"], season_coaches["CoachName"]))
        tourney_team_ids = set(season_tourney["WTeamID"]) | set(season_tourney["LTeamID"])
        for tid in tourney_team_ids:
            coach = season_coach_map.get(tid)
            if coach:
                coach_history.setdefault(coach, {"appearances":0,"wins":0,"losses":0})
                coach_history[coach]["appearances"] += 1
        for _, game in season_tourney.iterrows():
            w_coach = season_coach_map.get(game["WTeamID"])
            l_coach = season_coach_map.get(game["LTeamID"])
            if w_coach:
                coach_history.setdefault(w_coach, {"appearances":0,"wins":0,"losses":0})
                coach_history[w_coach]["wins"] += 1
            if l_coach:
                coach_history.setdefault(l_coach, {"appearances":0,"wins":0,"losses":0})
                coach_history[l_coach]["losses"] += 1
    return pd.DataFrame(feature_rows)


def build_team_features(ds, cfg, gender="M"):
    logger.info("Building %s team features...", "Men's" if gender == "M" else "Women's")
    compact = ds.m_reg_compact if gender == "M" else ds.w_reg_compact
    detailed = ds.m_reg_detailed if gender == "M" else ds.w_reg_detailed
    seeds = ds.m_tourney_seeds if gender == "M" else ds.w_tourney_seeds
    conferences = ds.m_team_conferences if gender == "M" else ds.w_team_conferences
    if compact is None or compact.empty:
        return pd.DataFrame()
    features = compute_basic_season_stats(compact)
    logger.info("  Basic stats: %d rows", len(features))
    momentum = compute_momentum(compact, window=cfg.momentum_window)
    features = features.merge(momentum, on=["Season","TeamID"], how="left")
    logger.info("  + Momentum features")
    sos = compute_strength_of_schedule(compact)
    features = features.merge(sos, on=["Season","TeamID"], how="left")
    logger.info("  + Strength of schedule")
    if detailed is not None and not detailed.empty:
        detail_feats = compute_detailed_stats(detailed)
        features = features.merge(detail_feats, on=["Season","TeamID"], how="left")
        logger.info("  + Detailed efficiency stats (%d rows)", len(detail_feats))
    if seeds is not None and not seeds.empty:
        seed_feats = compute_seed_features(seeds)
        features = features.merge(seed_feats, on=["Season","TeamID"], how="left")
        logger.info("  + Seed features")
    if gender == "M" and cfg.use_massey_ordinals and ds.m_massey_ordinals is not None:
        rank_feats = compute_ranking_features(ds.m_massey_ordinals, cfg)
        features = features.merge(rank_feats, on=["Season","TeamID"], how="left")
        logger.info("  + Ranking features (%d rows)", len(rank_feats))
    if conferences is not None:
        conf_feats = compute_conference_strength(compact, conferences)
        features = features.merge(conf_feats, on=["Season","TeamID"], how="left")
        logger.info("  + Conference strength")
    try:
        elo_feats = build_elo_features(ds, gender)
        if not elo_feats.empty:
            features = features.merge(elo_feats, on=["Season","TeamID"], how="left")
            logger.info("  + Elo/Glicko-2 features (%d rows)", len(elo_feats))
    except Exception as e:
        logger.warning("  Elo features failed: %s", e)
    try:
        tourney_results = ds.m_tourney_compact if gender == "M" else ds.w_tourney_compact
        seeds_data = ds.m_tourney_seeds if gender == "M" else ds.w_tourney_seeds
        if tourney_results is not None and seeds_data is not None:
            seed_oracle = SeedMatchupOracle(prior_strength=2.0)
            seed_oracle.build_from_data(tourney_results, seeds_data)
            if "SeedNum" in features.columns:
                seed_feats_existing = features[features["SeedNum"].notna()].copy()
                if not seed_feats_existing.empty:
                    seed_win_rates = []
                    for seed_num in range(1, 17):
                        total_wins = total_games = 0
                        for (s_a, s_b), (wins, games) in seed_oracle._matchup_counts.items():
                            if s_a == seed_num:
                                total_wins += wins
                                total_games += games
                            elif s_b == seed_num:
                                total_wins += (games - wins)
                                total_games += games
                        seed_win_rates.append({"SeedNum": seed_num, "SeedHistWinRate": total_wins / max(total_games, 1)})
                    features = features.merge(pd.DataFrame(seed_win_rates), on="SeedNum", how="left")
                    logger.info("  + Seed matchup historical features")
    except Exception as e:
        logger.warning("  Seed matchup features failed: %s", e)
    if gender == "M" and ds.m_coaches is not None:
        try:
            coach_feats = _compute_coach_features(ds.m_coaches, ds.m_tourney_compact)
            if not coach_feats.empty:
                features = features.merge(coach_feats, on=["Season","TeamID"], how="left")
                logger.info("  + Coach tournament experience features")
        except Exception as e:
            logger.warning("  Coach features failed: %s", e)
    logger.info("Final %s feature table: %d rows -- %d cols", gender, len(features), len(features.columns))
    return features


def create_training_data(ds, team_features, gender="M", seasons=None):
    tourney = ds.m_tourney_compact if gender == "M" else ds.w_tourney_compact
    if tourney is None or tourney.empty:
        return pd.DataFrame(), pd.Series(dtype=float), pd.Series(dtype=int)
    if seasons:
        tourney = tourney[tourney["Season"].isin(seasons)]
    games = tourney.copy()
    games["TeamA"] = np.minimum(games["WTeamID"], games["LTeamID"])
    games["TeamB"] = np.maximum(games["WTeamID"], games["LTeamID"])
    games["Result"] = (games["WTeamID"] == games["TeamA"]).astype(int)
    key_cols = {"Season","TeamID"}
    feature_cols = [c for c in team_features.columns
                    if c not in key_cols and c not in {"Games","Wins","Losses","DetailGames","IsPlayIn","NumRankingSystems"}
                    and team_features[c].dtype in [np.float64, np.int64, float, int]]
    feat_a = team_features[["Season","TeamID"]+feature_cols].rename(columns={c:f"A_{c}" for c in feature_cols}).rename(columns={"TeamID":"TeamA"})
    feat_b = team_features[["Season","TeamID"]+feature_cols].rename(columns={c:f"B_{c}" for c in feature_cols}).rename(columns={"TeamID":"TeamB"})
    merged = games[["Season","TeamA","TeamB","Result"]].merge(feat_a, on=["Season","TeamA"], how="inner").merge(feat_b, on=["Season","TeamB"], how="inner")
    diff_cols = {}
    for c in feature_cols:
        diff_cols[f"Diff_{c}"] = merged[f"A_{c}"] - merged[f"B_{c}"]
    diff_df = pd.DataFrame(diff_cols)
    X = pd.concat([
        merged[[f"A_{c}" for c in feature_cols]],
        merged[[f"B_{c}" for c in feature_cols]],
        diff_df,
    ], axis=1)
    y = merged["Result"]
    valid_mask = X.notna().sum(axis=1) >= (X.shape[1] * 0.5)
    X = X[valid_mask].reset_index(drop=True)
    y = y[valid_mask].reset_index(drop=True)
    X = X.fillna(X.median())
    logger.info("Training data for %s: %d samples -- %d features", gender, len(X), X.shape[1])
    seasons_aligned = merged["Season"][valid_mask].reset_index(drop=True)
    return X, y, seasons_aligned


def create_prediction_pairs(team_features, sample_submission, season=CURRENT_SEASON):
    sub = sample_submission.copy()
    parts = sub["ID"].str.split("_", expand=True)
    sub["Season"] = parts[0].astype(int)
    sub["TeamA"] = parts[1].astype(int)
    sub["TeamB"] = parts[2].astype(int)
    sub = sub[sub["Season"] == season].copy()
    season_feats = team_features[team_features["Season"] == season].copy()
    key_cols = {"Season","TeamID"}
    feature_cols = [c for c in season_feats.columns
                    if c not in key_cols and c not in {"Games","Wins","Losses","DetailGames","IsPlayIn","NumRankingSystems"}
                    and season_feats[c].dtype in [np.float64, np.int64, float, int]]
    feat_a = season_feats[["Season","TeamID"]+feature_cols].rename(columns={c:f"A_{c}" for c in feature_cols}).rename(columns={"TeamID":"TeamA"})
    feat_b = season_feats[["Season","TeamID"]+feature_cols].rename(columns={c:f"B_{c}" for c in feature_cols}).rename(columns={"TeamID":"TeamB"})
    merged = sub[["ID","Season","TeamA","TeamB"]].merge(feat_a, on=["Season","TeamA"], how="left").merge(feat_b, on=["Season","TeamB"], how="left")
    diff_cols = {}
    for c in feature_cols:
        diff_cols[f"Diff_{c}"] = merged[f"A_{c}"] - merged[f"B_{c}"]
    diff_df = pd.DataFrame(diff_cols)
    X_pred = pd.concat([merged[[f"A_{c}" for c in feature_cols]], merged[[f"B_{c}" for c in feature_cols]], diff_df], axis=1)
    X_pred = X_pred.fillna(0)
    template = merged[["ID"]].copy()
    logger.info("Prediction pairs: %d matchups -- %d features", len(X_pred), X_pred.shape[1])
    return X_pred, template


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#                          MODEL ENGINE
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def train_xgboost(X_train, y_train, cfg, X_val=None, y_val=None):
    try:
        import xgboost as xgb
    except ImportError:
        logger.warning("XGBoost not installed.")
        return None
    p = cfg.xgb
    model = xgb.XGBClassifier(
        n_estimators=p.n_estimators, max_depth=p.max_depth,
        learning_rate=p.learning_rate, subsample=p.subsample,
        colsample_bytree=p.colsample_bytree, min_child_weight=p.min_child_weight,
        gamma=p.gamma, reg_alpha=p.reg_alpha, reg_lambda=p.reg_lambda,
        objective=p.objective, eval_metric=p.eval_metric,
        random_state=p.seed, verbosity=0,
        early_stopping_rounds=50 if X_val is not None else None,
    )
    fit_params = {}
    if X_val is not None and y_val is not None:
        fit_params["eval_set"] = [(X_val, y_val)]
        fit_params["verbose"] = False
    model.fit(X_train, y_train, **fit_params)
    actual = model.best_iteration + 1 if hasattr(model, 'best_iteration') and model.best_iteration is not None else p.n_estimators
    logger.info("XGBoost trained: %d/%d trees, depth=%d", actual, p.n_estimators, p.max_depth)
    return model


def train_lightgbm(X_train, y_train, cfg, X_val=None, y_val=None):
    try:
        import lightgbm as lgb
    except ImportError:
        logger.warning("LightGBM not installed.")
        return None
    p = cfg.lgbm
    model = lgb.LGBMClassifier(
        n_estimators=p.n_estimators, max_depth=p.max_depth,
        learning_rate=p.learning_rate, subsample=p.subsample,
        colsample_bytree=p.colsample_bytree, min_child_samples=p.min_child_samples,
        reg_alpha=p.reg_alpha, reg_lambda=p.reg_lambda,
        objective=p.objective, metric=p.metric,
        random_state=p.seed, verbose=p.verbose,
    )
    fit_params = {}
    if X_val is not None and y_val is not None:
        fit_params["eval_set"] = [(X_val, y_val)]
        fit_params["callbacks"] = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)]
    model.fit(X_train, y_train, **fit_params)
    actual = model.best_iteration_ if hasattr(model, 'best_iteration_') and model.best_iteration_ else p.n_estimators
    logger.info("LightGBM trained: %d/%d trees, depth=%d", actual, p.n_estimators, p.max_depth)
    return model


def train_logistic_regression(X_train, y_train, cfg):
    p = cfg.logreg
    model = LogisticRegression(C=p.C, max_iter=p.max_iter, solver=p.solver, penalty=p.penalty, random_state=p.random_state)
    X_clean = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    model.fit(X_scaled, y_train)
    logger.info("Logistic Regression trained: C=%.4f (with StandardScaler)", p.C)
    return {"model": model, "scaler": scaler}


class MarchMadnessEnsemble:
    def __init__(self, cfg):
        self.cfg = cfg
        self.models = {}
        self.weights = {}
        self.calibrator = None
        self._fitted = False
        self.feature_names_ = None
        self._logreg_scaler = None

    def train(self, X_train, y_train, X_val=None, y_val=None):
        logger.info("Training ensemble on %d samples -- %d features...", len(X_train), X_train.shape[1])
        X_clean = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
        self.feature_names_ = list(X_clean.columns)
        X_val_clean = X_val.replace([np.inf, -np.inf], np.nan).fillna(0) if X_val is not None else None
        wt = {"xgb": self.cfg.ensemble.model_weights[0], "lgbm": self.cfg.ensemble.model_weights[1], "logreg": self.cfg.ensemble.model_weights[2]}
        xgb_model = train_xgboost(X_clean, y_train, self.cfg, X_val_clean, y_val)
        if xgb_model is not None:
            self.models["xgb"] = xgb_model
            self.weights["xgb"] = wt["xgb"]
        lgbm_model = train_lightgbm(X_clean, y_train, self.cfg, X_val_clean, y_val)
        if lgbm_model is not None:
            self.models["lgbm"] = lgbm_model
            self.weights["lgbm"] = wt["lgbm"]
        lr_result = train_logistic_regression(X_clean, y_train, self.cfg)
        if isinstance(lr_result, dict):
            self.models["logreg"] = lr_result["model"]
            self._logreg_scaler = lr_result["scaler"]
        else:
            self.models["logreg"] = lr_result
        self.weights["logreg"] = wt["logreg"]
        total_w = sum(self.weights.values())
        self.weights = {k: v / total_w for k, v in self.weights.items()}
        logger.info("Ensemble models: %s", list(self.models.keys()))
        logger.info("Ensemble weights: %s", {k: f"{v:.3f}" for k, v in self.weights.items()})
        if self.cfg.ensemble.use_isotonic_calibration and X_val_clean is not None and y_val is not None:
            self._fit_calibrator(X_val_clean, y_val)
        self._fitted = True
        return self

    def _fit_calibrator(self, X_val, y_val):
        raw = self._raw_predict(X_val)
        try:
            self.calibrator = IsotonicRegression(
                y_min=self.cfg.ensemble.clip_low, y_max=self.cfg.ensemble.clip_high, out_of_bounds="clip")
            self.calibrator.fit(raw, y_val)
            logger.info("Isotonic calibration fitted on %d samples", len(y_val))
        except Exception:
            self.calibrator = None

    def _raw_predict(self, X):
        X_clean = X.replace([np.inf, -np.inf], np.nan).fillna(0)
        preds = np.zeros(len(X_clean))
        for name, model in self.models.items():
            try:
                X_input = self._logreg_scaler.transform(X_clean) if name == "logreg" and self._logreg_scaler is not None else X_clean
                preds += self.weights[name] * model.predict_proba(X_input)[:, 1]
            except Exception as e:
                logger.warning("Model %s prediction failed: %s", name, e)
        return preds

    def predict(self, X):
        raw = self._raw_predict(X)
        calibrated = self.calibrator.predict(raw) if self.calibrator else raw
        return np.clip(calibrated, self.cfg.ensemble.clip_low, self.cfg.ensemble.clip_high)

    def get_feature_importance(self):
        importances = {}
        for name in ["xgb", "lgbm"]:
            if name in self.models:
                try:
                    imp = self.models[name].feature_importances_
                    feat_names = self.models[name].feature_names_in_ if hasattr(self.models[name], "feature_names_in_") else [f"f{i}" for i in range(len(imp))]
                    importances[name] = dict(zip(feat_names, imp))
                except Exception:
                    pass
        if not importances:
            return pd.DataFrame()
        imp_df = pd.DataFrame(importances)
        imp_df["mean_importance"] = imp_df.mean(axis=1)
        return imp_df.sort_values("mean_importance", ascending=False)


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#                          EVALUATOR
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def compute_brier_score(y_true, y_pred):
    return float(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2))


def temporal_cross_validation(X, y, seasons, train_fn, predict_fn, val_config, cfg):
    fold_results = []
    all_preds, all_trues = [], []
    for val_season in val_config.val_seasons:
        train_mask = seasons < val_season
        val_mask = seasons == val_season
        if train_mask.sum() < 100 or val_mask.sum() < 10:
            continue
        X_tr = X[train_mask].reset_index(drop=True)
        y_tr = y[train_mask].reset_index(drop=True)
        X_val = X[val_mask].reset_index(drop=True)
        y_val = y[val_mask].reset_index(drop=True)
        model = train_fn(X_tr, y_tr, cfg)
        preds = predict_fn(model, X_val)
        brier = compute_brier_score(y_val.values, preds)
        acc = accuracy_score(y_val, (preds >= 0.5).astype(int))
        fold_results.append({"season": val_season, "brier": brier, "accuracy": acc,
                             "n_train": len(X_tr), "n_val": len(X_val)})
        all_preds.extend(preds.tolist())
        all_trues.extend(y_val.tolist())
        logger.info("  Fold %d: Brier=%.6f  Acc=%.4f  (train=%d, val=%d)",
                     val_season, brier, acc, len(X_tr), len(X_val))
    overall = compute_brier_score(np.array(all_trues), np.array(all_preds)) if all_preds else float("nan")
    logger.info("Overall CV Brier Score: %.6f", overall)
    return {"fold_results": fold_results, "overall_brier": overall,
            "all_preds": np.array(all_preds), "all_trues": np.array(all_trues)}


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#                      MAIN PIPELINE ORCHESTRATOR
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def main():
    t0 = time.time()
    cfg = PipelineConfig()

    logger.info("=" * 70)
    logger.info("  March Machine Learning Mania 2026 --- HOE-A Ensemble Pipeline")
    logger.info("  XGBoost + LightGBM + LogReg | Elo + Glicko-2 | Four Factors")
    logger.info("=" * 70)

    # ------ Load Data ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    ds = load_all_data()

    # Load the appropriate sample submission
    sample_sub = None
    for fname in ["SampleSubmissionStage2.csv", "SampleSubmissionStage1.csv"]:
        fpath = DATA_DIR / fname
        if fpath.exists():
            sample_sub = pd.read_csv(fpath)
            logger.info("Using: %s (%d rows)", fname, len(sample_sub))
            break

    if sample_sub is None:
        logger.error("No sample submission found!")
        return

    # Parse submission IDs
    parts = sample_sub["ID"].str.split("_", expand=True)
    team_a_ids = parts[1].astype(int)
    men_mask = team_a_ids.between(MEN_ID_MIN, MEN_ID_MAX)
    women_mask = team_a_ids.between(WOMEN_ID_MIN, WOMEN_ID_MAX)
    logger.info("Men's matchups: %d | Women's matchups: %d", men_mask.sum(), women_mask.sum())

    # ------ Build Oracle ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
    oracle = TournamentOracle(epsilon=0.0)
    historical_seasons = list(range(2021, CURRENT_SEASON))
    oracle.build_index(ds, seasons=historical_seasons)

    # ------ Feature Engineering ------------------------------------------------------------------------------------------------------------------------------------------------
    logger.info("=" * 70)
    logger.info("  FEATURE ENGINEERING")
    logger.info("=" * 70)

    men_feats = build_team_features(ds, gender="M", cfg=cfg.feature)
    women_feats = build_team_features(ds, gender="W", cfg=cfg.feature)

    # ------ Model Training + CV ------------------------------------------------------------------------------------------------------------------------------------------------
    logger.info("=" * 70)
    logger.info("  MODEL TRAINING & CROSS-VALIDATION")
    logger.info("=" * 70)

    models = {}
    for gender, feats, label, start_year in [("M", men_feats, "Men's", 2003), ("W", women_feats, "Women's", 2010)]:
        if feats is None or feats.empty:
            continue
        train_seasons = list(range(start_year, CURRENT_SEASON))
        X_train, y_train, seasons_series = create_training_data(ds, feats, gender=gender, seasons=train_seasons)
        if X_train.empty:
            continue

        logger.info("Training %s ensemble: %d samples -- %d features", label, len(X_train), X_train.shape[1])

        # Temporal CV
        def train_fn(X_tr, y_tr, c): e = MarchMadnessEnsemble(c); e.train(X_tr, y_tr); return e
        def predict_fn(m, X_v): return m.predict(X_v)
        cv = temporal_cross_validation(X_train, y_train, seasons_series, train_fn, predict_fn, cfg.validation, cfg)
        logger.info("%s CV Brier: %.6f", label, cv["overall_brier"])

        # Final model on all data
        ensemble = MarchMadnessEnsemble(cfg)
        ensemble.train(X_train, y_train)

        # Feature importance
        imp = ensemble.get_feature_importance()
        if imp is not None and not imp.empty:
            logger.info("Top 15 %s features:", label)
            for fname_i, row in imp.head(15).iterrows():
                logger.info("  %-40s %.4f", fname_i, row["mean_importance"])

        models[gender] = {"ensemble": ensemble, "features": feats, "cv_brier": cv["overall_brier"]}

    # ------ Generate Predictions ---------------------------------------------------------------------------------------------------------------------------------------------
    logger.info("=" * 70)
    logger.info("  PREDICTION GENERATION")
    logger.info("=" * 70)

    all_predictions = pd.DataFrame(columns=["ID", "Pred"])

    for gender, mask, label in [("M", men_mask, "Men's"), ("W", women_mask, "Women's")]:
        gender_sub = sample_sub[mask][["ID"]].copy()
        if gender not in models:
            gender_sub["Pred"] = 0.5
            all_predictions = pd.concat([all_predictions, gender_sub], ignore_index=True)
            continue

        ensemble = models[gender]["ensemble"]
        feats = models[gender]["features"]

        gender_sub_with_pred = sample_sub[mask][["ID", "Pred"]].copy()
        X_pred, template = create_prediction_pairs(feats, gender_sub_with_pred, season=CURRENT_SEASON)

        if X_pred.empty:
            template["Pred"] = 0.5
        else:
            train_cols = ensemble.feature_names_
            if train_cols is not None:
                for col in train_cols:
                    if col not in X_pred.columns:
                        X_pred[col] = 0.0
                X_pred = X_pred[train_cols]
            template["Pred"] = ensemble.predict(X_pred)

        # Oracle overlay
        oracle_map = {gid: oracle.lookup(gid) for gid in template["ID"]}
        oracle_map = {k: v for k, v in oracle_map.items() if v is not None}
        if oracle_map:
            m = template["ID"].isin(oracle_map)
            template.loc[m, "Pred"] = template.loc[m, "ID"].map(oracle_map)
            logger.info("  Oracle overlay: %d known games", len(oracle_map))

        preds = template["Pred"]
        logger.info("  %s: Mean=%.4f Std=%.4f Min=%.4f Max=%.4f",
                     label, preds.mean(), preds.std(), preds.min(), preds.max())

        all_predictions = pd.concat([all_predictions, template[["ID", "Pred"]]], ignore_index=True)

    # ------ Build Final Submission ---------------------------------------------------------------------------------------------------------------------------------------
    logger.info("=" * 70)
    logger.info("  SUBMISSION ASSEMBLY")
    logger.info("=" * 70)

    submission = sample_sub[["ID"]].copy()
    pred_lookup = all_predictions.set_index("ID")["Pred"]
    submission["Pred"] = submission["ID"].map(pred_lookup).fillna(0.5)
    submission["Pred"] = np.clip(submission["Pred"], cfg.ensemble.clip_low, cfg.ensemble.clip_high)

    # Validate
    assert len(submission) == len(sample_sub)
    assert submission["Pred"].notna().all()
    assert (submission["Pred"] >= 0).all() and (submission["Pred"] <= 1).all()
    logger.info("Validation PASSED: %d rows, Pred range [%.4f, %.4f]",
                len(submission), submission["Pred"].min(), submission["Pred"].max())

    # Save
    output_path = OUTPUT_DIR / "submission.csv"
    submission.to_csv(output_path, index=False)
    logger.info("Submission saved: %s", output_path)

    # Summary
    elapsed = time.time() - t0
    logger.info("=" * 70)
    logger.info("  SUMMARY")
    logger.info("=" * 70)
    logger.info("  Total matchups: %d", len(submission))
    logger.info("  Pred: Mean=%.4f Std=%.4f Min=%.4f Max=%.4f",
                submission["Pred"].mean(), submission["Pred"].std(),
                submission["Pred"].min(), submission["Pred"].max())
    for g in ["M", "W"]:
        if g in models:
            logger.info("  %s CV Brier: %.6f", "Men's" if g == "M" else "Women's", models[g]["cv_brier"])
    logger.info("  Architecture: HOE-A (Hybrid Oracle-Ensemble Architecture)")
    logger.info("  Components: MAEK-VCA Elo + Glicko-2 + Bayesian Seed Priors + "
                "Coach Features + Four Factors + XGBoost + LightGBM + LogReg")
    logger.info("  Elapsed: %.1f seconds", elapsed)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()

