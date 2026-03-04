"""
Data Loader — March Machine Learning Mania 2026
================================================
Handles downloading, validating, and loading all competition CSV data
into structured pandas DataFrames. Provides a unified DataStore object
for downstream consumption.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from config import DATA_DIR, MEN_ID_MIN, MEN_ID_MAX, WOMEN_ID_MIN, WOMEN_ID_MAX

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# Expected file manifest (35 files)
# ═══════════════════════════════════════════════════════════════════════════════
EXPECTED_FILES = [
    # Section 1 — Basics
    "MTeams.csv", "WTeams.csv",
    "MSeasons.csv", "WSeasons.csv",
    "MNCAATourneySeeds.csv", "WNCAATourneySeeds.csv",
    "MRegularSeasonCompactResults.csv", "WRegularSeasonCompactResults.csv",
    "MNCAATourneyCompactResults.csv", "WNCAATourneyCompactResults.csv",
    "SampleSubmissionStage1.csv", "SampleSubmissionStage2.csv",
    # Section 2 — Team Box Scores
    "MRegularSeasonDetailedResults.csv", "WRegularSeasonDetailedResults.csv",
    "MNCAATourneyDetailedResults.csv", "WNCAATourneyDetailedResults.csv",
    # Section 3 — Geography
    "Cities.csv",
    "MGameCities.csv", "WGameCities.csv",
    # Section 4 — Public Rankings
    "MMasseyOrdinals.csv",
    # Section 5 — Supplements
    "MTeamCoaches.csv",
    "Conferences.csv",
    "MTeamConferences.csv", "WTeamConferences.csv",
    "MConferenceTourneyGames.csv", "WConferenceTourneyGames.csv",
    "MSecondaryTourneyTeams.csv", "WSecondaryTourneyTeams.csv",
    "MSecondaryTourneyCompactResults.csv", "WSecondaryTourneyCompactResults.csv",
    "MTeamSpellings.csv", "WTeamSpellings.csv",
    "MNCAATourneySlots.csv", "WNCAATourneySlots.csv",
    "MNCAATourneySeedRoundSlots.csv",
]


# ═══════════════════════════════════════════════════════════════════════════════
# DataStore — unified container for all loaded data
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class DataStore:
    """Container holding all loaded competition DataFrames."""

    # Section 1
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

    # Section 2
    m_reg_detailed: Optional[pd.DataFrame] = None
    w_reg_detailed: Optional[pd.DataFrame] = None
    m_tourney_detailed: Optional[pd.DataFrame] = None
    w_tourney_detailed: Optional[pd.DataFrame] = None

    # Section 3
    cities: Optional[pd.DataFrame] = None
    m_game_cities: Optional[pd.DataFrame] = None
    w_game_cities: Optional[pd.DataFrame] = None

    # Section 4
    m_massey_ordinals: Optional[pd.DataFrame] = None

    # Section 5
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


# ═══════════════════════════════════════════════════════════════════════════════
# Loader Functions
# ═══════════════════════════════════════════════════════════════════════════════

def validate_data_directory(data_dir: Path = DATA_DIR) -> bool:
    """Check that all expected competition files are present."""
    missing = []
    for fname in EXPECTED_FILES:
        if not (data_dir / fname).exists():
            missing.append(fname)

    if missing:
        logger.warning(
            f"Missing {len(missing)} data files in {data_dir}:\n"
            + "\n".join(f"  - {f}" for f in missing)
        )
        logger.info(
            "Download data from Kaggle:\n"
            "  kaggle competitions download -c march-machine-learning-mania-2026\n"
            "  Then extract to: %s", data_dir
        )
        return False

    logger.info("All %d expected data files found in %s", len(EXPECTED_FILES), data_dir)
    return True


def _load_csv(data_dir: Path, filename: str, encoding: str = "utf-8") -> Optional[pd.DataFrame]:
    """Load a single CSV file, returning None if it doesn't exist."""
    filepath = data_dir / filename
    if not filepath.exists():
        logger.debug("File not found, skipping: %s", filepath)
        return None
    try:
        df = pd.read_csv(filepath, encoding=encoding)
        logger.debug("Loaded %s: %d rows × %d cols", filename, len(df), len(df.columns))
        return df
    except Exception as e:
        logger.error("Failed to load %s: %s", filename, e)
        # Try alternate encoding for spelling files
        if "Spellings" in filename:
            try:
                df = pd.read_csv(filepath, encoding="latin-1")
                logger.debug("Loaded %s with latin-1: %d rows × %d cols",
                             filename, len(df), len(df.columns))
                return df
            except Exception as e2:
                logger.error("Also failed with latin-1: %s", e2)
        return None


def load_all_data(data_dir: Path = DATA_DIR) -> DataStore:
    """Load all competition CSV files into a DataStore object.

    Parameters
    ----------
    data_dir : Path
        Directory containing the competition CSV files.

    Returns
    -------
    DataStore
        Populated data container.
    """
    logger.info("Loading competition data from %s ...", data_dir)
    ds = DataStore()

    # Section 1 — Basics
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

    # Section 2 — Box Scores
    ds.m_reg_detailed = _load_csv(data_dir, "MRegularSeasonDetailedResults.csv")
    ds.w_reg_detailed = _load_csv(data_dir, "WRegularSeasonDetailedResults.csv")
    ds.m_tourney_detailed = _load_csv(data_dir, "MNCAATourneyDetailedResults.csv")
    ds.w_tourney_detailed = _load_csv(data_dir, "WNCAATourneyDetailedResults.csv")

    # Section 3 — Geography
    ds.cities = _load_csv(data_dir, "Cities.csv")
    ds.m_game_cities = _load_csv(data_dir, "MGameCities.csv")
    ds.w_game_cities = _load_csv(data_dir, "WGameCities.csv")

    # Section 4 — Public Rankings (men only)
    ds.m_massey_ordinals = _load_csv(data_dir, "MMasseyOrdinals.csv")

    # Section 5 — Supplements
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

    # Summary
    loaded_count = sum(
        1 for attr in vars(ds).values()
        if isinstance(attr, pd.DataFrame)
    )
    logger.info("Successfully loaded %d / %d data files.", loaded_count, len(EXPECTED_FILES))

    return ds


def is_mens_team(team_id: int) -> bool:
    """Check if a TeamID belongs to men's data."""
    return MEN_ID_MIN <= team_id <= MEN_ID_MAX


def is_womens_team(team_id: int) -> bool:
    """Check if a TeamID belongs to women's data."""
    return WOMEN_ID_MIN <= team_id <= WOMEN_ID_MAX


def parse_seed(seed_str: str) -> int:
    """Extract numeric seed from seed string (e.g., 'W01a' → 1)."""
    return int(seed_str[1:3])


def get_seed_region(seed_str: str) -> str:
    """Extract region letter from seed string (e.g., 'W01a' → 'W')."""
    return seed_str[0]
