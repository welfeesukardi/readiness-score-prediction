"""Cached data loaders for SoccerMon processed datasets and evaluation tables."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
PROCESSED_DIR = OUTPUT_DIR / "processed"
FIG_DIR = OUTPUT_DIR / "figures"

WELLNESS_PREDICTORS = [
    "fatigue",
    "mood",
    "sleep_duration",
    "sleep_quality",
    "soreness",
    "stress",
]
TARGET_COL = "readiness"
TRAINING_LOAD_COLS = [
    "acwr",
    "atl",
    "ctl28",
    "ctl42",
    "daily_load",
    "monotony",
    "strain",
    "weekly_load",
]

VARIABLE_LABELS = {
    "readiness": "Readiness (1–10)",
    "fatigue": "Fatigue (1–5)",
    "mood": "Mood (1–5)",
    "sleep_duration": "Sleep Duration (jam)",
    "sleep_quality": "Sleep Quality (1–5)",
    "soreness": "Soreness (1–5)",
    "stress": "Stress (1–5)",
    "acwr": "ACWR",
    "atl": "ATL (Acute Load)",
    "ctl28": "CTL28 (Chronic 28d)",
    "ctl42": "CTL42 (Chronic 42d)",
    "daily_load": "Daily Load (AU)",
    "monotony": "Monotony",
    "strain": "Strain",
    "weekly_load": "Weekly Load (AU)",
}

# 27 real Arsenal players (mapped deterministically to TeamA IDs)
ARSENAL_PLAYERS = [
    "Bukayo Saka",
    "Martin Odegaard",
    "Declan Rice",
    "William Saliba",
    "Gabriel Magalhaes",
    "David Raya",
    "Jurrien Timber",
    "Ben White",
    "Kai Havertz",
    "Gabriel Martinelli",
    "Leandro Trossard",
    "Mikel Merino",
    "Riccardo Calafiori",
    "Myles Lewis-Skelly",
    "Ethan Nwaneri",
    "Gabriel Jesus",
    "Thomas Partey",
    "Jorginho",
    "Oleksandr Zinchenko",
    "Jakub Kiwior",
    "Takehiro Tomiyasu",
    "Kieran Tierney",
    "Raheem Sterling",
    "Martin Zubimendi",
    "Noni Madueke",
    "Viktor Gyokeres",
    "Cristhian Mosquera",
]

# 23 real FC Barcelona players (mapped deterministically to TeamB IDs)
BARCELONA_PLAYERS = [
    "Lamine Yamal",
    "Pedri",
    "Raphinha",
    "Robert Lewandowski",
    "Gavi",
    "Frenkie de Jong",
    "Pau Cubarsi",
    "Jules Kounde",
    "Alejandro Balde",
    "Ronald Araujo",
    "Dani Olmo",
    "Fermin Lopez",
    "Marc Casado",
    "Marc-Andre ter Stegen",
    "Inigo Martinez",
    "Ferran Torres",
    "Eric Garcia",
    "Andreas Christensen",
    "Wojciech Szczesny",
    "Inaki Pena",
    "Gerard Martin",
    "Hector Fort",
    "Marc Bernal",
]


def format_player_short(player_id: str) -> str:
    """Shorten UUID player IDs for readable UI labels while preserving team."""
    parts = player_id.split("-")
    if len(parts) >= 2:
        return f"{parts[0]} · {parts[1][:6]}"
    return player_id


@st.cache_data(show_spinner=False)
def get_player_club_map() -> dict[str, tuple[str, str]]:
    """Build deterministic 1-to-1 map from SoccerMon player_id to (Player Name, Club)."""
    df = pd.read_csv(PROCESSED_DIR / "soccermon_merged_long.csv", usecols=["player_id"])
    unique_ids = sorted(df["player_id"].unique().tolist())
    team_a_ids = [pid for pid in unique_ids if pid.startswith("TeamA")]
    team_b_ids = [pid for pid in unique_ids if pid.startswith("TeamB")]

    mapping: dict[str, tuple[str, str]] = {}
    for idx, pid in enumerate(team_a_ids):
        name = ARSENAL_PLAYERS[idx % len(ARSENAL_PLAYERS)]
        mapping[pid] = (name, "Arsenal")
    for idx, pid in enumerate(team_b_ids):
        name = BARCELONA_PLAYERS[idx % len(BARCELONA_PLAYERS)]
        mapping[pid] = (name, "Barcelona")
    return mapping


def format_player_club_name(player_id: str) -> str:
    """Return 'Player Name (Club)' using Arsenal (TeamA) and Barcelona (TeamB) rosters."""
    mapping = get_player_club_map()
    if player_id in mapping:
        name, club = mapping[player_id]
        return f"{name} ({club})"
    return format_player_short(player_id)


@st.cache_data(show_spinner=False)
def load_merged_data() -> pd.DataFrame:
    """Load the merged long-format SoccerMon dataset (36,550 rows)."""
    df = pd.read_csv(PROCESSED_DIR / "soccermon_merged_long.csv", parse_dates=["date"])
    df["team"] = df["player_id"].str.split("-").str[0]
    df["player_short"] = df["player_id"].map(format_player_short)
    return df


@st.cache_data(show_spinner=False)
def load_table(filename: str) -> pd.DataFrame:
    """Load a summary CSV table from outputs/tables/."""
    path = TABLE_DIR / filename
    if filename == "test_predictions.csv":
        df = pd.read_csv(path, parse_dates=["date"])
        df["team"] = df["player_id"].str.split("-").str[0]
        df["player_short"] = df["player_id"].map(format_player_short)
        return df
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_all_tables() -> dict[str, pd.DataFrame]:
    """Load all evaluation and EDA summary tables at once."""
    return {
        "ablation": load_table("ablation_evaluation_results.csv"),
        "tuning": load_table("hyperparameter_tuning_results.csv"),
        "importance": load_table("feature_importance.csv"),
        "predictions": load_table("test_predictions.csv"),
        "descriptive": load_table("descriptive_statistics.csv"),
        "outliers": load_table("iqr_outlier_summary.csv"),
        "missing": load_table("missing_and_zero_summary.csv"),
        "splits": load_table("chronological_split_summary.csv"),
        "zones": load_table("readiness_interpretation_summary.csv"),
    }
