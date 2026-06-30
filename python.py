import pandas as pd
import numpy as np
# ── Load dataset ───────────────────────────────────────────────────────────────
df = pd.read_csv("archive (1)/fifa_world_cup_2026_player_performance.csv")

# ── Keep only tactical / performance columns ───────────────────────────────────
tactical_cols = [
    "player_name", "age", "position", "height_cm", "weight_kg", "preferred_foot",
    "minutes_played",
    # Attacking
    "goals", "assists", "shots", "shots_on_target", "expected_goals_xg",
    "expected_assists_xa", "key_passes", "offsides",
    # Passing
    "successful_passes", "total_passes", "pass_accuracy", "crosses", "successful_crosses",
    # Dribbling
    "dribbles_attempted", "successful_dribbles",
    # Defending
    "tackles", "interceptions", "clearances", "blocks",
    "aerial_duels_won", "aerial_duels_lost", "recoveries", "defensive_actions",
    "fouls_committed", "fouls_suffered", "yellow_cards", "red_cards",
    # Goalkeeping
    "saves", "save_percentage", "punches", "clean_sheet", "goals_conceded", "penalty_saves",
    # Physical / Pace
    "distance_covered_km", "sprint_distance_km", "top_speed_kmh",
    "accelerations", "decelerations", "stamina_score",
    # Performance scores
    "player_rating", "performance_score", "offensive_contribution",
    "defensive_contribution", "possession_impact", "pressure_resistance",
    "creativity_score", "consistency_score", "clutch_performance_score",
    # Tournament totals
    "total_goals_tournament", "total_assists_tournament",
    "total_minutes_tournament", "player_of_match_awards", "tournament_rating",
]

df = df[tactical_cols]

# ── Handle missing values ──────────────────────────────────────────────────────
numeric_cols = df.select_dtypes(include=np.number).columns
text_cols = df.select_dtypes(include=["object", "string"]).columns

df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
df[text_cols] = df[text_cols].fillna(df[text_cols].mode().iloc[0])

# ── Remove duplicate rows ──────────────────────────────────────────────────────
df = df.drop_duplicates()

# ── Standardise column names ───────────────────────────────────────────────────
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# ── Fix data types ─────────────────────────────────────────────────────────────
df["age"] = pd.to_numeric(df["age"], errors="coerce").astype("Int64")
df["minutes_played"] = pd.to_numeric(df["minutes_played"], errors="coerce").astype("Int64")

# ── Save cleaned file ──────────────────────────────────────────────────────────
df.to_csv("cleaned_player_performance.csv", index=False)