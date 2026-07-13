import pandas as pd
import numpy as np

print("=" * 60)
print("FEATURE ENGINEERING STARTED")
print("=" * 60)

# Read cleaned dataset
df = pd.read_csv("outputs/cleaned_data.csv", low_memory=False)

print("\nOriginal Shape :", df.shape)

# Keep only 2nd innings
df = df[df["innings"] == 2].copy()

print("After filtering 2nd innings :", df.shape)

# Remove rows where target or winner is missing
df = df.dropna(subset=["runs_target", "match_won_by"])

# Convert to numeric
numeric_cols = [
    "team_runs",
    "team_wicket",
    "runs_target",
    "overs"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove missing numeric rows
df = df.dropna(subset=numeric_cols)

# Balls completed
df["balls_bowled"] = (df["overs"] * 6).astype(int)

# Balls remaining
df["balls_left"] = 120 - df["balls_bowled"]

# Runs left
df["runs_left"] = df["runs_target"] - df["team_runs"]

# Wickets left
df["wickets_left"] = 10 - df["team_wicket"]

# Current Run Rate
df["current_run_rate"] = (
    df["team_runs"] * 6 /
    df["balls_bowled"].replace(0, 1)
)

# Required Run Rate
df["required_run_rate"] = (
    df["runs_left"] * 6 /
    df["balls_left"].replace(0, 1)
)

# Match result (Target Variable)
df["result"] = np.where(
    df["batting_team"] == df["match_won_by"],
    1,
    0
)

# Keep only valid rows
df = df[
    (df["runs_left"] >= 0) &
    (df["balls_left"] >= 0) &
    (df["wickets_left"] >= 0)
]

# Select final columns
final_df = df[[
    "match_id",
    "batting_team",
    "bowling_team",
    "venue",
    "runs_left",
    "balls_left",
    "wickets_left",
    "current_run_rate",
    "required_run_rate",
    "result"
]]

print("\nFinal Dataset Shape :", final_df.shape)

# Save
final_df.to_csv("outputs/final_dataset.csv", index=False)

print("\nFeature Engineering Completed Successfully!")
print("Saved to outputs/final_dataset.csv")
print("=" * 60)