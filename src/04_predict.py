import joblib
import pandas as pd

print("=" * 60)
print("IPL WIN PREDICTION")
print("=" * 60)

# ----------------------------
# Load Model
# ----------------------------
model = joblib.load("models/ipl_win_predictor.pkl")

print("\nEnter Match Details\n")

batting_team = input("Batting Team: ")
bowling_team = input("Bowling Team: ")
venue = input("Venue: ")

runs_left = int(input("Runs Left: "))
balls_left = int(input("Balls Left: "))
wickets_left = int(input("Wickets Left: "))

current_run_rate = float(input("Current Run Rate: "))
required_run_rate = float(input("Required Run Rate: "))

# ----------------------------
# Create Input DataFrame
# ----------------------------

input_df = pd.DataFrame({
    "batting_team": [batting_team],
    "bowling_team": [bowling_team],
    "venue": [venue],
    "runs_left": [runs_left],
    "balls_left": [balls_left],
    "wickets_left": [wickets_left],
    "current_run_rate": [current_run_rate],
    "required_run_rate": [required_run_rate]
})

# ----------------------------
# Prediction
# ----------------------------

prob = model.predict_proba(input_df)[0]

lose = prob[0] * 100
win = prob[1] * 100

print("\n" + "=" * 60)
print("MATCH PREDICTION")
print("=" * 60)

print(f"\nWinning Probability : {win:.2f}%")
print(f"Losing Probability  : {lose:.2f}%")

if win > lose:
    print(f"\nPredicted Winner : {batting_team}")
else:
    print(f"\nPredicted Winner : {bowling_team}")

print("=" * 60)