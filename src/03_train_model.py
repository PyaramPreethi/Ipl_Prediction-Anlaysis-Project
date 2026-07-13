import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

print("=" * 60)
print("TRAINING IPL WIN PREDICTION MODEL")
print("=" * 60)

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------

df = pd.read_csv("outputs/final_dataset.csv")

print("\nDataset Shape :", df.shape)

# --------------------------------------------------
# Features & Target
# --------------------------------------------------

X = df.drop(columns=["result", "match_id"])

y = df["result"]

categorical = [
    "batting_team",
    "bowling_team",
    "venue"
]

numeric = [
    "runs_left",
    "balls_left",
    "wickets_left",
    "current_run_rate",
    "required_run_rate"
]

# --------------------------------------------------
# Preprocessing
# --------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical
        ),
        (
            "num",
            "passthrough",
            numeric
        )
    ]
)

# --------------------------------------------------
# Train/Test Split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# --------------------------------------------------
# Model
# --------------------------------------------------

model = XGBClassifier(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    eval_metric="logloss",
    random_state=42
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

print("\nTraining Model...\n")

pipeline.fit(X_train, y_train)

# --------------------------------------------------
# Prediction
# --------------------------------------------------

y_pred = pipeline.predict(X_test)

# --------------------------------------------------
# Evaluation
# --------------------------------------------------

acc = accuracy_score(y_test, y_pred)
pre = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"Accuracy : {acc:.4f}")
print(f"Precision: {pre:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nConfusion Matrix\n")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report\n")
print(classification_report(y_test, y_pred))

# --------------------------------------------------
# Save Model
# --------------------------------------------------

joblib.dump(pipeline, "models/ipl_win_predictor.pkl")

print("\nModel Saved Successfully!")
print("Location : models/ipl_win_predictor.pkl")

print("=" * 60)