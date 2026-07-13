import streamlit as st
import pandas as pd
import plotly.express as px
import os

st.set_page_config(page_title="IPL Analytics", page_icon="📊", layout="wide")

st.title("📊 IPL Analytics Dashboard")
st.markdown("---")

# ==========================
# Load Dataset
# ==========================
dataset_path = "outputs/final_dataset.csv"

if not os.path.exists(dataset_path):
    st.error("Dataset not found!")
    st.stop()

df = pd.read_csv(dataset_path)

st.success(f"Dataset Loaded Successfully ({len(df):,} rows)")

# ==========================
# Dataset Preview
# ==========================
st.subheader("Dataset Preview")
st.dataframe(df.head())

st.markdown("---")

# ==========================
# Dataset Information
# ==========================
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

with col3:
    st.metric("Missing Values", df.isnull().sum().sum())

st.markdown("---")

# ==========================
# Winning Distribution
# ==========================
st.subheader("Winning Distribution")

if "result" in df.columns:
    fig = px.histogram(
        df,
        x="result",
        color="result",
        title="Match Result Distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

# ==========================
# Venue Distribution
# ==========================
if "venue" in df.columns:
    st.subheader("Top Stadiums")

    venue = (
        df["venue"]
        .value_counts()
        .head(10)
        .reset_index()
    )

    venue.columns = ["Venue", "Matches"]

    fig = px.bar(
        venue,
        x="Venue",
        y="Matches",
        color="Matches",
        title="Top 10 Stadiums"
    )

    st.plotly_chart(fig, use_container_width=True)

# ==========================
# Batting Teams
# ==========================
if "batting_team" in df.columns:
    st.subheader("Batting Team Distribution")

    team = (
        df["batting_team"]
        .value_counts()
        .reset_index()
    )

    team.columns = ["Team", "Matches"]

    fig = px.pie(
        team,
        names="Team",
        values="Matches",
        title="Batting Teams"
    )

    st.plotly_chart(fig, use_container_width=True)

# ==========================
# Correlation Heatmap
# ==========================
st.subheader("Feature Correlation")

numeric = df.select_dtypes(include="number")

fig = px.imshow(
    numeric.corr(),
    text_auto=True,
    aspect="auto",
    title="Correlation Matrix"
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

st.success("Analytics Dashboard Loaded Successfully!")