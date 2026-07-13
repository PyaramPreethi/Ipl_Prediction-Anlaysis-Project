from anyio import Path
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from pathlib import Path

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="IPL Win Prediction System",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================
# SESSION STATE
# =====================================

if "history" not in st.session_state:
    st.session_state.history = []

# =====================================
# LOAD MODEL
# =====================================

@st.cache_resource
def load_model():
    return joblib.load("models/ipl_win_predictor.pkl")

model = load_model()

# ===============================
# LOAD DATA
# ===============================

BASE_DIR = Path(__file__).resolve().parent.parent

@st.cache_data
def load_dataset():
    data_path = BASE_DIR / "outputs" / "final_dataset.csv"
    return pd.read_csv(data_path)

df = load_dataset()

teams = sorted(df["batting_team"].dropna().unique())
venues = sorted(df["venue"].dropna().unique())

# =====================================
# HEADER
# =====================================

st.title("🏏 IPL WIN PREDICTION SYSTEM")

st.caption(
    "Machine Learning Based IPL Match Winner Prediction"
)

st.markdown("---")

# =====================================
# DASHBOARD OVERVIEW
# =====================================

st.subheader("📊 Dashboard Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "🏏 Matches",
    int(df["match_id"].nunique())
)

c2.metric(
    "👥 Teams",
    df["batting_team"].nunique()
)

c3.metric(
    "🏟 Venues",
    df["venue"].nunique()
)

c4.metric(
    "🎯 Model Accuracy",
    "93%"
)

st.info(
    "Predict IPL match winners using Machine Learning."
)

st.markdown("---")
# =====================================
# USER INPUT
# =====================================

st.subheader("📝 Match Details")

left, right = st.columns(2)

with left:

    batting_team = st.selectbox(
        "🏏 Batting Team",
        teams
    )

    bowling_team = st.selectbox(
        "🎯 Bowling Team",
        [team for team in teams if team != batting_team]
    )

    venue = st.selectbox(
        "🏟 Match Venue",
        venues
    )

with right:

    runs_left = st.slider(
        "🏃 Runs Left",
        min_value=0,
        max_value=250,
        value=50
    )

    balls_left = st.slider(
        "🎾 Balls Left",
        min_value=0,
        max_value=120,
        value=30
    )

    wickets_left = st.slider(
        "🏏 Wickets Left",
        min_value=0,
        max_value=10,
        value=7
    )

current_run_rate = st.slider(
    "📈 Current Run Rate",
    min_value=0.0,
    max_value=20.0,
    value=8.0,
    step=0.1
)

required_run_rate = st.slider(
    "🎯 Required Run Rate",
    min_value=0.0,
    max_value=20.0,
    value=9.0,
    step=0.1
)

st.markdown("---")

# =====================================
# LIVE MATCH CARD
# =====================================

st.subheader("📌 Live Match Situation")

overs_left = balls_left / 6

projected_score = int(current_run_rate * 20)

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "🏃 Runs Left",
    runs_left
)

m2.metric(
    "🎾 Balls Left",
    balls_left
)

m3.metric(
    "⏱ Overs Left",
    f"{overs_left:.1f}"
)

m4.metric(
    "📈 Projected Score",
    projected_score
)

st.markdown("---")
# =====================================
# PREDICT BUTTON
# =====================================

predict = st.button(
    "🚀 Predict Winner",
    use_container_width=True
)

if predict:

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

    with st.spinner("🤖 Predicting Match Outcome..."):
        probability = model.predict_proba(input_df)[0]

    lose = probability[0] * 100
    win = probability[1] * 100

    winner = batting_team if win > lose else bowling_team

    st.markdown("---")

    st.header("🏆 Match Prediction Result")

    st.success(
        f"### 🏆 Predicted Winner: **{winner}**"
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Winning Probability",
            f"{win:.2f}%"
        )

    with c2:
        st.metric(
            "Losing Probability",
            f"{lose:.2f}%"
        )

    with c3:
        st.metric(
            "Confidence",
            f"{max(win, lose):.2f}%"
        )
    st.markdown("### 📈 Winning Probability")

    st.progress(int(win))

    st.write(f"**Winning Chance:** {win:.2f}%")
    
        # =====================================
    # GAUGE CHART
    # =====================================

    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=win,
            number={"suffix": "%"},
            title={"text": "Winning Probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "green"},
                "steps": [
                    {"range": [0, 40], "color": "#ffb3b3"},
                    {"range": [40, 70], "color": "#ffe699"},
                    {"range": [70, 100], "color": "#b6fcb6"}
                ]
            }
        )
    )

    #st.plotly_chart(gauge, use_container_width=True)
    gauge.update_layout(
    height=450,
    margin=dict(l=20, r=20, t=60, b=20)
    )

    st.plotly_chart(
    gauge,
    use_container_width=True
    )

    # =====================================
    # BAR CHART
    # =====================================

    chart = pd.DataFrame({
        "Team": [batting_team, bowling_team],
        "Probability": [win, lose]
    })

    fig = px.bar(
        chart,
        x="Team",
        y="Probability",
        color="Probability",
        text="Probability",
        title="Winning Probability Comparison"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        showlegend=False,
        height=500,
        yaxis_title="Probability (%)"
    )

    st.plotly_chart(fig, use_container_width=True)

    # =====================================
    # DONUT CHART
    # =====================================

    pie = px.pie(
        chart,
        names="Team",
        values="Probability",
        hole=0.5,
        title="Winning Share"
    )

    pie.update_traces(
        textinfo="percent+label"
    )

    st.plotly_chart(
        pie,
        use_container_width=True
    )
        # =====================================
    # MATCH SITUATION
    # =====================================

    st.markdown("---")
    st.subheader("📌 Match Situation Analysis")

    overs_left = balls_left / 6

    projected_score = int(
        (current_run_rate * overs_left) + runs_left
    )

    s1, s2, s3 = st.columns(3)

    with s1:
        st.metric(
            "Overs Remaining",
            f"{overs_left:.1f}"
        )

    with s2:
        st.metric(
            "Runs Required",
            runs_left
        )

    with s3:
        st.metric(
            "Projected Final Score",
            projected_score
        )

    # =====================================
    # CHASE DIFFICULTY
    # =====================================

    st.markdown("---")
    st.subheader("🔥 Chase Difficulty")

    if required_run_rate <= 7:
        difficulty = "🟢 Easy Chase"

    elif required_run_rate <= 10:
        difficulty = "🟡 Moderate Chase"

    elif required_run_rate <= 13:
        difficulty = "🟠 Difficult Chase"

    else:
        difficulty = "🔴 Very Difficult Chase"

    st.info(difficulty)

    # =====================================
    # AI MATCH INSIGHTS
    # =====================================

    st.markdown("---")
    st.subheader("🤖 AI Match Insights")

    if win >= 80:
        st.success(
            f"{batting_team} is in a dominant position."
        )

    elif win >= 60:
        st.info(
            f"{batting_team} has a good chance of winning."
        )

    elif win >= 40:
        st.warning(
            "The match is evenly balanced."
        )

    else:
        st.error(
            f"{bowling_team} has the upper hand."
        )

    if wickets_left <= 2:
        st.warning("⚠️ Only a few wickets remain.")

    if required_run_rate > 12:
        st.error("⚠️ Required Run Rate is very high.")

    if current_run_rate >= required_run_rate:
        st.success(
            "✅ Current Run Rate is ahead of the Required Run Rate."
        )
    else:
        st.warning(
            "⚠️ Current Run Rate is behind the Required Run Rate."
        )
        # =====================================
    # MATCH SUMMARY
    # =====================================

    st.markdown("---")
    st.subheader("📋 Match Summary")

    summary = pd.DataFrame({

        "Feature": [
            "Batting Team",
            "Bowling Team",
            "Venue",
            "Runs Left",
            "Balls Left",
            "Overs Left",
            "Wickets Left",
            "Current Run Rate",
            "Required Run Rate",
            "Predicted Winner",
            "Winning Probability"
        ],

        "Value": [
            batting_team,
            bowling_team,
            venue,
            runs_left,
            balls_left,
            f"{overs_left:.1f}",
            wickets_left,
            current_run_rate,
            required_run_rate,
            winner,
            f"{win:.2f}%"
        ]

    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )
        # =====================================
    # SAVE PREDICTION HISTORY
    # =====================================

    st.session_state.history.append({

        "Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),

        "Batting Team": batting_team,

        "Bowling Team": bowling_team,

        "Venue": venue,

        "Winner": winner,

        "Winning Probability (%)": round(win, 2)

    })

# =====================================
# PREDICTION HISTORY
# =====================================

if len(st.session_state.history) > 0:

    st.markdown("---")

    st.subheader("📝 Prediction History")

    history_df = pd.DataFrame(
        st.session_state.history
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    csv = history_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Prediction History (CSV)",
        data=csv,
        file_name="prediction_history.csv",
        mime="text/csv",
        use_container_width=True
    )
    # =====================================
# TEAM STATISTICS
# =====================================

st.markdown("---")

st.subheader("📊 Team Statistics")

col1, col2 = st.columns(2)

batting_matches = len(
    df[df["batting_team"] == batting_team]
)

bowling_matches = len(
    df[df["bowling_team"] == bowling_team]
)

with col1:

    st.metric(
        "🏏 Batting Team Matches",
        batting_matches
    )

    st.metric(
        "📈 Current Run Rate",
        f"{current_run_rate:.2f}"
    )

with col2:

    st.metric(
        "🎯 Bowling Team Matches",
        bowling_matches
    )

    st.metric(
        "📉 Required Run Rate",
        f"{required_run_rate:.2f}"
    )

# =====================================
# VENUE INFORMATION
# =====================================

venue_matches = len(
    df[df["venue"] == venue]
)

st.metric(
    "🏟 Matches Played at Venue",
    venue_matches
)

st.markdown("---")
# =====================================
# MATCH PERFORMANCE
# =====================================

st.subheader("⭐ Match Performance")

performance = (
    current_run_rate * wickets_left
) - required_run_rate

performance = round(performance, 2)

st.metric(
    "Performance Score",
    performance
)

if performance >= 40:

    st.success(
        "🔥 Excellent Match Situation"
    )

elif performance >= 20:

    st.info(
        "✅ Good Match Situation"
    )

elif performance >= 5:

    st.warning(
        "⚠️ Average Match Situation"
    )

else:

    st.error(
        "❌ Difficult Match Situation"
    )

# =====================================
# WIN PREDICTION ANALYSIS
# =====================================

if predict:

    st.markdown("---")

    st.subheader("📈 Prediction Analysis")

if predict:

    st.markdown("---")

    st.subheader("📈 Prediction Analysis")

    analysis = pd.DataFrame({

        "Parameter": [
            "Winning Team",
            "Winning Probability",
            "Losing Probability",
            "Current Run Rate",
            "Required Run Rate",
            "Runs Left",
            "Balls Left",
            "Wickets Left"
        ],

        "Value": [
            winner,
            f"{win:.2f}%",
            f"{lose:.2f}%",
            f"{current_run_rate:.2f}",
            f"{required_run_rate:.2f}",
            runs_left,
            balls_left,
            wickets_left
        ]

    })

    st.dataframe(
        analysis,
        use_container_width=True,
        hide_index=True
    )

# =====================================
# AI RECOMMENDATION
# =====================================

if predict:

    st.markdown("---")

    st.subheader("🤖 AI Recommendation")

    if win >= 80:

        st.success(
            f"Based on the current match situation, **{batting_team}** has a very high probability of winning."
        )

    elif win >= 60:

        st.info(
            f"**{batting_team}** has a good chance of winning, but the match is still competitive."
        )

    elif win >= 40:

        st.warning(
            "The match is evenly balanced. Either team can win depending on the next few overs."
        )

    else:

        st.error(
            f"**{bowling_team}** currently has the advantage according to the model."
        )
# =====================================
# PROJECT SUMMARY
# =====================================

st.markdown("---")

st.subheader("📖 Project Summary")

st.write("""
This IPL Win Prediction System uses a trained Machine Learning model
to predict the probability of the batting team winning an IPL match.

The prediction is based on:

- Batting Team
- Bowling Team
- Match Venue
- Runs Left
- Balls Left
- Wickets Left
- Current Run Rate
- Required Run Rate

The application also provides interactive visualizations,
match analysis, prediction history and downloadable reports.
""")

# =====================================
# PROJECT STATISTICS
# =====================================

st.markdown("---")

st.subheader("📊 Project Statistics")

s1, s2, s3, s4 = st.columns(4)

with s1:
    st.metric(
        "Dataset Records",
        f"{len(df):,}"
    )

with s2:
    st.metric(
        "Teams",
        len(teams)
    )

with s3:
    st.metric(
        "Venues",
        len(venues)
    )

with s4:
    st.metric(
        "Model Accuracy",
        "93%"
    )

# =====================================
# DEVELOPER INFORMATION
# =====================================

st.markdown("---")

st.subheader("👨‍💻 Developer")

st.write("""
**Developed By:** Pyaram Preethi

Department of Artificial Intelligence & Machine Learning

Acharya Institute of Technology

Mini Project - IPL Win Prediction System
""")

# =====================================
# PROJECT OBJECTIVES
# =====================================

st.markdown("---")

st.subheader("🎯 Project Objectives")

objectives = [
    "Predict IPL match winners using Machine Learning.",
    "Provide live probability estimation.",
    "Visualize prediction using interactive charts.",
    "Improve cricket match analysis.",
    "Create a placement-ready data science project."
]

for obj in objectives:
    st.write(f"✅ {obj}")

# =====================================
# THANK YOU
# =====================================

st.markdown("---")

st.success("🎉 Thank you for using the IPL Win Prediction System!")

st.caption(
    "Built with ❤️ using Python • Streamlit • Pandas • NumPy • Plotly • Scikit-Learn"
)

st.caption(
    f"Last Updated : {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}"
)