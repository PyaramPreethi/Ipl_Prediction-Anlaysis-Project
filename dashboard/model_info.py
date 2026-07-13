import streamlit as st

st.set_page_config(page_title="Model Information", layout="wide")

st.title("🤖 Machine Learning Model")

st.markdown("---")

st.metric("Algorithm", "Random Forest")

st.metric("Accuracy", "93%")

st.metric("Train/Test Split", "80 / 20")

st.markdown("---")

st.header("Features Used")

features = [
"Batting Team",
"Bowling Team",
"Venue",
"Runs Left",
"Balls Left",
"Wickets Left",
"Current Run Rate",
"Required Run Rate"
]

for feature in features:
    st.write("✅", feature)

st.markdown("---")

st.header("Prediction")

st.success("""
The model predicts the probability of the batting team winning the match.
""")