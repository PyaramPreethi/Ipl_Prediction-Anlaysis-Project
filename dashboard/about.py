import streamlit as st

st.set_page_config(page_title="About Project", layout="wide")

st.title("🏏 IPL Win Prediction System")

st.markdown("---")

st.header("📌 Project Overview")

st.write("""
This project predicts the probability of winning an IPL match during the second innings using Machine Learning.

The prediction is based on:

- Batting Team
- Bowling Team
- Venue
- Runs Left
- Balls Left
- Wickets Left
- Current Run Rate
- Required Run Rate

""")

st.markdown("---")

st.header("🛠 Technologies Used")

st.write("""
- Python
- Pandas
- NumPy
- Scikit-Learn
- Streamlit
- Plotly
- Joblib
""")

st.markdown("---")

st.header("🤖 Machine Learning")

st.write("""
Algorithm Used:
- Random Forest Classifier

Accuracy:
- 93%

Dataset:
- IPL Ball-by-Ball Dataset (2008–2026)
""")

st.markdown("---")

st.header("👨‍💻 Developer")

st.write("""
**Pyaram Preethi**

Artificial Intelligence & Machine Learning

Acharya Institute of Technology
""")