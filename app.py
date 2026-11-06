import streamlit as st

# Cheat sheet: https://docs.streamlit.io/develop/quick-reference/cheat-sheet

st.set_page_config(page_title="Texas Bird Explorer", page_icon="🐦", layout="wide")

q1 = st.Page("pages/q1.py", title="Where is diversity highest?", icon="🌎", default=True)
q2 = st.Page("pages/q2.py", title="Fewer birds in dense areas?", icon="🏙️")
q3 = st.Page("pages/q3.py", title="Urban vs. rural timing", icon="📅")
q4 = st.Page("pages/q4.py", title="Regional species hotspots", icon="📍")
q5 = st.Page("pages/q5.py", title="Most widespread species", icon="🗺️")
q6 = st.Page("pages/q6.py", title="Most range-restricted species", icon="🔎")
ask = st.Page("pages/ask.py", title="Ask a question", icon="🤖")

pg = st.navigation({
    "Birds and people": [q1, q2],
    "Time and place": [q3, q4, q5, q6],
    "Experimental": [ask],
})

pg.run()
