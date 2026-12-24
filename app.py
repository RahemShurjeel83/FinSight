"""FinSight: a company explorer and the full study. Both read saved summaries only."""
import streamlit as st

st.set_page_config(page_title="FinSight", page_icon="📰")
st.navigation([st.Page("explorer.py", title="Company explorer", default=True),
               st.Page("full_study.py", title="Full study")], position="hidden").run()
