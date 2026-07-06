import streamlit as st
from datetime import datetime

# Page settings
st.set_page_config(page_title="Car Price Dashboard", page_icon="🚗", layout="wide")

# sidebar
st.sidebar.title("Navigation")
st.sidebar.success("Use the sidebar to switch pages.")

# Main page content
st.title("🚗 Car Price — Project Dashboard")
st.subheader("✅ Home page is rendering correctly.")
st.write(f"Rendered at: **{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}**")

st.markdown(
    """
    Use the left sidebar to open:
    - **Overview**
    - **EDA**
    - **Deep Dive**
    - **Model Comparison**
    - **Predict**
    - **Morocco Map**
    """
)


st.balloons()









