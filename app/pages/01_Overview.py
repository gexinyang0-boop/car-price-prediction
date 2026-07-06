import streamlit as st
import pandas as pd
from pathlib import Path

st.title("Overview")

DATA = Path(__file__).parents[2] / "cars_cleaned.csv"
if not DATA.exists():
    st.error("not found cars_cleaned.csv（Place in the project root directory）")
    st.stop()

@st.cache_data
def load_df(p: Path):
    return pd.read_csv(p, low_memory=False)

df = load_df(DATA)
st.caption(f"Loaded: cars_cleaned.csv | shape = {df.shape}")

# KPI
st.subheader("Key Metrics")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Sample size", f"{len(df):,}")
c2.metric("Number of columns", f"{df.shape[1]}")
c3.metric("Target column", "price")
c4.metric("Median missing rate", f"{df.isna().mean().median():.2%}")

st.subheader("Sample data (first 10 rows)")
st.dataframe(df.head(10), use_container_width=True)
