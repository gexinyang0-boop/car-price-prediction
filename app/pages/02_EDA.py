import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

st.title("EDA")

DATA = Path(__file__).parents[2] / "cars_cleaned.csv"
df = pd.read_csv(DATA, low_memory=False)

target = "price"
num_cols = df.drop(columns=[target]).select_dtypes(include=[np.number]).columns.tolist()
cat_cols = [c for c in df.columns if c not in num_cols + [target]]

# ---- Missing Values ----
st.subheader("Missing values（Top 15）")
mv = df.isna().sum().sort_values(ascending=False).head(15)
st.bar_chart(mv)

# ---- Numerical Distributions ----
st.subheader("Numerical distribution")
for col in num_cols[:6]:
    fig, ax = plt.subplots()
    ax.hist(df[col].dropna(), bins=40)
    ax.set_title(f"{col} distribution")
    st.pyplot(fig)

# ---- Categorical Top-10 ----
st.subheader("Category Columns Top-10 (Top 10 Columns)")
for col in cat_cols[:4]:
    st.write(f"**{col}**")
    st.bar_chart(df[col].value_counts().head(10))


#  PIE CHARTS

st.subheader("Category Distribution (Pie Charts)")

def clean_pie_series(series, min_pct=0.02):
    """Merge small categories <2% into 'Other'"""
    counts = series.value_counts()
    total = counts.sum()
    small = counts[counts / total < min_pct]
    main = counts[counts / total >= min_pct]
    if len(small) > 0:
        main["Other"] = small.sum()
    return main

col1, col2 = st.columns(2)

# Pie 1: Fuel
with col1:
    if "fuel" in df.columns:
        st.write("Fuel Type Distribution")
        counts = clean_pie_series(df["fuel"])

        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.pie(
            counts.values,
            labels=counts.index,
            autopct="%1.1f%%",
            startangle=90,
            labeldistance=1.1,     # move labels outward
            pctdistance=0.75       # move percentage inward
        )
        ax.axis("equal")
        st.pyplot(fig)

# Pie 2: Gearbox
with col2:
    if "gearbox" in df.columns:
        st.write("Gearbox Distribution")
        counts = clean_pie_series(df["gearbox"])

        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.pie(
            counts.values,
            labels=counts.index,
            autopct="%1.1f%%",
            startangle=90,
            labeldistance=1.1,
            pctdistance=0.75
        )
        ax.axis("equal")
        st.pyplot(fig)


