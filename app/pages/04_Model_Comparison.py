import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

st.title("Model Comparison")

CSV = Path(__file__).parents[2] / "outputs" / "models_summary.csv"
if not CSV.exists():
    st.error(f"not found {CSV}，Please export the model comparison results from your Notebook first.")
    st.stop()

df = pd.read_csv(CSV).sort_values("R2", ascending=False).reset_index(drop=True)
st.dataframe(df.style.format({"R2": "{:.3f}", "MSE": "{:,.0f}"}), use_container_width=True)

st.subheader("R² (higher is better)")
fig1, ax1 = plt.subplots(figsize=(7,4))
ax1.barh(df["Model"], df["R2"]); ax1.invert_yaxis()
st.pyplot(fig1)

st.subheader("MSE (lower is better)")
df2 = df.sort_values("MSE", ascending=True).reset_index(drop=True)
fig2, ax2 = plt.subplots(figsize=(7,4))
ax2.barh(df2["Model"], df2["MSE"]); ax2.invert_yaxis()
st.pyplot(fig2)

best = df.iloc[0]
st.success(f"Optimal Model：**{best['Model']}** ｜ R² = {best['R2']:.3f} ｜ MSE = {best['MSE']:,.0f}")
