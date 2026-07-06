# app/pages/06_Morocco_Map.py
import streamlit as st
import plotly.express as px
import pandas as pd

# Page Configuration
st.set_page_config(layout="wide")
st.title("🌍 Dataset Origin — Morocco")

# Brief description
st.markdown("""
The used car dataset used in this study originates from the **Moroccan market (North Africa)**.

The following map highlights **Morocco** to illustrate the true data source region.
""")

# Morocco national data (used for map highlighting)
df = pd.DataFrame({
    "country": ["Morocco"],
    "value": [1]
})

# Draw a map of Africa and highlight Morocco
fig = px.choropleth(
    df,
    locations="country",
    locationmode="country names",
    color="value",
    color_continuous_scale="Blues",
    title="Morocco — Data Source Region",
    height=500,
)

fig.update_geos(
    scope="africa",  # Showing the whole of Africa
    projection_type="natural earth",
    showcoastlines=True,
    coastlinecolor="Gray",
)

fig.update_coloraxes(showscale=False)  

st.plotly_chart(fig, use_container_width=True)

# Bottom Description + Exchange Rate Information
st.info("""
✅ The dataset originates from the Moroccan used car market (currency: **MAD**).

💱 **Currency Exchange Rate (Latest Reference):**
- **1 MAD ≈ 0.082 GBP**
- **1 GBP ≈ 12.16 MAD**

These values help interpret vehicle prices when comparing them with UK/European markets.
""")


