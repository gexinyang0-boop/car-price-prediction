# app/pages/03_Deep_Dive.py
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor        #  Random Forest
from sklearn.inspection import permutation_importance     # for permutation importance


# Page Setup
st.set_page_config(layout="wide")
st.title("🔍 Deep Dive — Feature Insights & What-if")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "cars_cleaned.csv"
TARGET = "price"


# Loading data
@st.cache_data
def load_data(path: Path, sample_max: int = 30000):
    """Read data; keep price > 0; sample if too large."""
    df = pd.read_csv(path, low_memory=False)
    df = df[pd.to_numeric(df[TARGET], errors="coerce") > 0]
    if len(df) > sample_max:
        df = df.sample(sample_max, random_state=42)
    return df

try:
    df = load_data(DATA)
except Exception as e:
    st.error(f"❌ Unable to load data: {e}")
    st.stop()

num_cols = df.drop(columns=[TARGET]).select_dtypes(include=[np.number]).columns.tolist()
cat_cols = [c for c in df.columns if c not in num_cols + [TARGET]]


# === KPI Brief statistics ===
st.write("### 📊 Data Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Sample size", f"{len(df):,}")
c2.metric("Average price (MAD)", f"{df[TARGET].mean():,.0f}")
c3.metric("Median price (MAD)", f"{df[TARGET].median():,.0f}")
if "mileage" in df.columns:
    c4.metric("Average mileage (km)", f"{df['mileage'].mean():,.0f}")
else:
    c4.metric("Average mileage (km)", "N/A")
st.divider()


# === Top 10 Average Prices by Category ===
st.write("### 🏷️ Top 10 categories by average price")
if cat_cols:
    sel_cat = st.selectbox("Selecting classification features", cat_cols, index=0)
    top = (
        df.groupby(sel_cat, dropna=True)[TARGET]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(top.index[::-1], top.values[::-1], color="#5DADE2")
    ax.set_xlabel("average price (MAD)")
    ax.set_ylabel(sel_cat)
    ax.set_title(f"Top 10 average price — {sel_cat}")
    st.pyplot(fig)
else:
    st.info("No classification features were detected.")
st.divider()


# === Correlation Heatmap for core numeric features ===
st.write("### 🔗 Core numeric feature correlation")

# 只关注核心数值特征（特别包括 mileage）
core_numeric = [c for c in ["year", "mileage", "fiscal_power", "number_of_doors", TARGET] if c in df.columns]

if len(core_numeric) >= 2:
    corr = df[core_numeric].corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046)

    ax.set_xticks(range(len(core_numeric)))
    ax.set_xticklabels(core_numeric, rotation=45, ha="right")
    ax.set_yticks(range(len(core_numeric)))
    ax.set_yticklabels(core_numeric)
    ax.set_title("Correlation Heatmap (core numeric features)")
    st.pyplot(fig)
else:
    st.info("Not enough numeric features to compute correlation.")
st.divider()


# === Feature Importance (Permutation Importance with Random Forest) ===
st.write("### 🧠 Feature Importance (Fast & Robust)")

@st.cache_resource
def fit_model(data: pd.DataFrame, target: str, num_cols, cat_cols):
    """Train a model (with preprocessing) and return pipe + eval set."""
    y = pd.to_numeric(data[target], errors="coerce")
    X = data.drop(columns=[target])

    num = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    cat = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", ohe)
    ])

    prep = ColumnTransformer(
        [("num", num, num_cols),
         ("cat", cat, cat_cols)],
        remainder="drop"
    )

    model = RandomForestRegressor()  # default parameters

    pipe = Pipeline([("prep", prep), ("model", model)])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe.fit(Xtr, ytr)
    return pipe, Xte, yte

pipe, X_eval, y_eval = fit_model(df, TARGET, num_cols, cat_cols)


@st.cache_data(show_spinner=False)
def compute_perm_importance(_pipe, X, y, max_rows=4000, repeats=5):
    """Permutation importance on raw features."""
    n = min(max_rows, len(X))
    Xs = X.sample(n, random_state=42) if len(X) > n else X
    ys = y.loc[Xs.index] if hasattr(y, "loc") else y

    r = permutation_importance(
        _pipe, Xs, ys,
        n_repeats=repeats,
        random_state=42,
        n_jobs=-1,
        scoring="r2"
    )
    imp = np.maximum(np.asarray(r.importances_mean, dtype=float), 0.0)
    if imp.sum() > 0:
        imp = imp / imp.sum()

    df_imp = pd.DataFrame({"feature": Xs.columns, "importance": imp})
    return df_imp.sort_values("importance", ascending=False)

try:
    df_imp = compute_perm_importance(_pipe=pipe, X=X_eval, y=y_eval, max_rows=4000, repeats=5)
    topK = df_imp.head(20)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(topK["feature"][::-1], topK["importance"][::-1], color="#58D68D")
    ax.set_title("Top 20 Feature Importances (Permutation)")
    ax.set_xlabel("importance")
    st.pyplot(fig)
except Exception as e:
    st.info(f"Unable to compute feature importance automatically: {e}")
st.divider()


# === What-if experiment ===
st.write("### 🧪 What-if experiment")
if num_cols:
    sel = st.selectbox("Select numerical features", num_cols, index=0)

    # use 5%~95% quantiles as reasonable range
    q = df[sel].quantile([0.05, 0.95])
    grid = np.linspace(q.iloc[0], q.iloc[1], 50)

    # numeric → median; categorical → mode
    base = df[num_cols].median().to_dict()
    cat_base = {c: df[c].mode(dropna=True)[0] for c in cat_cols}
    rows = []
    for v in grid:
        row = {**base, **cat_base}
        row[sel] = v
        rows.append(row)
    X_whatif = pd.DataFrame(rows)[num_cols + cat_cols]

    preds = pipe.predict(X_whatif)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(grid, preds, color="#E74C3C")
    ax.set_xlabel(sel)
    ax.set_ylabel("Predicted Price (MAD)")
    ax.set_title(f"What-if: {sel} vs Predicted Price")
    st.pyplot(fig)
else:
    st.info("No numerical features are available.")





