# app/pages/05_Predict.py
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor  #  use Random Forest


# page and path（UI ）
st.set_page_config(layout="wide")
st.title("🔮 Prediction — Single & CSV Upload")

ROOT   = Path(__file__).resolve().parents[2]
DATA   = ROOT / "cars_cleaned.csv"
BEST   = ROOT / "models" / "best_model_rf.joblib"
FALLBK = ROOT / "models" / "linear_regression.joblib"
OUTDIR = ROOT / "outputs"; OUTDIR.mkdir(exist_ok=True, parents=True)

TARGET = "price"

LEAK_COLS = {"log_price", "price_log", "price_bin", "price_bucket", "y", "target"}


# tool:preprocessor
def build_preprocessor(num_cols, cat_cols):
    """Construct a numerical/categorical preprocessing pipeline (numerical: imputation + normalization; categorical: imputation + one-hot coding)."""
    num = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler())
    ])
    
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
    cat = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot",  ohe)
    ])
    return ColumnTransformer(
        [("num", num, num_cols),
         ("cat", cat, cat_cols)],
        remainder="drop"
    )


def clean_feature_lists(df: pd.DataFrame):
    """Obtain clean feature columns from the original data (remove target and leaky columns), and split the numerical/categorical data."""
    X = df.drop(columns=[TARGET], errors="ignore")
    X = X[[c for c in X.columns if c.lower() not in LEAK_COLS]]
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    return X, num_cols, cat_cols


def get_model_input_features(pipe) -> list:
    """Read the original input column order during model training"""
    prep = pipe.named_steps.get("prep")
    return list(getattr(prep, "feature_names_in_", []))


# Lazy-loaded models (loaded/trained only when clicked)
def ensure_model():
    """Ensure that `pipe` and `train_inputs` exist in `session_state`; otherwise, load/train once."""
    if "pipe" in st.session_state and "train_inputs" in st.session_state:
        return st.session_state.pipe, st.session_state.train_inputs

    # Read data and validate
    df = pd.read_csv(DATA, low_memory=False)
    assert TARGET in df.columns, f"Target '{TARGET}' not found in {DATA.name}"

    # 1) Prioritize loading saved models
    for path in [BEST, FALLBK]:
        if path.exists():
            pipe = joblib.load(path)
            train_inputs = get_model_input_features(pipe)
            if not train_inputs:
                X_clean, _, _ = clean_feature_lists(df)
                train_inputs = list(X_clean.columns)
            st.session_state.pipe = pipe
            st.session_state.train_inputs = train_inputs
            return pipe, train_inputs

    # 2) If no model is available, quickly train one (using RandomForest).
    X_clean, num_cols, cat_cols = clean_feature_lists(df)
    y = pd.to_numeric(df[TARGET], errors="coerce")
    preprocessor = build_preprocessor(num_cols, cat_cols)
    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestRegressor())   
    ])
    Xtr, Xte, ytr, yte = train_test_split(X_clean, y, test_size=0.3, random_state=42)
    pipe.fit(Xtr, ytr)
    BEST.parent.mkdir(exist_ok=True, parents=True)
    joblib.dump(pipe, BEST)

    st.session_state.pipe = pipe
    st.session_state.train_inputs = list(X_clean.columns)
    return pipe, st.session_state.train_inputs


# Input alignment (based on the columns trained in the current year)
def align_to_training_schema(df_in: pd.DataFrame, train_inputs: list) -> pd.DataFrame:
    """Aligning columns to model training: Remove target/leakage columns → Keep only training columns → Fill missing columns with NaN → Adjust order"""
    df = df_in.copy()
    drop_like = {TARGET} | LEAK_COLS
    drop_cols = [c for c in df.columns if c.lower() in drop_like]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    keep = [c for c in train_inputs if c in df.columns]
    df = df[keep].copy()

    missing = [c for c in train_inputs if c not in df.columns]
    for c in missing:
        df[c] = np.nan

    df = df[train_inputs]

    for c in df.columns:
        try:
            df[c] = pd.to_numeric(df[c], errors="ignore")
        except Exception:
            pass
    return df


# UI: Single-row prediction + batch prediction
left, right = st.columns(2)

# ---- Single-row prediction----
with left:
    st.subheader("🧍 Single Prediction")
    c1, c2, c3 = st.columns(3)

    year = c1.number_input("year", 1990, 2025, 2015)
    mileage = c1.number_input("mileage (km)", 0, 500000, 100000)   # ★  mileage
    fiscal_power = c1.number_input("fiscal_power", 1, 50, 7)
    number_of_doors = c1.selectbox("number_of_doors", [2, 3, 4, 5], index=2)

    brand = c2.text_input("brand", "Peugeot")
    condition = c2.text_input("condition", "used")
    gearbox = c2.text_input("gearbox", "manual")
    fuel = c2.text_input("fuel", "gasoline")

    origin = c3.text_input("origin", "France")
    first_owner = c3.selectbox("first_owner", [0, 1], index=1)
    location = c3.text_input("location", "Paris")
    sector = c3.text_input("sector", "Private")

    if st.button("🔮 Predict (single line)"):
        try:
            # Reload/train the model on click
            with st.spinner("Loading model..."):
                pipe, train_inputs = ensure_model()

            row = pd.DataFrame([{
                "year": year,
                "mileage": mileage,                     
                "fiscal_power": fiscal_power,
                "number_of_doors": number_of_doors,
                "brand": brand,
                "condition": condition,
                "gearbox": gearbox,
                "fuel": fuel,
                "origin": origin,
                "first_owner": first_owner,
                "location": location,
                "sector": sector
            }])

            X_row = align_to_training_schema(row, train_inputs)
            pred = float(pipe.predict(X_row)[0])
            st.success(f"Predicted Price: MAD {pred:,.2f}")
        except Exception as e:
            st.error(f"Prediction failed: {e}")

# ---- Bulk upload ----
with right:
    st.subheader("📦 Batch Prediction (CSV)")
    st.caption(
        "Upload a CSV with **similar column names** as training features. "
        "No need to include `price` or any target-derived columns (e.g., `log_price`)."
    )
    up = st.file_uploader("Upload CSV", type=["csv"], key="batch_uploader")

    if up is not None:
        try:
            df_up = pd.read_csv(up, low_memory=False)
            st.write("Preview (first 10 rows):")
            st.dataframe(df_up.head(10), use_container_width=True)

            with st.spinner("Loading model..."):
                pipe, train_inputs = ensure_model()

            X_pred = align_to_training_schema(df_up, train_inputs)
            with st.spinner("Predicting..."):
                preds = pipe.predict(X_pred)

            out = df_up.copy()
            out["predicted_price"] = preds
            st.success("Batch prediction completed ✅")
            st.dataframe(out.head(200), use_container_width=True)

            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            fname = f"batch_predictions_{ts}.csv"
            st.download_button(
                "⬇️ Download Predictions CSV",
                data=out.to_csv(index=False),
                file_name=fname,
                mime="text/csv",
            )
        except Exception as e:
            st.error(f"Batch prediction failed: {e}")
    else:
        st.info("No file uploaded yet.")








