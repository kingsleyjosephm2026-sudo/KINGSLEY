from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Zippto Night Owl", layout="wide")
st.title("Zippto Night Owl — Unit Economics & Experiment")

def load_csv_safe(name: str) -> pd.DataFrame:
    for p in [Path("outputs") / name, Path(name)]:
        if p.exists() and p.stat().st_size > 0:
            try:
                return pd.read_csv(p)
            except pd.errors.EmptyDataError:
                pass
    return pd.DataFrame()

answers = load_csv_safe("answers_12.csv")
df = load_csv_safe("launch_clean_sample.csv")

if df.empty:
    st.warning("outputs/launch_clean.csv is empty or missing. Upload populated CSVs to outputs/ on GitHub.")
    if not answers.empty:
        st.dataframe(answers, use_container_width=True)
    st.stop()

cities = st.sidebar.multiselect("City", sorted(df["city_clean"].dropna().unique()), default=sorted(df["city_clean"].dropna().unique()))
periods = st.sidebar.multiselect("Hour Band", ["Night", "Day"], default=["Night", "Day"])
weeks = st.sidebar.multiselect("Week", sorted(df["week"].dropna().unique()), default=sorted(df["week"].dropna().unique()))

f = df[df["city_clean"].isin(cities) & df["period"].isin(periods) & df["week"].isin(weeks)]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Orders", f"{len(f):,}")
k2.metric("Net GMV", f"₹{f['net_gmv'].sum():,.0f}" if "net_gmv" in f else "₹0")
k3.metric("AOV", f"₹{f.iloc[:, 6].mean():,.1f}" if len(f) and f.shape[1] > 6 else "₹0")
k4.metric("CM/Order (ex-store)", f"₹{f['cm_ex_store'].mean():,.2f}" if "cm_ex_store" in f and len(f) else "₹0")
k5.metric("On-Time %", f"{f['is_ontime'].mean()*100:.1f}%" if "is_ontime" in f and len(f) else "0%")

if {"week", "period", "net_gmv"}.issubset(f.columns) and len(f):
    st.plotly_chart(
        px.bar(f.groupby(["week", "period"], as_index=False)["net_gmv"].sum(), x="week", y="net_gmv", color="period", barmode="group"),
        use_container_width=True,
    )
st.subheader("12 Business Questions")
st.dataframe(answers, use_container_width=True)
st.subheader("Order Drill-Down")
st.dataframe(f.head(500), use_container_width=True)
