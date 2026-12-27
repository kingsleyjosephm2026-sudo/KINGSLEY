import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Zippto Night Owl", layout="wide")
st.title("Zippto Night Owl — Unit Economics & Experiment")

answers = pd.read_csv("outputs/answers_12.csv")
df = pd.read_csv("outputs/launch_clean.csv")

c1, c2, c3, c4 = st.sidebar.multiselect, st.sidebar.selectbox, st.sidebar, st.sidebar
cities = st.sidebar.multiselect("City", sorted(df["city_clean"].dropna().unique()), default=sorted(df["city_clean"].dropna().unique()))
periods = st.sidebar.multiselect("Hour Band", ["Night", "Day"], default=["Night", "Day"])
weeks = st.sidebar.multiselect("Week", sorted(df["week"].dropna().unique()), default=sorted(df["week"].dropna().unique()))

f = df[df["city_clean"].isin(cities) & df["period"].isin(periods) & df["week"].isin(weeks)]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Orders", f"{len(f):,}")
k2.metric("Net GMV", f"₹{f['net_gmv'].sum():,.0f}")
k3.metric("AOV", f"₹{f.iloc[:, 6].mean():,.1f}" if len(f) else "₹0")
k4.metric("CM/Order (ex-store)", f"₹{f['cm_ex_store'].mean():,.2f}" if len(f) else "₹0")
k5.metric("On-Time %", f"{f['is_ontime'].mean()*100:.1f}%" if len(f) else "0%")

st.plotly_chart(px.bar(f.groupby(["week", "period"], as_index=False)["net_gmv"].sum(), x="week", y="net_gmv", color="period", barmode="group"), use_container_width=True)
st.subheader("12 Business Questions")
st.dataframe(answers, use_container_width=True)
st.subheader("Order Drill-Down")
st.dataframe(f.head(500), use_container_width=True)