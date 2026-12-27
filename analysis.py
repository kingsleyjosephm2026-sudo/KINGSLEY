import json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ZIP_PATH = Path("1797833337810-zippto_night_owl_v1.1 (2).zip")
DATA_DIR = Path("data")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)

if ZIP_PATH.exists() and not DATA_DIR.exists():
    with zipfile.ZipFile(ZIP_PATH) as zf:
        zf.extractall(DATA_DIR)

def pick_col(df, candidates, required=False):
    cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols:
            return cols[cand.lower()]
    if required:
        raise KeyError(f"Missing column from {candidates}. Found: {list(df.columns)}")
    return None

orders = pd.read_csv(DATA_DIR / "orders.csv", low_memory=False)
stores = pd.read_csv(DATA_DIR / "stores.csv")
exp = pd.read_csv(DATA_DIR / "experiment_assignment.csv")
cost_rider = pd.read_csv(DATA_DIR / "cost_rider_by_hour.csv")
cost_sheet = json.loads((DATA_DIR / "cost_sheet.json").read_text())

raw_rows = len(orders)
oid_col = pick_col(orders, ["order_id", "id"], required=True)
user_col = pick_col(orders, ["user_id", "customer_id"], required=True)
store_col = pick_col(orders, ["store_id"], required=False)
city_col = pick_col(orders, ["city", "city_name"], required=False)
status_col = pick_col(orders, ["status", "order_status"], required=False)
ts_col = pick_col(orders, ["order_time", "created_at", "timestamp", "placed_at"], required=True)
gmv_col = pick_col(orders, ["gmv", "order_value", "amount", "total_amount"], required=True)
disc_col = pick_col(orders, ["discount", "promo_discount", "discounts"], required=False)
fee_col = pick_col(orders, ["delivery_fee", "shipping_fee"], required=False)
promised_col = pick_col(orders, ["promised_mins", "promised_minutes", "eta_mins"], required=False)
actual_col = pick_col(orders, ["delivery_mins", "actual_mins", "actual_minutes"], required=False)
ontime_col = pick_col(orders, ["on_time", "is_on_time"], required=False)

# 1. UTC detection (heuristic for strings with Z / +00:00 / UTC)
ts_str = orders[ts_col].astype(str)
utc_mask = ts_str.str.contains(r"Z|\+00:00|UTC", case=False, regex=True)
utc_rows = int(utc_mask.sum())

ts_parsed = pd.to_datetime(orders[ts_col], errors="coerce", utc=True)
orders["ts_ist"] = ts_parsed.dt.tz_convert("Asia/Kolkata")

# 2. Duplicates
before_dup = len(orders)
orders = orders.drop_duplicates().copy()
dup_removed = before_dup - len(orders)

# 3. Test orders & refunds
test_mask = pd.Series(False, index=orders.index)
for c in orders.select_dtypes(include="object").columns:
    test_mask |= orders[c].astype(str).str.contains(r"\btest\b", case=False, regex=True)
test_removed = int(test_mask.sum())
orders = orders[~test_mask].copy()

refund_rows = orders[pd.to_numeric(orders[gmv_col], errors="coerce") < 0].copy()
refund_by_order = refund_rows.groupby(oid_col)[gmv_col].sum().abs() if len(refund_rows) else pd.Series(dtype=float)
orders = orders[pd.to_numeric(orders[gmv_col], errors="coerce") >= 0].copy()

# 4. City normalization
if city_col:
    city_map = {
        "blr": "Bengaluru", "bangalore": "Bengaluru", "bengaluru": "Bengaluru",
        "bom": "Mumbai", "mumbai": "Mumbai",
        "del": "Delhi", "new delhi": "Delhi", "delhi": "Delhi",
        "hyd": "Hyderabad", "hyderabad": "Hyderabad",
    }
    orders["city_clean"] = (
        orders[city_col].astype(str).str.strip().str.lower().map(city_map)
        .fillna(orders[city_col].astype(str).str.strip().str.title())
    )
else:
    orders["city_clean"] = "Unknown"

# 5. Delivered filter
if status_col:
    delivered = orders[orders[status_col].astype(str).str.lower().str.contains("deliver")].copy()
else:
    delivered = orders.copy()

delivered["refund_gmv"] = delivered[oid_col].map(refund_by_order).fillna(0.0)
delivered["net_gmv"] = delivered[gmv_col] - delivered["refund_gmv"]
delivered["hour_ist"] = delivered["ts_ist"].dt.hour
delivered["is_night"] = delivered["hour_ist"].between(0, 3)
delivered["period"] = np.where(delivered["is_night"], "Night", "Day")
delivered["week"] = delivered["ts_ist"].dt.to_period("W-MON").astype(str)
launch_ist = pd.Timestamp("2026-09-28 00:00:00", tz="Asia/Kolkata")
delivered["since_launch"] = delivered["ts_ist"] >= launch_ist

if ontime_col:
    delivered["is_ontime"] = delivered[ontime_col].astype(bool)
elif promised_col and actual_col:
    delivered["is_ontime"] = delivered[actual_col] <= delivered[promised_col]
else:
    delivered["is_ontime"] = np.nan

# Costs
pkg_cost = float(cost_sheet.get("packaging_cost_per_order", cost_sheet.get("packaging", 0.0)))
night_store_cost = float(cost_sheet.get("night_store_cost_per_night", cost_sheet.get("store_night_cost", 0.0)))
rider_map = dict(zip(cost_rider.iloc[:, 0], cost_rider.iloc[:, 1]))
delivered["rider_cost"] = delivered["hour_ist"].map(rider_map).fillna(float(cost_rider.iloc[:, 1].mean()))
discount_val = pd.to_numeric(delivered[disc_col], errors="coerce").fillna(0.0) if disc_col else 0.0
fee_val = pd.to_numeric(delivered[fee_col], errors="coerce").fillna(0.0) if fee_col else 0.0

delivered["net_revenue"] = delivered["net_gmv"] - discount_val + fee_val
delivered["cm_ex_store"] = delivered["net_revenue"] - delivered["rider_cost"] - pkg_cost

launch = delivered[delivered["since_launch"]].copy()
store_col_clean = pick_col(stores, ["store_id"], required=False)
n_stores = len(stores[store_col_clean].unique()) if store_col_clean else 1
n_nights = launch[launch["is_night"]]["ts_ist"].dt.date.nunique()
total_store_night_cost = n_stores * n_nights * night_store_cost

night_launch = launch[launch["is_night"]]
day_launch = launch[~launch["is_night"]]

cm_night = (night_launch["cm_ex_store"].sum() - total_store_night_cost) / max(len(night_launch), 1)
cm_day = day_launch["cm_ex_store"].mean() if len(day_launch) else np.nan

# Experiment merge
exp_user_col = pick_col(exp, ["user_id", "customer_id"], required=True)
exp_grp_col = [c for c in exp.columns if c != exp_user_col][0]
night_counts = night_launch.groupby(user_col).size()
exp_df = exp[[exp_user_col, exp_grp_col]].drop_duplicates().copy()
exp_df["night_orders"] = exp_df[exp_user_col].map(night_counts).fillna(0)
groups = exp_df[exp_grp_col].dropna().unique()
g_treat = [g for g in groups if "free" in str(g).lower() or "treat" in str(g).lower()] or list(groups[:1])
g_ctrl = [g for g in groups if g not in g_treat] or list(groups[-1:])
t_vals = exp_df[exp_df[exp_grp_col].isin(g_treat)]["night_orders"]
c_vals = exp_df[exp_df[exp_grp_col].isin(g_ctrl)]["night_orders"]
t_mean, c_mean = t_vals.mean(), c_vals.mean()
lift_pct = ((t_mean - c_mean) / c_mean * 100) if c_mean else np.nan
t_stat, p_val = stats.ttest_ind(t_vals, c_vals, equal_var=False)

# Repeat rate
night_cust = night_launch.groupby(user_col).size()
repeat_rate = (night_cust >= 2).mean() * 100 if len(night_cust) else np.nan

# City night CM
city_night_cm = (
    night_launch.groupby("city_clean")["cm_ex_store"].mean().sort_values()
    if len(night_launch) else pd.Series(dtype=float)
)

answers = [
    ("Q1", "Delivered orders (all 16 weeks)", len(delivered)),
    ("Q2", "Net GMV by city since launch", launch.groupby("city_clean")["net_gmv"].sum().sort_values(ascending=False).to_dict()),
    ("Q3", "Night order share since launch (%)", round(len(night_launch) / max(len(launch), 1) * 100, 2)),
    ("Q4", "AOV night / day since launch", {"night": round(night_launch[gmv_col].mean(), 2), "day": round(day_launch[gmv_col].mean(), 2)}),
    ("Q5", "On-time % night / day since launch", {"night": round(night_launch["is_ontime"].mean() * 100, 2), "day": round(day_launch["is_ontime"].mean() * 100, 2)}),
    ("Q6", "CM/order night / day since launch", {"night": round(cm_night, 2), "day": round(cm_day, 2)}),
    ("Q7", "Most negative CM/night-order city", city_night_cm.index[0] if len(city_night_cm) else "N/A"),
    ("Q8", "Night repeat rate (%)", round(repeat_rate, 2)),
    ("Q9", "Refund rate % night / day", {
        "night": round(night_launch["refund_gmv"].sum() / max(night_launch[gmv_col].sum(), 1) * 100, 2),
        "day": round(day_launch["refund_gmv"].sum() / max(day_launch[gmv_col].sum(), 1) * 100, 2),
    }),
    ("Q10", "Duplicate order rows removed", dup_removed),
    ("Q11", "Raw rows with UTC timestamps", utc_rows),
    ("Q12", "Exp night orders/user (treat, ctrl, lift %, p)", {
        "treat": round(t_mean, 4), "ctrl": round(c_mean, 4), "lift_pct": round(lift_pct, 2), "p_val": float(p_val)
    }),
]

pd.DataFrame(answers, columns=["id", "question", "answer"]).to_csv(OUT_DIR / "answers_12.csv", index=False)
pd.DataFrame([{
    "raw_rows": raw_rows, "dup_removed": dup_removed, "test_removed": test_removed,
    "utc_rows": utc_rows, "delivered_orders": len(delivered), "launch_orders": len(launch),
    "total_store_night_cost": total_store_night_cost,
}]).to_csv(OUT_DIR / "quality_summary.csv", index=False)

launch[[oid_col, user_col, "city_clean", "week", "hour_ist", "period", gmv_col, "refund_gmv", "net_gmv", "cm_ex_store", "is_ontime"]].to_csv(
    OUT_DIR / "launch_clean.csv", index=False
)
print("Saved outputs/answers_12.csv, quality_summary.csv, launch_clean.csv")