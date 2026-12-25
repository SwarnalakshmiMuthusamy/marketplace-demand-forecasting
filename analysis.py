"""
Marketplace demand forecasting: NYC yellow taxi trips, Jan-Feb 2024.
Personal portfolio project using public NYC TLC data.
Run:  pip install -r requirements.txt && python analysis.py
Outputs: images/*.png, results.json, data/hourly_demand.csv, data/daily_demand.csv
"""
import json, sqlite3, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = Path(__file__).resolve().parent
DATA, IMG = ROOT / "data", ROOT / "images"
DATA.mkdir(exist_ok=True); IMG.mkdir(exist_ok=True)
BASE = "https://d37ci6vzurychx.cloudfront.net"
FILES = {
    "yellow_tripdata_2024-01.parquet": f"{BASE}/trip-data/yellow_tripdata_2024-01.parquet",
    "yellow_tripdata_2024-02.parquet": f"{BASE}/trip-data/yellow_tripdata_2024-02.parquet",
    "taxi_zone_lookup.csv": f"{BASE}/misc/taxi_zone_lookup.csv",
}
for name, url in FILES.items():
    if not (DATA / name).exists():
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(url, DATA / name)

COLS = ["tpep_pickup_datetime", "passenger_count", "trip_distance",
        "PULocationID", "fare_amount", "total_amount"]
frames = [pd.read_parquet(DATA / f, columns=COLS)
          for f in FILES if f.endswith(".parquet")]
df = pd.concat(frames, ignore_index=True)
raw_rows = len(df)
df = df.rename(columns={"tpep_pickup_datetime": "pickup"})
df["pickup"] = pd.to_datetime(df["pickup"], errors="coerce")
# Cleaning rules (documented in README): valid window, positive fare/distance
df = df[df["pickup"].between("2024-01-01", "2024-02-29 23:59:59")]
df = df[(df["total_amount"] > 0) & (df["total_amount"] < 500)
        & (df["trip_distance"] > 0) & (df["trip_distance"] < 100)]
clean_rows = len(df)
df["date"] = df["pickup"].dt.normalize()
df["hour"] = df["pickup"].dt.hour
df["dow"] = df["pickup"].dt.day_name()

zones = pd.read_csv(DATA / "taxi_zone_lookup.csv")
df = df.merge(zones[["LocationID", "Borough", "Zone"]],
              left_on="PULocationID", right_on="LocationID", how="left")

hourly = (df.groupby([df["pickup"].dt.floor("h").rename("hour_ts")])
            .agg(trips=("pickup", "size"), revenue=("total_amount", "sum"),
                 avg_fare=("total_amount", "mean"),
                 avg_distance=("trip_distance", "mean"))
            .reset_index())
daily = (df.groupby("date")
           .agg(trips=("pickup", "size"), revenue=("total_amount", "sum"),
                avg_fare=("total_amount", "mean"))
           .reset_index())
hourly.to_csv(DATA / "hourly_demand.csv", index=False)
daily.to_csv(DATA / "daily_demand.csv", index=False)

# --- SQL layer (SQLite) over the aggregated tables; see sql/queries.sql ---
con = sqlite3.connect(":memory:")
hourly.assign(hour=hourly["hour_ts"].dt.hour,
              dow=hourly["hour_ts"].dt.day_name()).to_sql("hourly", con, index=False)
daily.to_sql("daily", con, index=False)
peak_hour_sql = pd.read_sql(
    "SELECT hour, ROUND(AVG(trips)) AS avg_trips FROM hourly "
    "GROUP BY hour ORDER BY avg_trips DESC LIMIT 5", con)
con.close()

# --- Forecast: daily trips, last 14 days as holdout ---
d = daily.copy()
d["t"] = np.arange(len(d))
d["dow_num"] = d["date"].dt.dayofweek
for lag in (7, 14):
    d[f"lag{lag}"] = d["trips"].shift(lag)
d["roll7"] = d["trips"].shift(7).rolling(7).mean()
feat = ["t", "lag7", "lag14", "roll7"]
X = pd.get_dummies(d[feat + ["dow_num"]], columns=["dow_num"], drop_first=True).astype(float)
mask = X.notna().all(axis=1)
X, y, dates = X[mask], d.loc[mask, "trips"].astype(float), d.loc[mask, "date"]
Xtr, Xte, ytr, yte = X.iloc[:-14], X.iloc[-14:], y.iloc[:-14], y.iloc[-14:]

def ridge_fit(X, y, alpha=10.0):
    Xm, ym = X.mean(), y.mean()
    Xc, yc = (X - Xm).values, (y - ym).values
    beta = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ yc)
    return beta, Xm, ym

beta, Xm, ym = ridge_fit(Xtr, ytr)
pred = ym + (Xte - Xm).values @ beta
seasonal_naive = d.set_index("date")["trips"].shift(7).loc[dates.iloc[-14:]].values
ma7 = d.set_index("date")["trips"].shift(7).rolling(7).mean().loc[dates.iloc[-14:]].values

def metrics(actual, p):
    e = actual - p
    return {"MAE": round(float(np.mean(np.abs(e)))),
            "RMSE": round(float(np.sqrt(np.mean(e**2)))),
            "MAPE_pct": round(float(np.mean(np.abs(e / actual)) * 100), 2)}

m_ridge, m_naive, m_ma = metrics(yte.values, pred), metrics(yte.values, seasonal_naive), metrics(yte.values, ma7)

hour_profile = df.groupby("hour").size() / df["date"].nunique()
dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
dow_profile = df.groupby(["date", "dow"]).size().reset_index(name="trips") \
                .groupby("dow")["trips"].mean().reindex(dow_order)
borough = df["Borough"].value_counts(normalize=True).mul(100).round(1)
top_zones = df["Zone"].value_counts().head(8)
weekend = df[df["pickup"].dt.dayofweek >= 5].groupby("date").size().mean()
weekday = df[df["pickup"].dt.dayofweek < 5].groupby("date").size().mean()

results = {
    "raw_rows": int(raw_rows), "clean_rows": int(clean_rows),
    "period": "2024-01-01 to 2024-02-29",
    "avg_daily_trips": round(float(daily["trips"].mean())),
    "avg_daily_revenue_usd": round(float(daily["revenue"].mean())),
    "avg_fare_usd": round(float(df["total_amount"].mean()), 2),
    "peak_hour": int(hour_profile.idxmax()),
    "peak_hour_avg_trips": round(float(hour_profile.max())),
    "quiet_hour": int(hour_profile.idxmin()),
    "peak_to_quiet_ratio": round(float(hour_profile.max() / hour_profile.min()), 1),
    "best_dow": str(dow_profile.idxmax()), "best_dow_avg_trips": round(float(dow_profile.max())),
    "weekday_avg_trips": round(float(weekday)), "weekend_avg_trips": round(float(weekend)),
    "borough_share_pct": borough.to_dict(),
    "top_pickup_zone": str(top_zones.index[0]), "top_zone_trips": int(top_zones.iloc[0]),
    "forecast_holdout_days": 14,
    "ridge": m_ridge, "seasonal_naive": m_naive, "moving_avg_7d": m_ma,
    "mape_improvement_vs_naive_pct": round((m_naive["MAPE_pct"] - m_ridge["MAPE_pct"]) / m_naive["MAPE_pct"] * 100, 1),
}
(ROOT / "results.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
print("\nPeak hours (SQL):\n", peak_hour_sql.to_string(index=False))

# --- Charts (clean, Power BI-style) ---
NAVY, TEAL, AMBER, GREY = "#1B2A4A", "#0E9A8B", "#F2A93B", "#8A94A6"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#D8DEE9",
                     "axes.grid": True, "grid.color": "#E6EAF2", "figure.dpi": 200})
def style(ax, title, sub=""):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=NAVY, pad=14)
    if sub: ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9, color=GREY)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(colors="#44506B", labelsize=9)

# 1 forecast
fig, ax = plt.subplots(figsize=(10, 4.6))
ax.plot(dates.iloc[:-14], ytr, color=GREY, lw=1.4, label="Actual (train)")
ax.plot(dates.iloc[-14:], yte, color=NAVY, lw=2.2, marker="o", ms=4, label="Actual (holdout)")
ax.plot(dates.iloc[-14:], pred, color=TEAL, lw=2.2, ls="--", marker="s", ms=4,
        label=f"Ridge forecast (MAPE {m_ridge['MAPE_pct']}%)")
ax.plot(dates.iloc[-14:], seasonal_naive, color=AMBER, lw=1.6, ls=":",
        label=f"Seasonal naive (MAPE {m_naive['MAPE_pct']}%)")
style(ax, "Daily trip demand: actual vs forecast",
      "NYC yellow taxi, Jan-Feb 2024 | 14-day holdout, one-week-ahead features")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
ax.legend(frameon=False, fontsize=9, loc="upper left"); fig.tight_layout()
fig.savefig(IMG / "forecast_daily.png", bbox_inches="tight"); plt.close(fig)

# 2 hourly
fig, ax = plt.subplots(figsize=(10, 4.4))
colors = [AMBER if h == results["peak_hour"] else TEAL for h in hour_profile.index]
ax.bar(hour_profile.index, hour_profile.values, color=colors, width=0.75)
style(ax, "Average trips by hour of day", "Peak highlighted | averaged over 60 days")
ax.set_xlabel("Hour"); ax.set_ylabel("Avg trips")
fig.tight_layout(); fig.savefig(IMG / "hourly_profile.png", bbox_inches="tight"); plt.close(fig)

# 3 dow + borough
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw={"width_ratios": [1.4, 1]})
axes[0].bar([x[:3] for x in dow_profile.index], dow_profile.values, color=NAVY, width=0.65)
style(axes[0], "Average daily trips by weekday")
axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
b = borough[borough > 0.5]
axes[1].barh(b.index[::-1], b.values[::-1], color=TEAL, height=0.6)
style(axes[1], "Pickup share by borough (%)")
fig.tight_layout(); fig.savefig(IMG / "weekday_borough.png", bbox_inches="tight"); plt.close(fig)

# 4 dashboard composite
fig = plt.figure(figsize=(12, 7.2))
gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.25, top=0.84)
fig.suptitle("NYC Marketplace Demand Dashboard  |  Yellow Taxi, Jan-Feb 2024",
             fontsize=15, fontweight="bold", color=NAVY, x=0.06, ha="left", y=0.98)
kpis = (f"Trips analysed: {clean_rows:,}    Avg daily trips: {results['avg_daily_trips']:,}    "
        f"Avg fare: ${results['avg_fare_usd']}    Peak hour: {results['peak_hour']}:00    "
        f"Forecast MAPE: {m_ridge['MAPE_pct']}%")
fig.text(0.06, 0.93, kpis, fontsize=10.5, color="#44506B")
ax = fig.add_subplot(gs[0, :])
ax.plot(daily["date"], daily["trips"], color=NAVY, lw=1.6)
ax.plot(dates.iloc[-14:], pred, color=TEAL, lw=2, ls="--", label="Forecast (holdout)")
style(ax, "Daily demand and 14-day forecast"); ax.legend(frameon=False, fontsize=9)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
ax = fig.add_subplot(gs[1, 0]); ax.bar(hour_profile.index, hour_profile.values, color=TEAL, width=0.75)
style(ax, "Avg trips by hour")
ax = fig.add_subplot(gs[1, 1]); ax.bar([x[:3] for x in dow_profile.index], dow_profile.values, color=AMBER, width=0.65)
style(ax, "Avg trips by weekday")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
fig.savefig(IMG / "dashboard.png", bbox_inches="tight"); plt.close(fig)
print("Charts written to", IMG)
