"""
Marketplace demand forecasting: NYC yellow taxi trips, Jan-Feb 2024.
Personal portfolio project using public NYC TLC data + Open-Meteo weather.
Run:  pip install -r requirements.txt && python analysis.py
Outputs: images/*.png, results.json, data/hourly_demand.csv, data/daily_demand.csv,
         data/weather_daily.csv, data/zone_hour_forecast.csv, data/zone_hour_supply.csv
Advanced version: weather + holiday features, gradient boosting vs ridge vs
seasonal naive, rolling-origin backtest, permutation feature importance, and a
zone x hour-of-day forecast for the top 10 pickup zones.
"""
import json, sqlite3, urllib.request, urllib.parse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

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

# --- Weather: NYC daily, Open-Meteo archive API (cached to CSV) ---
WEATHER_CSV = DATA / "weather_daily.csv"
if not WEATHER_CSV.exists():
    params = urllib.parse.urlencode({
        "latitude": 40.7128, "longitude": -74.0060,
        "start_date": "2024-01-01", "end_date": "2024-02-29",
        "daily": ("temperature_2m_mean,temperature_2m_max,temperature_2m_min,"
                  "precipitation_sum,snowfall_sum,wind_speed_10m_max"),
        "timezone": "America/New_York"})
    url = f"https://archive-api.open-meteo.com/v1/archive?{params}"
    print("Downloading weather from Open-Meteo ...")
    with urllib.request.urlopen(url) as r:
        payload = json.loads(r.read())
    w = pd.DataFrame(payload["daily"]).rename(columns={
        "time": "date", "temperature_2m_mean": "temp_mean_c",
        "temperature_2m_max": "temp_max_c", "temperature_2m_min": "temp_min_c",
        "precipitation_sum": "precip_mm", "snowfall_sum": "snowfall_cm",
        "wind_speed_10m_max": "wind_max_kmh"})
    w.to_csv(WEATHER_CSV, index=False)
weather = pd.read_csv(WEATHER_CSV, parse_dates=["date"])

# US federal holidays in window: New Year's Day, MLK Day, Presidents Day
HOLIDAYS = pd.to_datetime(["2024-01-01", "2024-01-15", "2024-02-19"])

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

def metrics(actual, p):
    actual, p = np.asarray(actual, float), np.asarray(p, float)
    e = actual - p
    nz = actual > 0  # MAPE undefined at zero actuals (zone-hour overnight cells)
    return {"MAE": round(float(np.mean(np.abs(e)))),
            "RMSE": round(float(np.sqrt(np.mean(e**2)))),
            "MAPE_pct": round(float(np.mean(np.abs(e[nz] / actual[nz])) * 100), 2),
            "WAPE_pct": round(float(np.sum(np.abs(e)) / np.sum(actual) * 100), 2)}

# --- Daily forecast: calendar + lag + weather + holiday features ---
# NOTE: weather inputs are observed actuals. In production the same fields
# would come from a weather forecast; using actuals assumes a perfect
# weather forecast and slightly flatters accuracy (see README limitations).
d = daily.merge(weather, on="date", how="left")
d["t"] = np.arange(len(d))
d["dow_num"] = d["date"].dt.dayofweek
d["is_weekend"] = (d["dow_num"] >= 5).astype(int)
d["is_holiday"] = d["date"].isin(HOLIDAYS).astype(int)
for lag in (7, 14):
    d[f"lag{lag}"] = d["trips"].shift(lag)
d["roll7"] = d["trips"].shift(7).rolling(7).mean()
WEATHER_FEAT = ["temp_mean_c", "temp_max_c", "temp_min_c",
                "precip_mm", "snowfall_cm", "wind_max_kmh"]
feat = ["t", "lag7", "lag14", "roll7", "is_weekend", "is_holiday"] + WEATHER_FEAT
X = pd.get_dummies(d[feat + ["dow_num"]], columns=["dow_num"], drop_first=True).astype(float)
mask = X.notna().all(axis=1)
X, y, dates = X[mask].reset_index(drop=True), d.loc[mask, "trips"].astype(float).reset_index(drop=True), d.loc[mask, "date"].reset_index(drop=True)
d_masked = d[mask].reset_index(drop=True)

def ridge_fit_predict(Xtr, ytr, Xte, alpha=10.0):
    Xm, ym = Xtr.mean(), ytr.mean()
    Xc, yc = (Xtr - Xm).values, (ytr - ym).values
    beta = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(Xtr.shape[1]), Xc.T @ yc)
    return ym + (Xte - Xm).values @ beta

def hgb():
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_depth=3,
        min_samples_leaf=5, l2_regularization=1.0, random_state=42)

def predict_all(train_idx, test_idx):
    """Predict test rows with each model, trained only on train rows."""
    out = {}
    out["ridge"] = ridge_fit_predict(X.iloc[train_idx], y.iloc[train_idx], X.iloc[test_idx])
    m = hgb().fit(X.iloc[train_idx], y.iloc[train_idx])
    out["gradient_boosting"] = m.predict(X.iloc[test_idx])
    out["_hgb_model"] = m
    out["seasonal_naive"] = d_masked["lag7"].iloc[test_idx].values
    out["moving_avg_7d"] = d_masked["roll7"].iloc[test_idx].values
    return out

MODELS = ["gradient_boosting", "ridge", "seasonal_naive", "moving_avg_7d"]

# 14-day holdout (last 14 usable days)
n = len(X)
hold_test = list(range(n - 14, n)); hold_train = list(range(0, n - 14))
hold = predict_all(hold_train, hold_test)
hold_metrics = {k: metrics(y.iloc[hold_test], hold[k]) for k in MODELS}
pred = hold["ridge"]; pred_gb = hold["gradient_boosting"]
seasonal_naive = hold["seasonal_naive"]
m_ridge, m_naive, m_ma = hold_metrics["ridge"], hold_metrics["seasonal_naive"], hold_metrics["moving_avg_7d"]
m_gb = hold_metrics["gradient_boosting"]
Xtr, Xte, ytr, yte = X.iloc[hold_train], X.iloc[hold_test], y.iloc[hold_train], y.iloc[hold_test]

# Rolling-origin backtest: 4 folds, each a 7-day test week, expanding train
folds = []
for k in range(4, 0, -1):
    test_idx = list(range(n - 7 * k, n - 7 * (k - 1)))
    train_idx = list(range(0, n - 7 * k))
    preds = predict_all(train_idx, test_idx)
    fold = {"test_start": str(dates.iloc[test_idx[0]].date()),
            "test_end": str(dates.iloc[test_idx[-1]].date()),
            "train_days": len(train_idx)}
    for model in MODELS:
        fold[model] = metrics(y.iloc[test_idx], preds[model])
    folds.append(fold)
backtest_avg = {model: {
    "MAE": round(float(np.mean([f[model]["MAE"] for f in folds]))),
    "MAPE_pct": round(float(np.mean([f[model]["MAPE_pct"] for f in folds])), 2),
    "WAPE_pct": round(float(np.mean([f[model]["WAPE_pct"] for f in folds])), 2)}
    for model in MODELS}

# Permutation importance for gradient boosting, scored on the holdout
perm = permutation_importance(hold["_hgb_model"], Xte, yte, n_repeats=30,
                              random_state=42, scoring="neg_mean_absolute_error")
importance = sorted(
    [{"feature": f, "mae_increase": round(float(v))}
     for f, v in zip(X.columns, perm.importances_mean)],
    key=lambda r: -r["mae_increase"])

# --- Zone x hour forecast: top 10 pickup zones ---
top10 = df["Zone"].value_counts().head(10).index.tolist()
zh_counts = (df[df["Zone"].isin(top10)]
             .groupby(["date", "Zone", "hour"]).size().rename("trips").reset_index())
all_dates = pd.date_range("2024-01-01", "2024-02-29", freq="D")
grid = pd.MultiIndex.from_product([all_dates, top10, range(24)],
                                  names=["date", "Zone", "hour"]).to_frame(index=False)
zh = grid.merge(zh_counts, on=["date", "Zone", "hour"], how="left")
zh["trips"] = zh["trips"].fillna(0).astype(int)
zh = zh.merge(weather, on="date", how="left")
zh["dow_num"] = zh["date"].dt.dayofweek
zh["is_weekend"] = (zh["dow_num"] >= 5).astype(int)
zh["is_holiday"] = zh["date"].isin(HOLIDAYS).astype(int)
zh["hour_sin"] = np.sin(2 * np.pi * zh["hour"] / 24)
zh["hour_cos"] = np.cos(2 * np.pi * zh["hour"] / 24)
zh = zh.sort_values(["Zone", "hour", "date"]).reset_index(drop=True)
g = zh.groupby(["Zone", "hour"])["trips"]
zh["lag7"] = g.shift(7)
zh["lag14"] = g.shift(14)
zh["roll7"] = g.transform(lambda s: s.shift(7).rolling(7).mean())
zh_feat = (["hour", "hour_sin", "hour_cos", "dow_num", "is_weekend",
            "is_holiday", "lag7", "lag14", "roll7"] + WEATHER_FEAT)
Xz = pd.get_dummies(zh[zh_feat + ["Zone"]], columns=["Zone"], drop_first=True).astype(float)
zh_mask = Xz.notna().all(axis=1)
zh_u, Xz_u = zh[zh_mask].reset_index(drop=True), Xz[zh_mask].reset_index(drop=True)
cutoff = pd.Timestamp("2024-02-16")  # last 14 days = holdout
tr = zh_u["date"] < cutoff; te = ~tr
zh_model = HistGradientBoostingRegressor(
    max_iter=400, learning_rate=0.06, max_depth=None, max_leaf_nodes=31,
    min_samples_leaf=20, l2_regularization=1.0, random_state=42)
zh_model.fit(Xz_u[tr], zh_u.loc[tr, "trips"])
zh_u["predicted"] = np.clip(zh_model.predict(Xz_u), 0, None)
zh_test = zh_u[te].copy()
zh_metrics = metrics(zh_test["trips"], zh_test["predicted"])
zh_naive_metrics = metrics(zh_test["trips"], zh_test["lag7"])
# Peak-hour subset (15:00-20:59) accuracy, where supply decisions matter most
peak = zh_test[zh_test["hour"].between(15, 20)]
zh_peak_metrics = metrics(peak["trips"], peak["predicted"])
zh_test[["date", "Zone", "hour", "trips", "predicted"]].to_csv(
    DATA / "zone_hour_forecast.csv", index=False)
# Supply positioning: highest predicted zone-hours (avg over holdout days)
supply = (zh_test.groupby(["Zone", "hour"])
          .agg(avg_predicted_trips=("predicted", "mean"),
               avg_actual_trips=("trips", "mean")).reset_index()
          .sort_values("avg_predicted_trips", ascending=False).head(15))
supply["avg_predicted_trips"] = supply["avg_predicted_trips"].round(1)
supply["avg_actual_trips"] = supply["avg_actual_trips"].round(1)
supply.to_csv(DATA / "zone_hour_supply.csv", index=False)
# Heatmap data: avg predicted trips by zone x hour
heat = (zh_test.groupby(["Zone", "hour"])["predicted"].mean()
        .unstack().reindex(top10))

hour_profile = df.groupby("hour").size() / df["date"].nunique()
dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
dow_profile = df.groupby(["date", "dow"]).size().reset_index(name="trips") \
                .groupby("dow")["trips"].mean().reindex(dow_order)
borough = df["Borough"].value_counts(normalize=True).mul(100).round(1)
top_zones = df["Zone"].value_counts().head(8)
weekend = df[df["pickup"].dt.dayofweek >= 5].groupby("date").size().mean()
weekday = df[df["pickup"].dt.dayofweek < 5].groupby("date").size().mean()
best_model = min(MODELS, key=lambda k: backtest_avg[k]["MAPE_pct"])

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
    "weather_source": "Open-Meteo archive API, NYC daily Jan-Feb 2024",
    "holidays_modelled": [str(x.date()) for x in HOLIDAYS],
    "forecast_holdout_days": 14,
    "holdout": hold_metrics,
    "ridge": m_ridge, "gradient_boosting": m_gb,
    "seasonal_naive": m_naive, "moving_avg_7d": m_ma,
    "backtest_folds": folds,
    "backtest_average": backtest_avg,
    "best_model_by_backtest_mape": best_model,
    "permutation_importance_top10": importance[:10],
    "zone_hour": {
        "top10_zones": top10,
        "holdout_rows": int(len(zh_test)),
        "gradient_boosting": zh_metrics,
        "seasonal_naive_lag7": zh_naive_metrics,
        "peak_hours_15_20": zh_peak_metrics,
        "top_supply_zone_hours": supply.to_dict("records"),
    },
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

# 1 forecast: actual vs gradient boosting vs ridge vs naive
fig, ax = plt.subplots(figsize=(10, 4.6))
ax.plot(dates.iloc[:-14], ytr, color=GREY, lw=1.4, label="Actual (train)")
ax.plot(dates.iloc[-14:], yte, color=NAVY, lw=2.2, marker="o", ms=4, label="Actual (holdout)")
ax.plot(dates.iloc[-14:], pred_gb, color=TEAL, lw=2.2, ls="--", marker="s", ms=4,
        label=f"Gradient boosting (MAPE {m_gb['MAPE_pct']}%)")
ax.plot(dates.iloc[-14:], pred, color=AMBER, lw=1.8, ls="-.", marker="^", ms=4,
        label=f"Ridge (MAPE {m_ridge['MAPE_pct']}%)")
ax.plot(dates.iloc[-14:], seasonal_naive, color=GREY, lw=1.4, ls=":",
        label=f"Seasonal naive (MAPE {m_naive['MAPE_pct']}%)")
style(ax, "Daily trip demand: actual vs forecast",
      "NYC yellow taxi, Jan-Feb 2024 | 14-day holdout | weather + holiday features")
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

# 4 model comparison: backtest vs holdout MAPE
labels = {"gradient_boosting": "Gradient\nboosting", "ridge": "Ridge",
          "seasonal_naive": "Seasonal\nnaive", "moving_avg_7d": "7-day\nmoving avg"}
fig, ax = plt.subplots(figsize=(10, 4.6))
xpos = np.arange(len(MODELS)); wdt = 0.38
ax.bar(xpos - wdt/2, [backtest_avg[m]["MAPE_pct"] for m in MODELS], wdt,
       color=TEAL, label="Rolling-origin backtest (4 x 7-day folds, avg)")
ax.bar(xpos + wdt/2, [hold_metrics[m]["MAPE_pct"] for m in MODELS], wdt,
       color=NAVY, label="14-day holdout")
for i, m in enumerate(MODELS):
    ax.text(i - wdt/2, backtest_avg[m]["MAPE_pct"] + 0.15,
            f"{backtest_avg[m]['MAPE_pct']:.2f}%", ha="center", fontsize=9, color=NAVY)
    ax.text(i + wdt/2, hold_metrics[m]["MAPE_pct"] + 0.15,
            f"{hold_metrics[m]['MAPE_pct']:.2f}%", ha="center", fontsize=9, color=NAVY)
ax.set_xticks(xpos); ax.set_xticklabels([labels[m] for m in MODELS])
ax.set_ylabel("MAPE (%)")
style(ax, "Model comparison: backtest vs holdout MAPE",
      "Lower is better | weather + holiday features for ridge and gradient boosting")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(IMG / "model_comparison.png", bbox_inches="tight"); plt.close(fig)

# 5 permutation feature importance (top 10)
top_imp = importance[:10][::-1]
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.barh([r["feature"] for r in top_imp], [r["mae_increase"] for r in top_imp], color=TEAL)
ax.set_xlabel("Increase in holdout MAE when feature is shuffled (trips/day)")
style(ax, "Gradient boosting: permutation feature importance",
      "Top 10 features | scored on the 14-day holdout, 30 repeats")
fig.tight_layout(); fig.savefig(IMG / "feature_importance.png", bbox_inches="tight"); plt.close(fig)

# 6 zone x hour heatmap (avg predicted trips, holdout)
fig, ax = plt.subplots(figsize=(11, 5.2))
im = ax.imshow(heat.values, aspect="auto", cmap="YlGnBu")
ax.set_xticks(range(24)); ax.set_xticklabels(range(24), fontsize=8)
ax.set_yticks(range(len(heat.index))); ax.set_yticklabels(heat.index, fontsize=9)
ax.set_xlabel("Hour of day")
style(ax, "Zone x hour forecast: avg predicted pickups per hour",
      "Top 10 pickup zones | averaged over the 14-day holdout")
fig.colorbar(im, ax=ax, label="Avg predicted trips")
fig.tight_layout(); fig.savefig(IMG / "zone_hour_heatmap.png", bbox_inches="tight"); plt.close(fig)

# 7 dashboard composite
fig = plt.figure(figsize=(12, 7.2))
gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.25, top=0.84)
fig.suptitle("NYC Marketplace Demand Dashboard  |  Yellow Taxi, Jan-Feb 2024",
             fontsize=15, fontweight="bold", color=NAVY, x=0.06, ha="left", y=0.98)
best_hold = hold_metrics[best_model]["MAPE_pct"]
kpis = (f"Trips analysed: {clean_rows:,}    Avg daily trips: {results['avg_daily_trips']:,}    "
        f"Avg fare: ${results['avg_fare_usd']}    Peak hour: {results['peak_hour']}:00    "
        f"Best model ({labels[best_model].replace(chr(10),' ')}) backtest MAPE: "
        f"{backtest_avg[best_model]['MAPE_pct']}%")
fig.text(0.06, 0.93, kpis, fontsize=10.5, color="#44506B")
ax = fig.add_subplot(gs[0, :])
ax.plot(daily["date"], daily["trips"], color=NAVY, lw=1.6)
ax.plot(dates.iloc[-14:], pred_gb, color=TEAL, lw=2, ls="--", label="Gradient boosting (holdout)")
ax.plot(dates.iloc[-14:], pred, color=AMBER, lw=1.6, ls="-.", label="Ridge (holdout)")
style(ax, "Daily demand and 14-day forecast"); ax.legend(frameon=False, fontsize=9)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
ax = fig.add_subplot(gs[1, 0]); ax.bar(hour_profile.index, hour_profile.values, color=TEAL, width=0.75)
style(ax, "Avg trips by hour")
ax = fig.add_subplot(gs[1, 1])
ax.bar([labels[m].replace("\n", " ") for m in MODELS],
       [backtest_avg[m]["MAPE_pct"] for m in MODELS], color=AMBER, width=0.65)
style(ax, "Backtest MAPE by model (%)")
fig.savefig(IMG / "dashboard.png", bbox_inches="tight"); plt.close(fig)
print("Charts written to", IMG)
