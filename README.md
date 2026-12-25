# Marketplace Demand Forecasting: NYC Taxi Trips

A personal portfolio project by Swarnalakshmi Muthusamy. I used public New York City yellow taxi trip data to study marketplace demand patterns and build a daily demand forecast, the same kind of analysis a rideshare or delivery marketplace uses for supply planning, incentive timing, and capacity decisions.

![Dashboard](images/dashboard.png)

## Problem

Marketplaces lose money in two directions: too little supply at peak times means missed trips and long waits, and too much supply in quiet hours means idle drivers and wasted incentives. This project asks three questions:

1. When does demand actually peak, by hour and by weekday?
2. Where is demand concentrated geographically?
3. How accurately can daily demand be forecast one week ahead with simple, explainable features?

## Data

- Source: NYC Taxi and Limousine Commission (TLC) trip record data, yellow taxi, January and February 2024.
- Dataset page: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
- Files used: `yellow_tripdata_2024-01.parquet`, `yellow_tripdata_2024-02.parquet`, plus the official `taxi_zone_lookup.csv` for pickup borough and zone names.
- Raw rows: 5,972,150. After cleaning: **5,778,167 trips** over 60 days.

Cleaning rules: pickup time inside Jan 1 to Feb 29, 2024; total fare between $0 and $500; trip distance between 0 and 100 miles. These remove timestamp errors, refunds, and GPS outliers.

## Methods

- **Python (pandas, NumPy)** for cleaning, aggregation to hourly and daily demand, feature engineering, and modelling in `analysis.py`.
- **SQL** for KPI queries over the aggregated tables in `sql/queries.sql` (peak hours, weekday pattern, lag features, revenue per trip).
- **Forecast model:** ridge regression on daily trips with trend, day-of-week indicators, lag 7 and lag 14 demand, and a prior-week rolling average. Features only use data available one week ahead, so the forecast is usable for weekly supply planning.
- **Validation:** last 14 days held out as a test set. Compared against two baselines a planning team would realistically use: seasonal naive (same day last week) and a 7-day moving average.
- **Visuals:** matplotlib charts styled like a BI dashboard. In a work setting I would build the same views in Power BI or Tableau on top of the hourly table.

## Results

| Metric | Value |
|---|---|
| Trips analysed | 5,778,167 |
| Average daily trips | 96,303 |
| Average daily fare revenue | $2,624,623 |
| Average fare per trip | $27.25 |
| Peak hour | 18:00, averaging 7,073 trips |
| Peak vs quietest hour (04:00) | 13.7x |
| Busiest weekday | Thursday, averaging 109,908 trips |
| Manhattan pickup share | 90.1% |
| Top pickup zone | Midtown Center, 283,760 trips |

Forecast accuracy on the 14-day holdout:

| Model | MAE (trips/day) | RMSE | MAPE |
|---|---|---|---|
| Ridge regression | 8,558 | 11,444 | **8.58%** |
| Seasonal naive (same day last week) | 10,557 | 12,648 | 10.73% |
| 7-day moving average | 10,395 | 13,587 | 10.63% |

The ridge model cut forecast error by about 20% versus the seasonal naive baseline, using only calendar and lag features. Weather, events, and holidays are the obvious next features; the two largest misses in the holdout fall on days where demand moved sharply against the weekly pattern.

![Forecast](images/forecast_daily.png)
![Hourly profile](images/hourly_profile.png)
![Weekday and borough](images/weekday_borough.png)

## Business recommendations

1. **Position supply for the 15:00 to 19:00 build, not just the 18:00 peak.** Demand climbs steadily from mid-afternoon, so incentives and driver positioning that start at 15:00 capture the ramp instead of reacting to it.
2. **Plan weekly capacity around Thursday.** Thursday demand averages about 14% above the daily average, while Monday and Sunday are the softest days. Shift incentive budget from Monday to Thursday rather than spreading it evenly.
3. **Treat Manhattan as the core market, Queens as the growth test.** With 90.1% of pickups in Manhattan and 8.6% in Queens (largely airport demand), supply guarantees in Midtown protect the base, and Queens is where targeted incentives can be tested cheaply.
4. **Use the one-week-ahead forecast for incentive budgeting.** At 8.58% MAPE, the model is accurate enough to set weekly incentive pools by day, with a buffer for weather and event days.
5. **Do not over-supply overnight.** Demand at 04:00 is roughly one fourteenth of peak. Overnight coverage should be a thin guaranteed floor, not a scaled-down version of the evening plan.

## How to run

```bash
pip install -r requirements.txt
python analysis.py
```

The script downloads the two monthly parquet files and the zone lookup if they are not already in `data/`, then writes `results.json`, `data/hourly_demand.csv`, `data/daily_demand.csv`, and the charts in `images/`.

## Limitations

- Yellow taxi trips are a proxy for marketplace demand, not rideshare app demand. Patterns transfer; levels do not.
- Two winter months only. Seasonality across the full year, weather, and major events are not modelled yet.
- Fares reflect regulated taxi pricing, so revenue findings should not be read as surge pricing evidence.

## Next steps

- Add weather and holiday features and test gradient boosting against the ridge baseline.
- Forecast at zone and hour level for driver positioning, not just citywide daily totals.
- Publish the dashboard in Power BI with drill-down by borough and zone.
