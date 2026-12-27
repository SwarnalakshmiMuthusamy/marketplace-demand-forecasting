# Marketplace Demand Forecasting: NYC Taxi Trips

A personal portfolio project by Swarnalakshmi Muthusamy. I used public New York City yellow taxi trip data to study marketplace demand patterns and build demand forecasts, the same kind of analysis a rideshare or delivery marketplace uses for supply planning, incentive timing, and capacity decisions.

![Dashboard](images/dashboard.png)

## Problem

Marketplaces lose money in two directions: too little supply at peak times means missed trips and long waits, and too much supply in quiet hours means idle drivers and wasted incentives. This project asks four questions:

1. When does demand actually peak, by hour and by weekday?
2. Where is demand concentrated geographically?
3. How accurately can daily demand be forecast one week ahead, and does adding weather and holidays help?
4. Which zone-hours should supply be positioned in first?

## Data

- **Trips:** NYC Taxi and Limousine Commission (TLC) trip record data, yellow taxi, January and February 2024. Dataset page: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
- Files used: `yellow_tripdata_2024-01.parquet`, `yellow_tripdata_2024-02.parquet`, plus the official `taxi_zone_lookup.csv` for pickup borough and zone names.
- Raw rows: 5,972,150. After cleaning: **5,778,167 trips** over 60 days.
- **Weather:** NYC daily weather from the Open-Meteo archive API (mean/max/min temperature, precipitation, snowfall, max wind speed), cached in `data/weather_daily.csv`.
- **Holidays:** US federal holidays in the window flagged as a feature: Jan 1 (New Year's Day), Jan 15 (MLK Day), Feb 19 (Presidents Day).

Cleaning rules: pickup time inside Jan 1 to Feb 29, 2024; total fare between $0 and $500; trip distance between 0 and 100 miles. These remove timestamp errors, refunds, and GPS outliers.

## Methods

- **Python (pandas, NumPy, scikit-learn)** for cleaning, aggregation, feature engineering, and modelling in `analysis.py`.
- **SQL** for KPI queries over the aggregated tables in `sql/queries.sql` (peak hours, weekday pattern, lag features, revenue per trip).
- **Daily models compared:** gradient boosting (`HistGradientBoostingRegressor`), ridge regression, seasonal naive (same day last week), and a 7-day moving average. Ridge and gradient boosting use trend, day-of-week, lag 7 / lag 14 demand, prior-week rolling average, weekend and holiday flags, and the six weather variables. Lag features only use data available one week ahead, so the forecast is usable for weekly supply planning.
- **Validation:** two ways, because one holdout can flatter a model. (1) A 14-day holdout (last 14 usable days). (2) A rolling-origin backtest: 4 folds, each testing one week with the model retrained only on data before that week.
- **Feature importance:** permutation importance for gradient boosting, scored on the holdout (30 repeats).
- **Zone x hour model:** a second gradient boosting model on a panel of the top 10 pickup zones x 24 hours x 60 days (zero-filled), with hour, day-of-week, weekend/holiday, weather, and lag 7 / lag 14 / rolling features per zone-hour. Evaluated on the same last-14-days holdout against a lag-7 seasonal naive baseline, overall and for peak hours (15:00-20:59).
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

### Daily forecast accuracy

14-day holdout:

| Model | MAE (trips/day) | RMSE | MAPE | WAPE |
|---|---|---|---|---|
| **Gradient boosting (weather + holidays)** | **7,067** | **9,975** | **7.12%** | **7.03%** |
| Ridge (weather + holidays) | 10,419 | 12,009 | 10.78% | 10.37% |
| Seasonal naive (same day last week) | 10,557 | 12,648 | 10.73% | 10.50% |
| 7-day moving average | 10,395 | 13,587 | 10.63% | 10.34% |

Rolling-origin backtest (average of 4 one-week folds, Feb 2-29):

| Model | Avg MAE (trips/day) | Avg MAPE | Avg WAPE |
|---|---|---|---|
| **Gradient boosting** | **8,157** | **8.67%** | **8.14%** |
| Ridge | 8,557 | 8.73% | 8.60% |
| Seasonal naive | 8,412 | 8.98% | 8.43% |
| 7-day moving average | 10,860 | 11.38% | 10.82% |

Honest read: gradient boosting is best on both validations, but the backtest margin over ridge and seasonal naive is small (8.67% vs 8.73% / 8.98% MAPE), and no model wins every fold. The previous ridge-only version scored 8.58% MAPE on the holdout without weather; adding weather and holiday features to ridge made its holdout worse (10.78%), which is what overfitting looks like with only 46 usable training days and more features. Gradient boosting handled the extra features better. Weather inputs here are observed actuals, so these numbers assume a perfect weather forecast (see Limitations).

![Model comparison](images/model_comparison.png)
![Forecast](images/forecast_daily.png)

### What drives the forecast

Permutation importance (increase in holdout MAE when the feature is shuffled): lag 7 demand dominates (+6,229 trips/day), then lag 14 (+1,279), snowfall (+844), max wind (+514), and min temperature (+310). Same-day-last-week demand is still the strongest signal; weather is a real but secondary correction, with snow the most useful weather variable.

![Feature importance](images/feature_importance.png)

### Zone x hour forecast

Top 10 zones: Midtown Center, Upper East Side South, Upper East Side North, JFK Airport, Midtown East, Times Sq/Theatre District, Penn Station/Madison Sq West, Lincoln Square East, Upper West Side South, LaGuardia Airport.

Holdout accuracy (3,360 zone-hour cells):

| Model | MAE (trips/zone-hour) | MAPE | WAPE |
|---|---|---|---|
| **Gradient boosting** | **30** | **32.66%** | **18.60%** |
| Seasonal naive (lag 7) | 33 | 34.25% | 20.99% |
| Gradient boosting, peak hours 15:00-20:59 only | 44 | 17.21% | 16.62% |

MAPE looks high because overnight zone-hours have tiny counts, where a few trips is a large percentage; WAPE (total absolute error over total trips) is the fairer summary, and peak-hour accuracy is where supply decisions actually happen. Full holdout predictions are in `data/zone_hour_forecast.csv`.

Highest predicted zone-hours (average over the holdout, from `data/zone_hour_supply.csv`):

| Zone | Hour | Avg predicted trips | Avg actual trips |
|---|---|---|---|
| Midtown Center | 17:00 | 455.7 | 445.2 |
| Midtown Center | 18:00 | 454.4 | 455.5 |
| Midtown Center | 16:00 | 390.7 | 385.6 |
| Upper East Side South | 18:00 | 380.4 | 365.3 |
| Midtown Center | 19:00 | 376.2 | 385.9 |

![Zone hour heatmap](images/zone_hour_heatmap.png)
![Hourly profile](images/hourly_profile.png)
![Weekday and borough](images/weekday_borough.png)

## Business recommendations

1. **Position supply for the 15:00 to 19:00 build, not just the 18:00 peak.** Demand climbs steadily from mid-afternoon, so incentives and driver positioning that start at 15:00 capture the ramp instead of reacting to it.
2. **Plan weekly capacity around Thursday.** Thursday demand averages about 14% above the daily average, while Monday and Sunday are the softest days. Shift incentive budget from Monday to Thursday rather than spreading it evenly.
3. **Treat Manhattan as the core market, Queens as the growth test.** With 90.1% of pickups in Manhattan and 8.6% in Queens (largely airport demand), supply guarantees in Midtown protect the base, and Queens is where targeted incentives can be tested cheaply.
4. **Use the one-week-ahead forecast for incentive budgeting.** At 8.67% backtest MAPE, the gradient boosting model is accurate enough to set weekly incentive pools by day, with a buffer for weather and event days. Snow is the weather variable worth watching.
5. **Staff zone-hours, not just citywide totals.** Midtown Center 16:00-19:00 and Upper East Side South/North evenings are the highest predicted cells; airport zones (JFK, LaGuardia) peak on a different, flatter schedule and need separate coverage rules.
6. **Do not over-supply overnight.** Demand at 04:00 is roughly one fourteenth of peak. Overnight coverage should be a thin guaranteed floor, not a scaled-down version of the evening plan.

## How to run

```bash
pip install -r requirements.txt
python analysis.py
```

The script downloads the two monthly parquet files, the zone lookup, and NYC daily weather from Open-Meteo if they are not already in `data/`, then writes `results.json`, the CSVs in `data/` (hourly/daily demand, weather, zone-hour forecast and supply table), and the charts in `images/`.

## Limitations

- Yellow taxi trips are a proxy for marketplace demand, not rideshare app demand. Patterns transfer; levels do not.
- Two winter months only (60 days, 46 usable after lags). Seasonality across the full year and major events are not modelled, and the small sample is why ridge overfit when weather features were added.
- Weather features are observed actuals, not forecasts. A production version would feed in forecast weather, so real accuracy would be a little worse than reported here.
- Only three holidays fall in the window, so the holiday effect is weakly identified.
- Fares reflect regulated taxi pricing, so revenue findings should not be read as surge pricing evidence.

## Next steps

- Extend to a full year of data so seasonality, more holidays, and events can be modelled, and tune gradient boosting with time-series cross-validation.
- Use forecast (not actual) weather to measure true one-week-ahead accuracy.
- Publish the dashboard in Power BI with drill-down by borough and zone.
