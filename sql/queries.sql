-- Marketplace demand KPIs (run against hourly/daily tables built by analysis.py)

-- Peak demand hours: where supply should be positioned first
SELECT hour, ROUND(AVG(trips)) AS avg_trips, ROUND(AVG(revenue)) AS avg_revenue
FROM hourly
GROUP BY hour
ORDER BY avg_trips DESC
LIMIT 5;

-- Weekday pattern for weekly capacity planning
SELECT dow, ROUND(AVG(trips)) AS avg_daily_trips
FROM hourly
GROUP BY dow
ORDER BY avg_daily_trips DESC;

-- Daily demand with 7-day lag (seasonal baseline input)
SELECT date, trips,
       LAG(trips, 7) OVER (ORDER BY date) AS trips_same_day_last_week,
       ROUND(AVG(trips) OVER (ORDER BY date ROWS BETWEEN 13 PRECEDING AND 7 PRECEDING)) AS prior_week_avg
FROM daily
ORDER BY date;

-- Revenue quality check: fare per trip by day
SELECT date, trips, ROUND(revenue / trips, 2) AS revenue_per_trip
FROM daily
ORDER BY revenue_per_trip DESC
LIMIT 10;
