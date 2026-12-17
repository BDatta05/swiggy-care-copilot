# Data audit

Raw shape: 4080 rows, 21 columns. Fully duplicated rows: 80.

## Columns
| column | dtype | missing |
|---|---|---|
| order_id | str | 0 |
| customer_id | str | 0 |
| order_date | str | 0 |
| order_hour | int64 | 0 |
| city | str | 0 |
| city_tier | str | 0 |
| cuisine_category | str | 0 |
| membership_level | str | 0 |
| payment_mode | str | 0 |
| weather | str | 0 |
| items_count | int64 | 0 |
| order_value_inr | int64 | 0 |
| delivery_distance_km | float64 | 0 |
| promised_eta_min | int64 | 0 |
| actual_delivery_min | int64 | 0 |
| restaurant_rating | float64 | 169 |
| customer_age | float64 | 195 |
| customer_tenure_days | int64 | 0 |
| orders_last_90d | int64 | 0 |
| avg_order_value_inr | int64 | 0 |
| refund_requested | int64 | 0 |

## Numeric summary
| statistic | order_hour | items_count | order_value_inr | delivery_distance_km | promised_eta_min | actual_delivery_min | restaurant_rating | customer_age | customer_tenure_days | orders_last_90d | avg_order_value_inr | refund_requested |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| count | 4080.0 | 4080.0 | 4080.0 | 4080.0 | 4080.0 | 4080.0 | 3911.0 | 3885.0 | 4080.0 | 4080.0 | 4080.0 | 4080.0 |
| mean | 17.283 | 3.589 | 397.344 | 4.132 | 36.512 | 50.958 | 4.084 | 40.798 | 557.574 | 10.913 | 370.72 | 0.107 |
| std | 3.78 | 1.584 | 370.4 | 2.369 | 9.917 | 18.84 | 0.492 | 13.889 | 293.422 | 5.775 | 184.174 | 0.309 |
| min | 10.0 | 1.0 | 95.0 | 0.4 | 15.0 | 13.0 | 2.5 | 18.0 | 3.0 | 1.0 | 156.0 | 0.0 |
| 25% | 14.0 | 2.0 | 244.75 | 2.4 | 29.0 | 39.0 | 3.7 | 28.0 | 417.75 | 5.0 | 262.0 | 0.0 |
| 50% | 18.0 | 3.0 | 312.0 | 3.7 | 35.0 | 49.0 | 4.1 | 41.0 | 588.0 | 13.0 | 298.5 | 0.0 |
| 75% | 20.0 | 5.0 | 430.0 | 5.4 | 42.0 | 59.0 | 4.4 | 53.0 | 755.0 | 15.0 | 355.0 | 0.0 |
| max | 23.0 | 9.0 | 8874.0 | 14.0 | 80.0 | 290.0 | 5.0 | 65.0 | 1309.0 | 22.0 | 963.0 | 1.0 |

## Cleaning choices
- I removed exact duplicate rows so that no order is counted twice. This leaves 4000 orders.
- I changed `order_date` from text into a real date (format `%d-%m-%Y`), so that month and weekday can be taken from it.
- I filled missing restaurant ratings with the median (4.1), the middle value, because a few very low or high ratings do not pull it much.
- I filled missing customer ages with the median (41.0) because it is a realistic middle age that extreme values do not pull, unlike the mean.
- I marked 410 orders as high value (outside -31.0 to 705.0 INR) but did not delete them, because large orders are real orders and can also be refunded.

## Feature choices
- `distance_band` edges (km): 0, 2, 4, 6, 9, infinity (right edge included).
- `membership_level_code` maps Basic=0, Silver=1, Gold=2. Alphabetical encoding would give Basic=0, Gold=1, Silver=2, which puts Gold below Silver. A model would then read a false order into the column.
- Features are not scaled here. The modelling scaler is fitted on the training part only (Part B), so test-set statistics do not leak into training.
- Known simplification: the cleaning and segmentation statistics in Parts A and B are computed on all rows.
