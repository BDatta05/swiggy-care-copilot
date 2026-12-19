# EDA findings

Computed on the 4,000 unique orders after cleaning (missing ratings are median-filled).

## (a) Five-number summaries
| column | min | Q1 | median | Q3 | max |
|---|---|---|---|---|---|
| order_value_inr | 95.0 | 245.0 | 311.0 | 429.0 | 8874.0 |
| delivery_distance_km | 0.4 | 2.4 | 3.7 | 5.4 | 14.0 |
| actual_delivery_min | 13.0 | 39.0 | 49.0 | 59.0 | 290.0 |
| restaurant_rating | 2.5 | 3.8 | 4.1 | 4.4 | 5.0 |

The most skewed column is `order_value_inr` (skewness 12.59), because a small number of extreme values stretch one tail far from the median. Order value has a median of 311 INR but a maximum of 8874 INR, about 29 times the median.

## (b) Outliers by the 1.5 x IQR rule
| column | lower fence | upper fence | outliers |
|---|---|---|---|
| order_value_inr | -31.0 | 705.0 | 410 |
| delivery_distance_km | -2.1 | 9.9 | 105 |
| actual_delivery_min | 9.0 | 89.0 | 105 |
| restaurant_rating | 2.9 | 5.3 | 23 |

`order_value_inr` has the most outliers (410, 10.2 percent of orders). Only 8 of the 410 flagged order values are above 4,500 INR (the injected extremes); the rest are ordinary large baskets, which is why the rule flags far more than the injected values.

## (c) Correlation with refund_requested
| column | correlation |
|---|---|
| actual_delivery_min | 0.3323 |
| restaurant_rating | -0.12 |
| order_hour | 0.0784 |
| items_count | 0.0503 |
| avg_order_value_inr | 0.0366 |
| orders_last_90d | -0.0364 |
| customer_tenure_days | -0.0175 |
| delivery_distance_km | 0.0161 |
| promised_eta_min | 0.0143 |
| customer_age | -0.0072 |
| order_value_inr | 0.0032 |

The strongest correlation with refund_requested is `actual_delivery_min` (0.3323), followed by `restaurant_rating` (-0.12). Every other column has an absolute correlation of 0.08 or less, so no single column predicts refunds on its own.

## (d) Refund rates
| city_tier | orders | refund rate % |
|---|---|---|
| Metro | 3183 | 10.05 |
| Tier-2 | 817 | 13.1 |

| payment_mode | orders | refund rate % |
|---|---|---|
| Card | 743 | 10.77 |
| Cash on Delivery | 694 | 12.1 |
| UPI | 2157 | 10.06 |
| Wallet | 406 | 11.33 |

| weather | orders | refund rate % |
|---|---|---|
| Clear | 3230 | 9.72 |
| Rain | 770 | 14.68 |

- city_tier: `Tier-2` has the highest refund rate (13.1%) and `Metro` the lowest (10.05%), a gap of 3.05 percentage points.
- payment_mode: `Cash on Delivery` has the highest refund rate (12.1%) and `UPI` the lowest (10.06%), a gap of 2.04 percentage points.
- weather: `Rain` has the highest refund rate (14.68%) and `Clear` the lowest (9.72%), a gap of 4.96 percentage points.
