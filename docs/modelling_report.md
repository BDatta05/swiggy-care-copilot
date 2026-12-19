# Modelling report

## 1. Customer segments (1048 customers)
| K | inertia | silhouette |
|---|---|---|
| 2 | 1473.6 | 0.5337 |
| 3 | 465.9 | 0.7 |
| 4 | 362.4 | 0.5825 |
| 5 | 305.2 | 0.5777 |
| 6 | 260.4 | 0.4919 |

I chose K=3. It has the highest silhouette score (0.7), meaning the groups are the best separated. Inertia always falls as K grows, so I looked for where the fall slows down, and the gain after K=3 is small compared with the gain up to it.

| segment | name | customers | orders_last_90d | avg_order_value_inr | customer_tenure_days | refund rate % |
|---|---|---|---|---|---|---|
| 0 | New occasional users | 366 | 2.2 | 325.9 | 61.0 | 11.41 |
| 1 | Loyal regulars | 412 | 14.0 | 278.6 | 704.6 | 9.9 |
| 2 | Premium spenders | 270 | 5.1 | 740.0 | 511.0 | 12.78 |

Segments are built only from order frequency, basket value and tenure, never from refunds, so the refund-rate differences are a result. The "Premium spenders" segment has the highest refund rate (12.78%) and the "Loyal regulars" segment the lowest (9.9%).

## 2. Train/test split (80/20, stratified, random_state=42)

| part | no refund | refund |
|---|---|---|
| train | 2858 | 342 |
| test | 715 | 85 |

## 3. Baselines

Always predicting "no refund" gives test accuracy 0.8938.

Accuracy is a poor measure here because only about 11% of orders end in a refund request. A model that never finds a single one still looks highly accurate, so precision, recall, F1 and ROC AUC are reported.

Logistic regression confusion matrix (threshold 0.5):

|  | predicted no | predicted yes |
|---|---|---|
| actual no refund | 713 | 2 |
| actual refund | 67 | 18 |

## 4. Ensembles and cross-validation (metrics at threshold 0.5)

| model | precision | recall | F1 | ROC AUC | CV AUC mean | CV AUC std |
|---|---|---|---|---|---|---|
| logistic regression | 0.9 | 0.2118 | 0.3429 | 0.7908 | 0.764 | 0.0242 |
| random forest | 0.9444 | 0.2 | 0.3301 | 0.7413 | 0.7395 | 0.0225 |
| XGBoost | 0.6296 | 0.2 | 0.3036 | 0.6929 | 0.7167 | 0.0309 |

- logistic regression: training AUC 0.7867, CV AUC 0.7640, gap 0.0226, so little sign of overfitting.
- random forest: training AUC 1.0000, CV AUC 0.7395, gap 0.2605, so strong overfitting.
- XGBoost: training AUC 1.0000, CV AUC 0.7167, gap 0.2833, so strong overfitting.

Before tuning, logistic regression has the best cross-validated AUC (0.764). random forest and XGBoost fit the training data almost perfectly but score much lower on unseen folds, so extra complexity alone did not help.

random forest confusion matrix (untuned):

|  | predicted no | predicted yes |
|---|---|---|
| actual no refund | 714 | 1 |
| actual refund | 69 | 16 |

XGBoost confusion matrix (untuned):

|  | predicted no | predicted yes |
|---|---|---|
| actual no refund | 705 | 10 |
| actual refund | 68 | 17 |

## 5. Tuning

Scoring metric: average precision (area under the precision-recall curve). It focuses on the rare refund class and does not depend on one threshold, which is chosen later from costs.

The grid evaluates 9 combinations. The randomized search evaluates 20 of 576 possible ones.

| model | best_params_ | CV average precision | precision | recall | F1 | ROC AUC |
|---|---|---|---|---|---|---|
| tuned random forest | {'max_depth': 8, 'min_samples_leaf': 20} | 0.4003 | 1.0 | 0.1765 | 0.3 | 0.7776 |
| tuned XGBoost | {'subsample': 0.7, 'n_estimators': 300, 'min_child_weight': 1, 'max_depth': 2, 'learning_rate': 0.03} | 0.4117 | 0.9 | 0.2118 | 0.3429 | 0.7885 |

tuned random forest confusion matrix:

|  | predicted no | predicted yes |
|---|---|---|
| actual no refund | 715 | 0 |
| actual refund | 70 | 15 |

tuned XGBoost confusion matrix:

|  | predicted no | predicted yes |
|---|---|---|
| actual no refund | 713 | 2 |
| actual refund | 67 | 18 |

Champion (chosen by cross-validated score, not test score): **tuned XGBoost**. For reference, untuned logistic regression has CV average precision 0.4104.

Tuning moved the random forest's cross-validated average precision from 0.3864 to 0.4003 and XGBoost's from 0.3303 to 0.4117. The gain shows how much of the untuned gap was overfitting that restricting tree depth and leaf size can reduce.

## 6. Decision threshold (FP = INR 15, FN = INR 120)

| threshold | TN | FP | FN | TP | precision | recall | F1 | cost INR |
|---|---|---|---|---|---|---|---|---|
| 0.2 | 646 | 69 | 47 | 38 | 0.3551 | 0.4471 | 0.3958 | 6675 |
| 0.3 | 694 | 21 | 57 | 28 | 0.5714 | 0.3294 | 0.4179 | 7155 |
| 0.4 | 708 | 7 | 63 | 22 | 0.7586 | 0.2588 | 0.386 | 7665 |
| 0.5 | 713 | 2 | 67 | 18 | 0.9 | 0.2118 | 0.3429 | 8070 |

Cheapest threshold: 0.2, recorded as RISK_THRESHOLD. Limitation: this was chosen on the test set, so the cost shown is likely optimistic for new data.

Raising the threshold from 0.2 to 0.5 cuts false alarms from 69 to 2, but missed refunds rise from 47 to 67 and recall falls from 0.4471 to 0.2118. A missed refund costs INR 120 against INR 15 for a false alarm, 8 times as much, so catching more refunds pays for the extra checks. The cheapest threshold is the lowest one tested, so an even lower threshold might cost less still.

## 7. Regularization (liblinear solver, C=0.1 for both)

| penalty | coefficients exactly zero |
|---|---|
| L2 | 0 |
| L1 | 23 |

Features removed by L1: order_value_inr, delivery_distance_km, promised_eta_min, customer_age, customer_tenure_days, order_month, order_dayofweek, is_weekend, delay_ratio, value_per_item, membership_level_code, city_tier_Metro, city_tier_Tier-2, cuisine_category_North Indian, cuisine_category_South Indian, payment_mode_Card, payment_mode_Cash on Delivery, payment_mode_Wallet, weather_Clear, weather_Rain, segment_0, segment_1, segment_2.

L1 keeps 12 features: order_hour, items_count, actual_delivery_min, restaurant_rating, orders_last_90d, avg_order_value_inr, delay_min, cuisine_category_Biryani, cuisine_category_Chinese, cuisine_category_Desserts, cuisine_category_Fast Food, payment_mode_UPI. These are the inputs a sparse model relies on, while L2 keeps every feature with a smaller weight.

## 8. Random forest importance

Out-of-bag score (accuracy): 0.9041

| feature | impurity importance | permutation importance (test AUC drop) |
|---|---|---|
| delay_min | 0.2756 | 0.0349 |
| delay_ratio | 0.1876 | 0.038 |
| actual_delivery_min | 0.1691 | 0.0106 |
| restaurant_rating | 0.0558 | 0.0238 |
| delivery_distance_km | 0.0304 | -0.0022 |
| value_per_item | 0.0302 | -0.0021 |
| order_hour | 0.029 | -0.0022 |
| order_value_inr | 0.0279 | -0.0002 |
| promised_eta_min | 0.0278 | -0.0037 |
| avg_order_value_inr | 0.0272 | -0.0035 |

The top features make business sense where they measure lateness (delay) and restaurant rating, since late food from a weaker restaurant is more likely to be refunded. High impurity ranks for columns with many distinct values do not prove they matter.

Features with no real signal (permutation importance below 0.002): delivery_distance_km, value_per_item, order_hour, order_value_inr, promised_eta_min, avg_order_value_inr.

## 9. Fairness at threshold 0.2

| group | test orders | positives | share predicted risky | recall | precision |
|---|---|---|---|---|---|
| Metro | 634 | 67 | 0.1199 | 0.4478 | 0.3947 |
| Tier-2 | 166 | 18 | 0.1867 | 0.4444 | 0.2581 |

- share predicted risky: absolute gap 0.0668, acceptable (my limit is 0.10).
- recall: absolute gap 0.0034, acceptable (my limit is 0.10).
- precision: absolute gap 0.1366, not acceptable (my limit is 0.10).

Mitigation for an unacceptable gap: collect more Tier-2 orders and then, using validation data, set a separate threshold per city tier. These gaps are indicative only, because Tier-2 has very few positive test orders.

## 9b. Additional fairness checks (same model and threshold)

**payment_mode**

| group | test orders | positives | share predicted risky | recall | precision |
|---|---|---|---|---|---|
| Card | 137 | 11 | 0.146 | 0.4545 | 0.25 |
| Cash on Delivery | 154 | 16 | 0.1623 | 0.6875 | 0.44 |
| UPI | 423 | 49 | 0.1182 | 0.3469 | 0.34 |
| Wallet | 86 | 9 | 0.1395 | 0.5556 | 0.4167 |

**membership_level**

| group | test orders | positives | share predicted risky | recall | precision |
|---|---|---|---|---|---|
| Basic | 133 | 15 | 0.1429 | 0.4 | 0.3158 |
| Gold | 446 | 43 | 0.1031 | 0.4186 | 0.3913 |
| Silver | 221 | 27 | 0.19 | 0.5185 | 0.3333 |

**age_band**

| group | test orders | positives | share predicted risky | recall | precision |
|---|---|---|---|---|---|
| 18-30 | 199 | 24 | 0.1457 | 0.5 | 0.4138 |
| 31-45 | 268 | 32 | 0.1381 | 0.5 | 0.4324 |
| 46+ | 333 | 29 | 0.1231 | 0.3448 | 0.2439 |

Gap = highest group value minus lowest group value.

- payment_mode: gap in share predicted risky 0.0441, recall 0.3406, precision 0.1900. Not acceptable for: recall, precision.
- membership_level: gap in share predicted risky 0.0869, recall 0.1185, precision 0.0755. Not acceptable for: recall.
- age_band: gap in share predicted risky 0.0226, recall 0.1552, precision 0.1885. Not acceptable for: recall, precision.

These gaps are indicative only: several groups have fewer than 20 positive test orders, so one order moves recall by several points. Mitigation I would try first: collect more orders for the small groups, then check the gaps again with cross-validation. If they persist, I would compare per-group thresholds on validation data, or reweight the training rows, before changing the model. The dataset has no gender, religion or similar columns, so only these four groups could be checked.
