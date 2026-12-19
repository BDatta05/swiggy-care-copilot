# Model registry

| file | training data | model type | key hyperparameters | test ROC AUC | test F1 (0.5) | date |
|---|---|---|---|---|---|---|
| model_v1.pkl | data/processed/orders_model.csv | logistic regression (untuned) | library defaults (see src/train.py) | 0.7908 | 0.3429 | 2026-12-19 |
| model_v2.pkl | data/processed/orders_model.csv | tuned XGBoost | {'subsample': 0.7, 'n_estimators': 300, 'min_child_weight': 1, 'max_depth': 2, 'learning_rate': 0.03} | 0.7885 | 0.3429 | 2026-12-19 |
