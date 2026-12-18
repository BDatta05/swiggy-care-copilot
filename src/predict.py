"""Parts B and F: load saved models and predict refund risk."""
from functools import lru_cache
from pathlib import Path
import joblib
import pandas as pd
from src.features import build_features

# Cheapest threshold in the cost table of docs/modelling_report.md
RISK_THRESHOLD = 0.2
FILES = {"v1": "models/model_v1.pkl", "v2": "models/model_v2.pkl"}
SEGMENTS = [0, 1, 2]
DROP = ["order_id", "customer_id", "order_date", "city", "city_tier", "cuisine_category",
        "membership_level", "payment_mode", "weather", "distance_band",
        "refund_requested", "is_high_value_order", "segment"]


def model_matrix(df):
    """Numeric model inputs from a feature table that has a segment column."""
    X = df.drop(columns=[c for c in DROP if c in df.columns])
    for s in SEGMENTS:
        X[f"segment_{s}"] = (df["segment"] == s).astype(int)
    return X


@lru_cache(maxsize=None)
def load_model(version):
    return joblib.load(FILES[version])


@lru_cache(maxsize=1)
def _segment_lookup():
    table = pd.read_csv("data/processed/customer_segments.csv")
    return dict(zip(table.customer_id, table.segment))


@lru_cache(maxsize=1)
def _segmenter():
    return joblib.load("models/segmenter.pkl")


def _prepare(orders):
    feats = build_features(orders)
    feats["segment"] = feats["customer_id"].map(_segment_lookup())
    new = feats["segment"].isna()
    if new.any():  # unseen customer: assign with the saved segmenter
        seg = _segmenter()
        cols = list(seg["scaler"].feature_names_in_)
        feats.loc[new, "segment"] = seg["kmeans"].predict(seg["scaler"].transform(feats.loc[new, cols]))
    return model_matrix(feats)


def predict_one(order_dict, version="v2"):
    X = _prepare(pd.DataFrame([order_dict]))
    return float(load_model(version).predict_proba(X)[0, 1])


def predict_batch(input_csv, output_csv, version="v2"):
    orders = pd.read_csv(input_csv)
    probs = load_model(version).predict_proba(_prepare(orders))[:, 1]
    out = pd.DataFrame({"order_id": orders["order_id"], "risk_probability": probs,
                        "is_risky": probs >= RISK_THRESHOLD})
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    return out
