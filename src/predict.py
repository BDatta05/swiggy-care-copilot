"""Parts B and F: load saved models and predict refund risk."""
from pathlib import Path
import joblib
import json
import pandas as pd
from src.features import build_features

# Threshold selected on validation data by src.train.
def risk_threshold(version="v2"):
    config = Path("models/risk_config.json")
    if config.exists():
        return float(json.loads(config.read_text(encoding="utf-8"))[version])
    # Backward-compatible fallback for older saved models.
    return 0.2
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


def load_model(version):
    return joblib.load(FILES[version])


def _prepare(orders):
    feats = build_features(orders)
    table = pd.read_csv("data/processed/customer_segments.csv")
    feats["segment"] = feats["customer_id"].map(dict(zip(table.customer_id, table.segment)))
    new = feats["segment"].isna()
    if new.any():  # unseen customer: assign with the saved segmenter
        seg = joblib.load("models/segmenter.pkl")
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
                        "is_risky": probs >= risk_threshold(version)})
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    return out
