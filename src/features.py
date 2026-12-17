"""Part A: feature engineering. Run from the repo root: python -m src.features"""
import numpy as np
import pandas as pd

BAND_EDGES = [0, 2, 4, 6, 9, np.inf]
BAND_LABELS = ["0-2km", "2-4km", "4-6km", "6-9km", "9km+"]
MEMBERSHIP = {"Basic": 0, "Silver": 1, "Gold": 2}
# Fixed lists, so that a single order gets the same columns as the full table.
NOMINAL = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def build_features(df):
    out = df.copy()
    out["order_date"] = pd.to_datetime(out["order_date"])
    out["order_month"] = out["order_date"].dt.month
    out["order_dayofweek"] = out["order_date"].dt.day_of_week
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)
    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]
    out["distance_band"] = pd.cut(out["delivery_distance_km"], bins=BAND_EDGES,
                                  labels=BAND_LABELS, include_lowest=True)
    out["membership_level_code"] = out["membership_level"].map(MEMBERSHIP)
    for col, values in NOMINAL.items():
        for value in values:
            out[f"{col}_{value}"] = (out[col] == value).astype(int)
    return out


if __name__ == "__main__":
    feats = build_features(pd.read_csv("data/processed/orders_clean.csv"))
    feats.to_csv("data/processed/orders_features.csv", index=False)
    print("features", feats.shape, "unbanded", int(feats["distance_band"].isna().sum()))
