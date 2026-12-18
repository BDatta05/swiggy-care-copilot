"""Part E: the four agent tools. Each returns a dictionary and never raises on bad input."""
import re
from functools import lru_cache
import pandas as pd
from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

ORDER_PATTERN = re.compile(r"ORD\d{6}")


@lru_cache(maxsize=1)
def _orders():
    return pd.read_csv("data/processed/orders_clean.csv").set_index("order_id")


def get_order_details(order_id):
    """Look an order up in orders_clean.csv. Returns its details, or {"error": ...}."""
    if not isinstance(order_id, str) or not ORDER_PATTERN.fullmatch(order_id):
        return {"error": f"Malformed order ID {order_id!r}: expected ORD followed by exactly six digits."}
    orders = _orders()
    if order_id not in orders.index:
        return {"error": f"Order {order_id} was not found."}
    r = orders.loc[order_id]
    return {"order_id": order_id, "city": r["city"], "payment_mode": r["payment_mode"],
            "promised_eta_min": int(r["promised_eta_min"]), "actual_delivery_min": int(r["actual_delivery_min"]),
            "delay_min": int(r["actual_delivery_min"] - r["promised_eta_min"]),
            "order_value_inr": int(r["order_value_inr"]), "membership_level": r["membership_level"]}


def check_delay_compensation(order_id):
    """Apply policy P01: delay >= 60 min gives INR 100, delay >= 30 min gives INR 50, otherwise INR 0."""
    order = get_order_details(order_id)
    if "error" in order:
        return order
    delay = order["delay_min"]
    amount = 100 if delay >= 60 else 50 if delay >= 30 else 0
    return {"order_id": order_id, "delay_min": delay, "compensation_inr": amount, "policy_id": "P01"}


def predict_refund_risk(order_id):
    """Refund-risk probability from models/model_v2.pkl and whether it reaches RISK_THRESHOLD."""
    order = get_order_details(order_id)
    if "error" in order:
        return order
    row = _orders().loc[order_id].drop("refund_requested").to_dict()
    row["order_id"] = order_id
    probability = predict_one(row, version="v2")
    return {"order_id": order_id, "risk_probability": round(probability, 4),
            "high_risk": probability >= RISK_THRESHOLD, "threshold": RISK_THRESHOLD}


def search_policy(query):
    """Top 3 policy chunks for the query, from the Part D retrieval."""
    if not isinstance(query, str) or not query.strip():
        return {"error": "Empty query."}
    return {"query": query, "results": retrieve(query, k=3)}
