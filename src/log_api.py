"""Part F: start the API locally, send real requests, time them, write docs/api_log.md.
Run: python -m src.log_api"""
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
import pandas as pd
from src.data import md_table
from src.predict import predict_batch, predict_one

START = "uvicorn app:app --host 127.0.0.1 --port 8000"
BASE = "http://127.0.0.1:8000"


def call(base, method, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            status, body = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, body = e.code, e.read()
    ms = (time.perf_counter() - start) * 1000
    return status, json.loads(body), ms


def run_requests(base):
    orders = pd.read_csv("data/processed/orders_clean.csv").set_index("order_id")
    fields = [c for c in orders.columns if c not in ("refund_requested", "is_high_value_order")]

    def order_json(oid):
        row = orders.loc[oid, [c for c in fields if c != "customer_id"]].to_dict()
        row.update(order_id=oid, customer_id=orders.loc[oid, "customer_id"])
        return json.loads(json.dumps(row, default=lambda o: o.item() if hasattr(o, "item") else str(o)))

    bad = order_json("ORD000266")
    bad.update(items_count=-2, city="Atlantis")
    cases = [
        ("POST", "/predict-risk", "valid: a very late order (ORD000266)", order_json("ORD000266")),
        ("POST", "/predict-risk", "valid: an on-time order (ORD000002)", order_json("ORD000002")),
        ("POST", "/predict-risk", "invalid: negative items_count and unknown city", bad),
        ("POST", "/triage", "valid: late delivery text", {"text": "my order has not arrived and it is late"}),
        ("POST", "/triage", "valid: payment text", {"text": "money got debited but the order was not confirmed"}),
        ("POST", "/triage", "invalid: blank text", {"text": "   "}),
        ("POST", "/ask", "valid: first message of a session", {"message": "Hi, I am Aarav from Pune. My order ORD000266 was very late.", "session_id": "demo-1"}),
        ("POST", "/ask", "valid: follow-up in the same session", {"message": "What is the refund timeline for UPI?", "session_id": "demo-1"}),
        ("POST", "/ask", "invalid: empty message", {"message": "", "session_id": "demo-1"}),
    ]
    out = ["## 2. Requests and responses\n"]
    summary = []
    for method, path, label, payload in cases:
        status, body, ms = call(base, method, path, payload)
        short = json.dumps(body)[:1500] + (" ..." if len(json.dumps(body)) > 1500 else "")
        out.append(f"### {method} {path}: {label}\n\nRequest:\n```json\n{json.dumps(payload, indent=2)}\n```\n"
                   f"Response (HTTP {status}, {ms:.1f} ms):\n```json\n{short}\n```\n")
        summary.append([f"{method} {path}", label, status, round(ms, 1)])
    return out, summary


def timing():
    orders = pd.read_csv("data/processed/orders_clean.csv")
    sample = orders.sample(100, random_state=42).drop(columns=["refund_requested"])
    predict_one(sample.iloc[0].to_dict())  # warm-up, not timed
    start = time.perf_counter()
    for _, row in sample.iterrows():
        predict_one(row.to_dict())
    one_ms = (time.perf_counter() - start) * 1000 / len(sample)
    start = time.perf_counter()
    probs = predict_batch("data/processed/orders_clean.csv", "data/processed/risk_scores.csv")
    batch_s = time.perf_counter() - start
    return one_ms, batch_s, len(probs)


def main():
    server = subprocess.Popen([sys.executable, "-m", *START.split()], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                call(BASE, "GET", "/health")
                break
            except Exception:
                time.sleep(1)
        status, health, ms = call(BASE, "GET", "/health")
        requests_md, summary = run_requests(BASE)
    finally:
        server.terminate()
    one_ms, batch_s, n = timing()
    batch_ms = batch_s * 1000 / n
    text = ["# API log", f"## 1. Starting the server\n\nCommand (run from the repository root):\n\n```\n{START}\n```\n\n"
            f"GET /health returned HTTP {status}: `{json.dumps(health)}` in {ms:.1f} ms."]
    text += requests_md
    text.append("### Timing summary\n\n" + md_table(pd.DataFrame(summary, columns=["endpoint", "case", "HTTP status", "time ms"])))
    text.append("## 3. Batch versus real-time prediction\n\n" + md_table(pd.DataFrame(
        [["predict_one (average of 100 calls)", 100, round(one_ms, 2), round(one_ms, 2)],
         ["predict_batch (one call, whole file)", n, round(batch_s * 1000, 1), round(batch_ms, 3)]],
        columns=["mode", "orders", "total ms", "ms per order"])))
    text.append(f"Per order, batch is about {one_ms / batch_ms:.0f} times cheaper than one-by-one calls here.\n\n"
                "Use real-time prediction (predict_one, the /predict-risk endpoint) for a live chat message or a new order, where one answer is needed immediately.\n"
                "Use batch prediction (predict_batch) for a nightly list of orders to check proactively, where thousands are scored together before the shift starts.\n"
                "Batch builds the features once for the whole table, so its cost per order is far lower.\n"
                "Real-time pays the set-up cost on every call, but the customer is waiting, so a delay of tens of milliseconds is fine.")
    Path("docs/api_log.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")
    print(f"predict_one {one_ms:.2f} ms/order, batch {batch_s:.2f} s for {n} orders")


if __name__ == "__main__":
    main()
