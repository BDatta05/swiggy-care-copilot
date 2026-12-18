# API log

## 1. Starting the server

Command (run from the repository root):

```
uvicorn app:app --host 127.0.0.1 --port 8000
```

GET /health returned HTTP 200: `{"status": "ok", "model_version": "v2"}` in 1.4 ms.

## 2. Requests and responses


### POST /predict-risk: valid: a very late order (ORD000266)

Request:
```json
{
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "order_id": "ORD000266",
  "customer_id": "C0861"
}
```
Response (HTTP 200, 25.7 ms):
```json
{"risk_probability": 0.8531, "risk_threshold": 0.2, "is_high_risk": true}
```


### POST /predict-risk: valid: an on-time order (ORD000002)

Request:
```json
{
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city": "Hyderabad",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Rain",
  "items_count": 6,
  "order_value_inr": 688,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811,
  "order_id": "ORD000002",
  "customer_id": "C0973"
}
```
Response (HTTP 200, 14.6 ms):
```json
{"risk_probability": 0.0941, "risk_threshold": 0.2, "is_high_risk": false}
```


### POST /predict-risk: invalid: negative items_count and unknown city

Request:
```json
{
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Atlantis",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": -2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "order_id": "ORD000266",
  "customer_id": "C0861"
}
```
Response (HTTP 422, 1.3 ms):
```json
{"detail": [{"type": "literal_error", "loc": ["body", "city"], "msg": "Input should be 'Bengaluru', 'Mumbai', 'Delhi', 'Hyderabad', 'Pune', 'Chennai', 'Jaipur', 'Lucknow', 'Indore' or 'Coimbatore'", "input": "Atlantis", "ctx": {"expected": "'Bengaluru', 'Mumbai', 'Delhi', 'Hyderabad', 'Pune', 'Chennai', 'Jaipur', 'Lucknow', 'Indore' or 'Coimbatore'"}}, {"type": "greater_than_equal", "loc": ["body", "items_count"], "msg": "Input should be greater than or equal to 1", "input": -2, "ctx": {"ge": 1}}]}
```


### POST /triage: valid: late delivery text

Request:
```json
{
  "text": "my order has not arrived and it is late"
}
```
Response (HTTP 200, 22.0 ms):
```json
{"category": "late_delivery", "confidence": 0.9558}
```


### POST /triage: valid: payment text

Request:
```json
{
  "text": "money got debited but the order was not confirmed"
}
```
Response (HTTP 200, 34.6 ms):
```json
{"category": "payment_failure", "confidence": 0.9622}
```


### POST /triage: invalid: blank text

Request:
```json
{
  "text": "   "
}
```
Response (HTTP 422, 2.0 ms):
```json
{"detail": [{"type": "value_error", "loc": ["body", "text"], "msg": "Value error, text must not be empty", "input": "   ", "ctx": {"error": {}}}]}
```


### POST /ask: valid: first message of a session

Request:
```json
{
  "message": "Hi, I am Aarav from Pune. My order ORD000266 was very late.",
  "session_id": "demo-1"
}
```
Response (HTTP 200, 45.1 ms):
```json
{"answer": "Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01 you receive INR 100 wallet credit. [P01]", "trace": [{"thought": "Read the message, find any order ID and classify the ticket.", "action": "perceive", "action_input": {"text": "Hi, I am Aarav from Pune. My order ORD000266 was very late."}, "observation": {"order_ids": ["ORD000266"], "category": "late_delivery", "confidence": 0.799}}, {"thought": "An order ID was given in the message, so I look the order up first.", "action": "get_order_details", "action_input": {"order_id": "ORD000266"}, "observation": {"order_id": "ORD000266", "city": "Bengaluru", "payment_mode": "UPI", "promised_eta_min": 30, "actual_delivery_min": 134, "delay_min": 104, "order_value_inr": 406, "membership_level": "Gold"}}, {"thought": "The order exists, so I apply policy P01 to its delay.", "action": "check_delay_compensation", "action_input": {"order_id": "ORD000266"}, "observation": {"order_id": "ORD000266", "delay_min": 104, "compensation_inr": 100, "policy_id": "P01"}}, {"thought": "Combine the observations into an answer using only the first context chunk.", "action": "answer", "action_input": {"chunks": ["P01"]}, "observation": "Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01 you receive INR 100 wallet credit. [P01]"}], "session_id": "demo-1"}
```


### POST /ask: valid: follow-up in the same session

Request:
```json
{
  "message": "What is the refund timeline for UPI?",
  "session_id": "demo-1"
}
```
Response (HTTP 200, 50.6 ms):
```json
{"answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]", "trace": [{"thought": "Read the message, find any order ID and classify the ticket.", "action": "perceive", "action_input": {"text": "What is the refund timeline for UPI?"}, "observation": {"order_ids": [], "category": "refund_status", "confidence": 0.927}}, {"thought": "No order is involved (category refund_status), so I search the policy handbook.", "action": "search_policy", "action_input": {"query": "What is the refund timeline for UPI?"}, "observation": [{"chunk_id": "P02", "score": 0.5942}, {"chunk_id": "P12", "score": 0.3937}, {"chunk_id": "P05", "score": 0.3555}]}, {"thought": "Combine the observations into an answer using only the first context chunk.", "action": "answer", "action_input": {"chunks": ["P02", "P12", "P05"]}, "observation": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]"}], "session_id": "demo-1"}
```


### POST /ask: invalid: empty message

Request:
```json
{
  "message": "",
  "session_id": "demo-1"
}
```
Response (HTTP 422, 1.3 ms):
```json
{"detail": [{"type": "string_too_short", "loc": ["body", "message"], "msg": "String should have at least 1 character", "input": "", "ctx": {"min_length": 1}}]}
```


### Timing summary

| endpoint | case | HTTP status | time ms |
|---|---|---|---|
| POST /predict-risk | valid: a very late order (ORD000266) | 200 | 25.7 |
| POST /predict-risk | valid: an on-time order (ORD000002) | 200 | 14.6 |
| POST /predict-risk | invalid: negative items_count and unknown city | 422 | 1.3 |
| POST /triage | valid: late delivery text | 200 | 22.0 |
| POST /triage | valid: payment text | 200 | 34.6 |
| POST /triage | invalid: blank text | 422 | 2.0 |
| POST /ask | valid: first message of a session | 200 | 45.1 |
| POST /ask | valid: follow-up in the same session | 200 | 50.6 |
| POST /ask | invalid: empty message | 422 | 1.3 |

## 3. Batch versus real-time prediction

| mode | orders | total ms | ms per order |
|---|---|---|---|
| predict_one (average of 100 calls) | 100 | 14.53 | 14.53 |
| predict_batch (one call, whole file) | 4000 | 53.2 | 0.013 |

Per order, batch is about 1093 times cheaper than one-by-one calls here.

Use real-time prediction (predict_one, the /predict-risk endpoint) for a live chat message or a new order, where one answer is needed immediately.
Use batch prediction (predict_batch) for a nightly list of orders to check proactively, where thousands are scored together before the shift starts.
Batch builds the features once for the whole table, so its cost per order is far lower.
Real-time pays the set-up cost on every call, but the customer is waiting, so a delay of tens of milliseconds is fine.
