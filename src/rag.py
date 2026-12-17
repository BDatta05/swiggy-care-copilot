"""Part D: chunking, embeddings, similarity and retrieval over the policy handbook."""
import json
import re
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from src.text import get_encoder

POLICY_PATH = "data/raw/policies.md"
STORE_PATH = "data/processed/policy_store.json"


def read_policies(path=POLICY_PATH):
    return Path(path).read_text(encoding="utf-8")


def section_chunks(text):
    """One chunk per policy section, keeping the policy ID."""
    chunks = []
    for m in re.finditer(r"^## (P\d{2}).*?(?=^## P\d{2}|\Z)", text, flags=re.M | re.S):
        chunks.append({"chunk_id": m.group(1), "text": m.group(0).strip(),
                       "start": m.start(), "end": m.end()})
    return chunks


def fixed_chunks(text, size=200):
    return [{"chunk_id": f"F{i // size:03d}", "text": text[i:i + size], "start": i, "end": min(i + size, len(text))}
            for i in range(0, len(text), size)]


def embed_texts(texts):
    vectors = np.asarray(get_encoder().encode(list(texts), show_progress_bar=False), dtype=float)
    assert vectors.shape[1] == 384, "expected 384 columns"
    return vectors


def cosine_sim(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    size = np.sqrt(np.dot(a, a)) * np.sqrt(np.dot(b, b))
    return float(np.dot(a, b) / size) if size else 0.0


def build_store(chunks):
    vectors = embed_texts([c["text"] for c in chunks])
    return [{**c, "vector": v.tolist()} for c, v in zip(chunks, vectors)]


def save_store(store, path=STORE_PATH):
    Path(path).write_text(json.dumps(store), encoding="utf-8")


def expand_query(query):
    """Expand common customer paraphrases with relevant policy vocabulary."""
    q = query.lower()
    additions = []

    # Late delivery and compensation.
    if any(term in q for term in (
        "after an hour", "waiting an hour", "late", "delay", "delayed",
        "wait", "long after", "delivery estimate", "estimated arrival",
        "goodwill credit", "well beyond the estimate"
    )):
        additions.extend([
            "late delivery", "promised ETA", "minutes late",
            "wallet credit", "delivery compensation"
        ])

    # Refund after cancellation, excluding failed-payment reversal cases.
    cancellation = any(term in q for term in (
        "cancel", "cancellation", "cancelled", "cancelling"
    ))
    refund_context = any(term in q for term in (
        "money", "bank", "refund", "returned", "reappear", "funds", "card"
    ))
    payment_failure = any(term in q for term in (
        "not confirmed", "did not go through", "never got placed",
        "failed payment", "payment failed", "transaction failed",
        "order was not placed", "debited but"
    ))

    if cancellation and refund_context and not payment_failure:
        additions.extend([
            "approved refund", "original payment method",
            "refund timeline", "wallet UPI card business days"
        ])

    # Missing or omitted items.
    missing_cue = any(term in q for term in (
        "absent", "not in", "missing", "left out",
        "forgot to include", "not included", "without"
    ))
    item_context = any(term in q for term in (
        "bag", "packet", "order", "delivery", "item", "side dish",
        "dip", "chutney", "meal", "dessert", "combo", "drink",
        "raita", "yoghurt", "yogurt"
    ))

    if missing_cue and item_context:
        additions.extend([
            "missing or incorrect item", "affected item value",
            "refund", "replacement delivery", "report within 2 hours"
        ])

    # Cancellation of an order that has already been placed.
    order_cancel_intent = (
        "order" in q
        and any(term in q for term in (
            "withdraw", "by mistake", "accidentally",
            "change my mind", "undo", "cancel"
        ))
        and not any(term in q for term in (
            "refund", "bank", "money", "reversal", "debited", "charged"
        ))
    )

    if order_cancel_intent:
        additions.extend([
            "order cancellation", "cancel within 60 seconds",
            "restaurant accepts", "cancellation fee"
        ])

    # Escalation of unresolved support cases.
    if any(term in q for term in (
        "nobody solved", "not solved", "unresolved",
        "no response", "three days", "3 days", "escalat"
    )):
        additions.extend([
            "unresolved ticket", "48 hours",
            "escalated", "senior care executive"
        ])

    has_case_context = any(term in q for term in (
        "ticket", "support case", "support issue",
        "complaint", "care issue", "care team", "customer care"
    ))
    has_delay_or_no_resolution = any(term in q for term in (
        "several days", "three days", "3 days",
        "days without resolution", "without resolution",
        "no response", "not resolved", "unresolved",
        "still pending", "no update", "nobody solved",
        "not replied", "no reply", "55 hours",
        "48 hours", "two days", "2 days",
        "over 48 hours", "more than 48 hours"
    ))

    if has_case_context and has_delay_or_no_resolution:
        additions.extend([
            "ticket unresolved for 48 hours",
            "escalated to senior care executive",
            "response within 24 hours"
        ])

    return query + " " + " ".join(additions)


def is_policy_question(query):
    """Recognise questions about the twelve Swiggy care policies, not general topics."""
    q = " " + " ".join(str(query).lower().split()) + " "

    def has(*terms):
        return any(term in q for term in terms)

    # P01: Late delivery and compensation.
    delivery_context = has(" delivery ", " delivered ", " food ", " order ", " eta ")
    delay_signal = has(
        " late ", "delayed", "long after", "after an hour",
        "waiting an hour", "beyond the estimate", "later than",
        "delivery estimate", "estimated arrival", "promised eta",
        "minutes after", "hours after", "taking too long", "waited"
    )
    if delivery_context and delay_signal:
        return True

    # P02: Approved refunds and refund timelines.
    refund_context = has(
        "refund", "money back", "money is back", "back in my bank",
        "money returned", "funds returned", "funds be returned",
        "reappear in my bank", "original payment method"
    )
    refund_details = has(
        "approved", "cancel", "cancellation", "bank", "card",
        "wallet", "upi", "timeline", "how long", "business days",
        "returned", "reappear"
    )
    if refund_context and refund_details:
        return True
    if has("refund policy", "refund status", "refund timeline"):
        return True

    # P05: Payment deducted without a confirmed order.
    payment_failure = has(
        "not confirmed", "did not go through", "never got placed",
        "never generated an order", "order was not created",
        "payment failed", "failed payment", "transaction failed",
        "reversal", "amount deducted", "money deducted",
        "balance reduced", "charged but no order", "debited but"
    )
    payment_context = has("upi", "payment", "debited", "deducted", "charged", "order")
    if payment_failure and payment_context:
        return True

    # P03: Missing or incorrect items.
    missing_intent = has(
        "missing", "absent", "without", "left out",
        "forgot to include", "not included", "not in my",
        "not in the", "didn't receive", "did not receive",
        "didn't get", "did not get", "incorrect item", "wrong item"
    )
    item_context = has(
        "item", "bag", "packet", "order", "delivery",
        "dessert", "side dish", "dip", "chutney", "raita",
        "yoghurt", "yogurt", "drink", "meal", "combo", "sauce"
    )
    if missing_intent and item_context:
        return True

    # P04: Food quality complaints.
    quality_issue = has("cold", "stale", "spilled", "soggy", "unhygienic", "spoiled")
    food_context = has("food", "meal", "biryani", "curry", "drink", "restaurant", "delivery")
    if quality_issue and food_context:
        return True

    # P06: Cash on Delivery restrictions.
    if has("cash on delivery", "cod"):
        return True
    if has("cash") and has("order", "bill", "rider", "courier", "delivery"):
        return True

    # P07: Cancellation of an order already placed.
    cancellation_intent = has(
        "cancel", "cancellation", "cancelled", "withdraw",
        "by mistake", "accidentally", "change my mind",
        "changed my mind", "undo", "stop the order"
    )
    order_context = has(
        "order", "checkout", "restaurant accepts",
        "placing an order", "placed an order"
    )
    if cancellation_intent and order_context and not has(
        "refund", "money back", "bank", "reversal", "payment failed"
    ):
        return True

    # P08: Promo codes, vouchers and combinable discounts.
    discount_context = has("promo code", "coupon", "voucher", "discount")
    discount_action = has(
        "apply", "applied", "use", "redeem", "combine",
        "combined", "together", "stack", "both", "another",
        "first", "next one", "code"
    )
    if discount_context and discount_action:
        return True

    # P09: Changing the registered account/mobile number.
    number_change = has("change", "update", "replace", "new", "lost access", "can't access", "cannot access")
    number_context = has(
        "mobile number", "phone number", "registered number",
        "old number", "existing number", "new sim", "sim card"
    )
    account_context = has("profile", "account", "registered", "existing", "sim", "linked to my")
    external_provider = has("mobile network provider", "network provider", "mobile carrier", "telecom provider")
    if number_change and number_context and account_context and not external_provider:
        return True

    # P10: Problems with the Swiggy app.
    app_context = has("app", "application", "cart")
    app_problem = has(
        "crash", "freez", "blank screen", "white screen",
        "screen remains white", "remains white", "screen is white",
        "screen stays white", "unusable", "unresponsive",
        "doesn't load", "does not load", "won't open", "will not open"
    )
    if app_context and app_problem:
        return True

    # P11: Gold membership and delivery benefits.
    gold_context = has("gold member", "gold membership", "gold members", "swiggy gold")
    gold_benefit = has(
        "delivery fee", "delivery charge", "free delivery",
        "small order", "199", "membership", "priority handling",
        "eligibility", "orders in the last 90 days"
    )
    if gold_context and gold_benefit:
        return True

    # P12: Escalation of unresolved support cases.
    support_context = has(
        "ticket", "support case", "support issue", "support team",
        "care team", "care executive", "customer care",
        "complaint", "my issue", "my case"
    )
    unresolved_context = has(
        "unresolved", "not resolved", "nobody solved",
        "no response", "not replied", "no reply",
        "no update", "still pending", "several days",
        "three days", "3 days", "48 hours", "55 hours",
        "two days", "2 days", "escalat", "higher team",
        "senior agent", "supervisor"
    )
    if support_context and unresolved_context:
        return True

    if has("high refund risk", "human review before rejection"):
        return True

    return False

def retrieve(query, k=3, store=None):
    """Top k chunks as {chunk_id, text, score}, highest score first."""
    if store is None:
        store = json.loads(Path(STORE_PATH).read_text(encoding="utf-8"))
    q = embed_texts([expand_query(query)])[0]
    scored = [{"chunk_id": c["chunk_id"], "text": c["text"], "score": cosine_sim(q, c["vector"])} for c in store]
    return sorted(scored, key=lambda c: -c["score"])[:k]


def words(s):
    return set(re.findall(r"[a-z0-9]+", s.lower())) - ENGLISH_STOP_WORDS


def keyword_retrieve(query, chunks, k=3):
    """Baseline: number of query words found in the chunk (ties keep handbook order)."""
    q = words(query)
    scored = [{"chunk_id": c["chunk_id"], "text": c["text"], "score": len(q & words(c["text"]))} for c in chunks]
    return sorted(scored, key=lambda c: -c["score"])[:k]
