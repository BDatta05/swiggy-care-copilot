"""Part E: the care agent. Perceive, Reason, Act, Observe, with tools and memory."""
import re
from src import tools
from src.llm import build_prompt, min_score, mock_llm
from src.memory import Memory
from src.text import classify_ticket

ID_LIKE = re.compile(r"\bORD\d+\b", re.I)
LATE_WORDS = re.compile(r"\b(late|delay\w*|compensat\w*|wait\w*)\b", re.I)
FACT_QUESTION = re.compile(r"\b(remind me|my name|which order)\b", re.I)
RECALL_QUESTION = re.compile(r"\b(earlier|did i ask|i asked|did i say)\b", re.I)


def run_agent(message, session=None):
    session = session if session is not None else Memory()
    trace, called = [], []

    def step(thought, action, action_input, observation):
        trace.append({"thought": thought, "action": action, "action_input": action_input, "observation": observation})

    def finish(answer, **extra):
        session.add_turn("user", msg)
        session.add_turn("AI", answer)
        return {"answer": answer, "trace": trace, "tools_called": called, "category": category,
                "order_id": order_id, "recalled": recalled, "memory": stats, **extra}

    msg = (message or "").strip()
    category, order_id, recalled = "none", None, []
    stats = session.buffer_stats()
    if not msg:
        step("The message is empty, so there is nothing to act on.", "refuse", {}, "empty message")
        return finish("Sorry, your message was empty. Please tell me how I can help with your order.")

    # Perceive
    ids = ID_LIKE.findall(msg)
    valid = [i.upper() for i in ids if re.fullmatch(r"ORD\d{6}", i.upper())]
    invalid = [i for i in ids if i.upper() not in valid]
    try:
        category, confidence = classify_ticket(msg)
    except Exception:
        category, confidence = "unknown", 0.0
    step("Read the message, find any order ID and classify the ticket.", "perceive", {"text": msg},
         {"order_ids": ids, "category": category, "confidence": round(confidence, 3)})
    session.update_facts(msg)
    # Questions about the conversation itself are not recalled as content
    recalled = [r for r in session.recall(msg, k=6)
                if not (FACT_QUESTION.search(r["text"]) or RECALL_QUESTION.search(r["text"]))][:2]
    stats = session.buffer_stats()
    facts = session.facts

    # Reason (rule table in docs/agent_report.md)
    if invalid and not valid:
        step(f"{invalid[0]} is not a well-formed order ID, so I must not call any tool.", "refuse", {"order_id": invalid[0]}, "malformed order ID")
        return finish(f"Sorry, {invalid[0]} is not a valid order ID. Order IDs are ORD followed by six digits, for example ORD000266. Could you check and send it again?")

    order_id = valid[0] if valid else None
    if order_id is None and LATE_WORDS.search(msg) and facts.get("last_order_id"):
        order_id = facts["last_order_id"]
    chunks, thought_prefix = [], ""

    if order_id is None and FACT_QUESTION.search(msg):
        name, order = facts.get("name"), facts.get("last_order_id")
        parts = [f"your name is {name}" if name else "I do not know your name yet",
                 f"the order you mentioned is {order}" if order else "you have not mentioned an order yet"]
        text = "From my notes, " + " and ".join(parts) + "."
        step("The customer asks about what they told me, so I use the key facts.", "key_facts", {}, dict(facts))
        chunks = [{"chunk_id": "MEMORY", "text": text}]
        used = "key facts"
    elif order_id is None and RECALL_QUESTION.search(msg) and recalled:
        best = recalled[0]
        step("The customer asks what they said earlier, so I use vector memory.", "recall", {"query": msg}, recalled)
        chunks = [{"chunk_id": "MEMORY", "text": f"Earlier, on turn {best['turn']}, you asked: \"{best['text']}\" (similarity {best['score']:.2f})."}]
        used = "vector memory"
    elif order_id is not None:
        source = "the message" if valid else "the remembered order"
        step(f"An order ID was given in {source}, so I look the order up first.", "get_order_details", {"order_id": order_id}, None)
        order = tools.get_order_details(order_id)
        called.append("get_order_details")
        trace[-1]["observation"] = order
        if "error" in order:
            return finish(f"Sorry, I could not find {order_id} in our records. Please check the order ID and try again.")
        step("The order exists, so I apply policy P01 to its delay.", "check_delay_compensation", {"order_id": order_id}, None)
        comp = tools.check_delay_compensation(order_id)
        called.append("check_delay_compensation")
        trace[-1]["observation"] = comp
        text = (f"Order {order_id} was promised in {order['promised_eta_min']} minutes and delivered in "
                f"{order['actual_delivery_min']} minutes, a delay of {comp['delay_min']} minutes. ")
        text += (f"Under policy {comp['policy_id']} you receive INR {comp['compensation_inr']} wallet credit."
                 if comp["compensation_inr"] else f"Under policy {comp['policy_id']} no compensation applies, since it needs a delay of 30 minutes or more.")
        risk_chunk = []
        if re.search(r"\b(refund|risk)\b", msg, re.I):
            step("The customer asks about a refund, so I also check the refund risk.", "predict_refund_risk", {"order_id": order_id}, None)
            risk = tools.predict_refund_risk(order_id)
            called.append("predict_refund_risk")
            trace[-1]["observation"] = risk
            risk_chunk = [{"chunk_id": "RISK", "text": f"Internal note, not for the customer: refund risk {risk['risk_probability']} ({'high' if risk['high_risk'] else 'normal'})."}]
        chunks = [{"chunk_id": comp["policy_id"], "text": text}] + risk_chunk
        used = "order tools"
    elif session.facts.get("name") and not msg.endswith("?") and re.search(r"\b(I am|My name is|from)\b", msg):
        step("The customer is introducing themselves, so I greet them and note the facts.", "greet", {}, dict(facts))
        city = facts.get("city")
        chunks = [{"chunk_id": "MEMORY", "text": f"Nice to meet you, {facts['name']}." + (f" I have noted that you are from {city}." if city else "") + " How can I help with your order?"}]
        used = "key facts"
    else:
        step(f"No order is involved (category {category}), so I search the policy handbook.", "search_policy", {"query": msg}, None)
        found = tools.search_policy(msg)
        called.append("search_policy")
        trace[-1]["observation"] = [{"chunk_id": r["chunk_id"], "score": round(r["score"], 4)} for r in found["results"]]
        if found["results"][0]["score"] >= min_score():
            chunks = [{"chunk_id": r["chunk_id"], "text": r["text"]} for r in found["results"]]
        used = "policy retrieval"

    # Observe: feed everything to the mock LLM through the prompt builder
    history = [f"[FACTS] {facts}"] + session.history_for_prompt() + [f"[RECALLED turn {r['turn']}] {r['text']}" for r in recalled]
    answer = mock_llm(build_prompt(msg, chunks, history))
    step("Combine the observations into an answer using only the first context chunk.", "answer", {"chunks": [c["chunk_id"] for c in chunks]}, answer)
    return finish(answer, supplied_by=used)
