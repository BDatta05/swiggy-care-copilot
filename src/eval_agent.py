"""Part E: run the scripted session and the scenarios, write docs/agent_report.md. Run: python -m src.eval_agent"""
from pathlib import Path
import pandas as pd
from src.agent import run_agent
from src.data import md_table
from src.memory import MAX_CONTEXT_TOKENS, Memory

TURNS = ["Hi, I am Aarav from Pune.", "My order ORD000266 was very late.", "Will I get any compensation for it?",
         "Also what is the refund timeline for UPI?", "Can I use two promo codes next time?",
         "How do I change my registered mobile number?", "Do Gold members get free delivery?",
         "The app freezes on the cart page.", "What is the cancellation fee after the restaurant accepts?",
         "Is Cash on Delivery allowed for a 2500 rupee order?",
         "Remind me which order I complained about and what is my name?",
         "What did I ask earlier about changing my number?"]
SCENARIOS = [("ORD000266 was delivered so late, what do I get?", (30, 134, 104, 100)),
             ("Order ORD000047 arrived late", (41, 99, 58, 50)),
             ("ORD000009 reached after a long wait", (37, 67, 30, 50)),
             ("ORD000001 was a bit late", (31, 60, 29, 0)),
             ("ORD000002 was fine, just checking the status", (29, 37, 8, 0)),
             ("ORD999999 never reached me", None), ("Where is ORD00026?", None),
             ("How long does a card refund take?", None)]
RULES = """| # | Condition (checked in this order) | Tools used | Result |
|---|---|---|---|
| 1 | Message empty or only spaces | none | polite refusal |
| 2 | Order-like ID that is not ORD + 6 digits (and no valid ID) | none | polite refusal |
| 3 | Valid order ID in the message, or a remembered ID when the message is about lateness, delay, waiting or compensation | get_order_details, then check_delay_compensation (whatever the ticket class) | delay and P01 compensation |
| 3a | Order not found | get_order_details only | polite refusal |
| 3b | Rule 3 and the message mentions a refund or risk | also predict_refund_risk | risk score goes in the trace and prompt as an internal note, never in the customer answer |
| 4 | Asks about name or remembered order ("remind me", "my name", "which order") | none (key facts) | answer tagged [MEMORY] |
| 5 | Asks what was said before ("earlier", "did I ask") | none (vector memory recall) | answer tagged [MEMORY] with turn number |
| 6 | Introduces themselves, no question | none | greeting tagged [MEMORY] |
| 7 | Anything else (a policy question) | search_policy | answer from the top policy, or refusal below MIN_SCORE |

Recalled turns exclude earlier questions about the conversation itself. Rules 4 to 6 apply only when the message has no valid order ID. The ticket class is recorded in the trace and in the Thought. It never blocks an order lookup, and rule 7 is the default path when no order is involved."""


def main():
    out = ["# Agent report", "## 1. Rule table\n\n" + RULES]

    demos = [("Malformed order ID", "Where is ORD00026?"), ("Empty message", "   "), ("Unknown order ID", "ORD999999 never reached me")]
    rows = []
    for label, msg in demos:
        r = run_agent(msg, Memory())
        rows.append([label, repr(msg), ", ".join(r["tools_called"]) or "none", r["answer"]])
    out.append("## 2. Validation behaviour\n\n" + md_table(pd.DataFrame(rows, columns=["case", "message", "tools called", "answer"])))

    session, rows, notes = Memory(), [], []
    for n, msg in enumerate(TURNS, 1):
        r = run_agent(msg, session)
        m = r["memory"]
        assert m["buffer_tokens"] <= MAX_CONTEXT_TOKENS
        rec = "; ".join(f"turn {x['turn']} ({x['score']:.2f})" for x in r["recalled"]) or "-"
        rows.append([n, msg, r["answer"], ", ".join(r["tools_called"]) or "none", m["buffer_tokens"],
                     "yes" if m["dropped"] else "no", rec, r.get("supplied_by", "-")])
    t = {n: row for n, row in enumerate(rows, 1)}
    assert "104" in t[3][2] and "100" in t[3][2] and "ORD000266" in t[3][2], "turn 3"
    assert "ORD000266" in t[11][2] and "Aarav" in t[11][2] and t[11][5] == "yes", "turn 11"
    assert "turn 6" in t[12][2], "turn 12"
    out.append("## 3. Scripted 12-turn session\n\nBuffer limit: 150 approximated tokens (words). \"Tokens\" is the size of the buffer view used for that turn, before the turn itself is added.\n\n"
               + md_table(pd.DataFrame(rows, columns=["turn", "user", "answer", "tools called", "buffer tokens", "older turns dropped", "recalled turns (similarity)", "supplied by"])))
    out.append("Turn 3 was answered from the remembered order (key facts), turn 11 from the key facts after older turns left the buffer view, "
               "and turn 12 from vector memory, which recalled turn 6.")

    rows = []
    for n, (msg, exp) in enumerate(SCENARIOS, 1):
        r = run_agent(msg, Memory())
        called = ", ".join(r["tools_called"]) or "none"
        obs = {s["action"]: s["observation"] for s in r["trace"]}
        comp = obs.get("check_delay_compensation")
        if exp:
            ok = comp and comp["delay_min"] == exp[2] and comp["compensation_inr"] == exp[3]
            detail = f"delay {comp['delay_min']}, INR {comp['compensation_inr']}, {comp['policy_id']}" if comp else r["answer"]
            expected = f"promised {exp[0]}, actual {exp[1]}: delay {exp[2]}, INR {exp[3]}"
        elif n == 6:
            ok, detail, expected = r["tools_called"] == ["get_order_details"] and "could not find" in r["answer"], r["answer"], "only get_order_details, then refusal"
        elif n == 7:
            ok, detail, expected = not r["tools_called"], r["answer"], "no tool called"
        else:
            ok, detail, expected = r["answer"].endswith("[P02]"), r["answer"], "search_policy, P02 cited"
        rows.append([n, msg, called, detail, expected, "yes" if ok else "NO"])
    out.append("## 4. Scenarios\n\n" + md_table(pd.DataFrame(rows, columns=["#", "message", "tools called", "result", "expected", "match"])))
    out.append("""## 5. Single agent or several
I built one agent because every task here is short and the steps depend on each other: classify, look up, compute, answer.
One agent sees the whole conversation, so memory is shared and nothing has to be handed over.
The tools are small functions, so the "specialists" would be single function calls anyway.
Splitting would add hand-offs that can fail and make the trace harder to read.
I would split it when the work grows into different domains, such as payments, delivery and account security.
Each would then have its own tools, rules and access rights.
A router agent would pass the customer ID, order ID, ticket class and a short summary to the right specialist.
The specialist would return a result and its sources, and the router would write the final answer.""")
    Path("docs/agent_report.md").write_text("\n\n".join(out) + "\n", encoding="utf-8")
    print(md_table(pd.DataFrame(rows, columns=["#", "message", "tools called", "result", "expected", "match"])))


if __name__ == "__main__":
    main()
