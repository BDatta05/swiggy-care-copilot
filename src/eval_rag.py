"""Part D: evaluate retrieval and write docs/rag_report.md. Run: python -m src.eval_rag"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from src.data import md_table
from src.llm import CONFIG_PATH, REFUSAL, answer
from src.rag import (build_store, cosine_sim, fixed_chunks, keyword_retrieve, read_policies,
                     retrieve, save_store, section_chunks)

# question, correct policy, vocabulary gap between question and policy
QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01", "'reached after an hour, the wait' vs '60 minutes after the promised ETA'"),
    ("How long until the money is back in my bank account after cancelling?", "P02", "'money back in my bank' vs 'refunds to the original payment method'"),
    ("They forgot to include my raita", "P03", "'forgot to include my raita' vs 'missing item'"),
    ("The biryani was stone cold and soggy when it arrived", "P04", "'biryani, soggy' vs 'food quality complaint'"),
    ("Amount debited from my UPI but the order did not go through", "P05", "'debited, did not go through' vs 'deducted, not confirmed'"),
    ("Can I pay by cash for a 3000 rupee order?", "P06", "'cash, 3000 rupee' vs 'Cash on Delivery, up to 2000 INR'"),
    ("I changed my mind right after placing the order, any charge?", "P07", "'changed my mind, charge' vs 'cancellation, fee'"),
    ("Can I use two coupons together?", "P08", "'two coupons together' vs 'one promo code'"),
    ("I got a new SIM and need to update my registered number", "P09", "'new SIM, update' vs 'mobile number change'"),
    ("The app freezes whenever I open the cart", "P10", "'freezes, cart' vs 'freezing'"),
    ("Do Gold members pay delivery fee on small orders?", "P11", "'pay delivery fee' vs 'free delivery'"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12", "'nobody solved, three days' vs 'unresolved for 48 hours, escalated'"),
]
OUT_OF_SCOPE = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
                "How do I invest in mutual funds?"]


def main():
    text = read_policies()
    sections, fixed = section_chunks(text), fixed_chunks(text)
    assert len(sections) == 12
    section_store, fixed_store = build_store(sections), build_store(fixed)
    save_store(section_store)
    out = ["# Retrieval (RAG) report"]
    add = out.append

    add(f"## 1. Chunking\n\nSection chunker: {len(sections)} chunks. Fixed-size chunker (200 characters): {len(fixed)} chunks.\n\n"
        "Three fixed-size chunks that cut a word in half:")
    cut = lambda i: 0 < i < len(text) and text[i - 1].isalnum() and text[i].isalnum()
    broken = [c for c in fixed if cut(c["start"]) or cut(c["end"])][:3]
    add("\n\n".join(f"- `{c['chunk_id']}`: \"{' '.join(c['text'].split())}\"" for c in broken))
    add("A cut separates a condition from its result, such as a delay limit from the credit amount. "
        "The half chunk can then be incomplete or misleading, and may mix two different policies.")

    rng = np.random.default_rng(42)
    vectors = np.array([c["vector"] for c in section_store + fixed_store])
    diffs = []
    for _ in range(20):
        i, j = rng.choice(len(vectors), 2, replace=False)
        diffs.append(abs(cosine_sim(vectors[i], vectors[j]) - cosine_similarity(vectors[[i]], vectors[[j]])[0, 0]))
    assert max(diffs) < 1e-6
    add(f"## 2. Embeddings and similarity\n\nBoth matrices have {vectors.shape[1]} columns. Over 20 vector pairs, the largest "
        f"difference between cosine_sim and scikit-learn was {max(diffs):.2e}. The section store is in "
        "data/processed/policy_store.json.")

    spans = {s["chunk_id"]: (s["start"], s["end"]) for s in sections}
    fixed_spans = {c["chunk_id"]: (c["start"], c["end"]) for c in fixed}

    def correct(chunk_id, pid, is_fixed):
        if not is_fixed:
            return chunk_id == pid
        a, b = fixed_spans[chunk_id]
        c, d = spans[pid]
        return a < d and c < b

    methods = [("semantic, section", lambda q: retrieve(q, 3, section_store), False),
               ("semantic, fixed", lambda q: retrieve(q, 3, fixed_store), True),
               ("keyword, section", lambda q: keyword_retrieve(q, sections), False),
               ("keyword, fixed", lambda q: keyword_retrieve(q, fixed), True)]
    hits = {m: [0, 0] for m, _, _ in methods}
    rows, notes = [], []
    for n, (q, pid, gap) in enumerate(QUESTIONS, 1):
        row, first, ok = {"#": n, "correct": pid}, {}, {}
        for name, fn, is_fixed in methods:
            res = fn(q)
            ok[name] = correct(res[0]["chunk_id"], pid, is_fixed)
            hits[name][0] += ok[name]
            hits[name][1] += any(correct(r["chunk_id"], pid, is_fixed) for r in res)
            first[name] = res[0]["chunk_id"]
            row[name] = f"{res[0]['chunk_id']} ({'hit' if ok[name] else 'miss'})"
        rows.append(row)
        if ok["semantic, section"] and not ok["keyword, section"]:
            notes.append(f"- Q{n}: keyword failed, semantic succeeded. Vocabulary gap: {gap}.")
        if not ok["semantic, section"]:
            notes.append(f"- Q{n}: semantic (section) returned {first['semantic, section']}. Likely reason: its wording "
                         f"is close in meaning to the question, while the right policy differs ({gap}).")
        if not ok["semantic, fixed"]:
            notes.append(f"- Q{n}: semantic (fixed) returned {first['semantic, fixed']}. Likely reason: fixed-size cuts "
                         "split the policy, so no single piece carries its full meaning.")

    why = {1: "the question's 'after an hour' matches the food quality rule 'within 1 hour of delivery', and it mentions food, not lateness.",
           12: "the question describes an unsolved issue without the words 'escalate' or 'unresolved', so it looks like a problem report such as a missing item."}
    for i, note in enumerate(notes):
        number = int(note[3:].split(":")[0])
        if number in why and ": semantic (" in note:
            notes[i] = note.split(" Likely reason:")[0] + " Likely reason: " + why[number]
    add("## 3. Retrieval evaluation\n\n" + md_table(pd.DataFrame(
        [[m, f"{a}/12 ({100 * a / 12:.1f}%)", f"{b}/12 ({100 * b / 12:.1f}%)"] for m, (a, b) in hits.items()],
        columns=["method", "hit@1", "hit@3"])))
    add("Top-1 result of each method:\n\n" + md_table(pd.DataFrame(rows)))
    add("\n".join(notes))

    queries = [(q, pid) for q, pid, _ in QUESTIONS] + [(q, "none") for q in OUT_OF_SCOPE]
    scores = [retrieve(q, 1, section_store)[0] for q, _ in queries]
    highest_out = max(s["score"] for s in scores[12:])
    above = [s["score"] for s in scores[:12] if s["score"] > highest_out]
    threshold = round((highest_out + min(above)) / 2 if above else highest_out + 0.01, 4)
    Path(CONFIG_PATH).write_text(json.dumps({"MIN_SCORE": threshold}))
    answers = [answer(q) for q, _ in queries]
    good = sum(a.endswith(f"[{pid}]") for a, (_, pid) in zip(answers[:12], queries[:12]))
    wrongly = sum(a == REFUSAL for a in answers[:12])
    refused = sum(a == REFUSAL for a in answers[12:])
    add("## 4. Initial retrieval and threshold-based refusal check\n\n" + md_table(pd.DataFrame(
        [[q, pid, s["chunk_id"], round(s["score"], 4), a] for (q, pid), s, a in zip(queries, scores, answers)],
        columns=["question", "expected", "top-1", "score", "answer"])))
    add(f"MIN_SCORE = {threshold}. Evidence: the highest top-1 score of an out-of-scope question was {highest_out:.4f}, "
        + (f"and the lowest in-scope score above it was {min(above):.4f}, so I took the midpoint. " if above else "and no in-scope score was higher. ")
        + f"{good} of 12 in-scope answers cite the correct policy, {wrongly} of 12 are wrongly refused, and {refused} of 3 "
        "out-of-scope questions are refused. Limitation: the threshold was chosen on these same 15 questions.")
    add("""## 5. RAG versus fine-tuning
The care handbook changes often, for example the 30-minute and 60-minute delay limits.
With retrieval, I edit the handbook and rebuild the store in seconds.
A fine-tuned model would need new training data and retraining after each change.
It could also keep repeating an old limit, or mix old and new rules.
Retrieval shows which policy an answer came from, so a care agent can check it.
It can also refuse when no policy is close enough to the question.
A trained model is better for predicting refund risk (Part B).
That task learns patterns across delay, rating and order history, which no policy text contains.""")
    report_path = Path("docs/rag_report.md")
    generated_report = "\n\n".join(out).rstrip() + "\n"
    appendix_heading = "## 6. Query expansion and policy-scope improvements"

    # Preserve the manually documented implementation and evaluation sections.
    if report_path.exists():
        existing_report = report_path.read_text(encoding="utf-8")
        if appendix_heading in existing_report:
            appendix = existing_report[existing_report.index(appendix_heading):].strip()
            generated_report = generated_report.rstrip() + "\n\n" + appendix + "\n"

    report_path.write_text(generated_report, encoding="utf-8")
    print("\n\n".join(out[-6:]))


if __name__ == "__main__":
    main()
