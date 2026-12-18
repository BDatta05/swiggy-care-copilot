"""Part E: conversation buffer, key facts and vector memory."""
import re
from src.rag import cosine_sim, embed_texts

MAX_CONTEXT_TOKENS = 150


def tokens(text):
    """Approximate token count: whitespace-separated words."""
    return len(str(text).split())


class Memory:
    def __init__(self):
        self.buffer = []      # every turn: {"role": "user" or "AI", "text": ...}
        self.facts = {}       # name, city, last_order_id
        self.vectors = []     # (turn number, text, vector) for user turns
        self.turns = 0        # number of user turns so far

    def update_facts(self, text):
        name = re.search(r"(?:\bI am|\bMy name is)\s+([A-Z][a-zA-Z]+)", text)
        city = re.search(r"\bfrom\s+([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)?)", text)
        order = re.findall(r"\bORD\d{6}\b", text.upper())
        if name:
            self.facts["name"] = name.group(1)
        if city:
            self.facts["city"] = city.group(1)
        if order:
            self.facts["last_order_id"] = order[-1]

    def add_turn(self, role, text):
        self.buffer.append({"role": role, "text": text})
        if role == "user":
            self.turns += 1
            self.vectors.append((self.turns, text, embed_texts([text])[0]))

    def recall(self, query, k=2):
        """The k most similar past user turns: [{"turn", "text", "score"}]."""
        if not self.vectors:
            return []
        q = embed_texts([query])[0]
        scored = [{"turn": t, "text": x, "score": round(cosine_sim(q, v), 4)} for t, x, v in self.vectors]
        return sorted(scored, key=lambda r: -r["score"])[:k]

    def history_for_prompt(self):
        """Most recent turns that fit in MAX_CONTEXT_TOKENS. Older turns stay in vector memory and key facts."""
        view, used = [], 0
        for turn in reversed(self.buffer):
            if used + tokens(turn["text"]) > MAX_CONTEXT_TOKENS:
                break
            view.insert(0, turn)
            used += tokens(turn["text"])
        return view

    def buffer_stats(self):
        view = self.history_for_prompt()
        return {"buffer_tokens": sum(tokens(t["text"]) for t in view), "turns_in_view": len(view),
                "turns_in_buffer": len(self.buffer), "dropped": len(view) < len(self.buffer)}
