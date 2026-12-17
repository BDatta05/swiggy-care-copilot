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
    """Add policy vocabulary for common customer paraphrases before semantic search."""
    q = query.lower()
    additions = []
    if any(term in q for term in ("after an hour", "waiting an hour", "late", "delay", "delayed", "wait")):
        additions.extend(["late delivery", "promised ETA", "minutes late", "wallet credit", "delivery compensation"])
    if any(term in q for term in ("nobody solved", "not solved", "unresolved", "no response", "three days", "3 days", "escalat")):
        additions.extend(["unresolved ticket", "48 hours", "escalated", "senior care executive"])
    return query + " " + " ".join(additions)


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
