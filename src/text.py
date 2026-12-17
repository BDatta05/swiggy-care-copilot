"""Part C: ticket cleaning, TF-IDF by hand, embeddings and routing."""
import json
import math
import re
from collections import Counter
from functools import lru_cache
import joblib
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Keep negation words because they change the meaning of customer complaints.
NEGATION_WORDS = {
    "no", "nor", "not", "never", "without",
    "neither", "nobody", "nothing", "nowhere", "none"
}
STOP_WORDS = ENGLISH_STOP_WORDS.difference(NEGATION_WORDS)

MODEL_NAME = "all-MiniLM-L6-v2"
STEMMER = PorterStemmer()


def clean_text(s):
    """Lowercase, expand common negations, remove noise and return words."""
    s = str(s).lower()

    # Preserve the meaning of common contractions before removing punctuation.
    s = re.sub(r"\bcan't\b", "can not", s)
    s = re.sub(r"\bwon't\b", "will not", s)
    s = re.sub(r"\bshan't\b", "shall not", s)
    s = re.sub(r"\bain't\b", "is not", s)
    s = re.sub(r"n't\b", " not", s)

    s = re.sub(r"(https?://|www\.)\S+", " ", s)
    s = re.sub(r"@\w+", " ", s)
    s = re.sub(r"\border\s*#\s*ord\d+", " ", s)
    s = re.sub(r"#\w+", " ", s)
    s = re.sub(r"\bord\d+\b", " ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    return s.split()


def preprocess(s):
    """Clean text, preserve negations, remove other stop words and stem."""
    return [STEMMER.stem(w) for w in clean_text(s) if w not in STOP_WORDS]


def tfidf_manual(corpus, doc_index, term):
    """tf = count / terms in document; idf = ln(documents / documents containing term)."""
    docs = [preprocess(d) for d in corpus]
    stems = preprocess(term)
    term = stems[0] if stems else term.lower()
    doc = docs[doc_index]
    containing = sum(term in d for d in docs)
    if not doc or containing == 0:
        return 0.0
    return (Counter(doc)[term] / len(doc)) * math.log(len(docs) / containing)


@lru_cache(maxsize=1)
def get_encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def embed(texts):
    """Sentence embeddings of lightly cleaned (not stemmed) texts."""
    vectors = get_encoder().encode([" ".join(clean_text(t)) for t in texts], show_progress_bar=False)
    assert vectors.shape[1] == 384, "expected 384 columns"
    return vectors


def build_mlp(n_classes):
    from torch import nn
    return nn.Sequential(nn.Linear(384, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, n_classes))


@lru_cache(maxsize=1)
def _router():
    with open("models/router.json") as f:
        info = json.load(f)
    if info["router"] == "tfidf":
        return info, joblib.load("models/ticket_tfidf_v1.pkl")
    import torch
    model = build_mlp(len(info["classes"]))
    model.load_state_dict(torch.load("models/ticket_mlp_v1.pt", map_location="cpu", weights_only=True))
    return info, model.eval()


def classify_ticket(text):
    """Return (category, confidence) from the chosen classifier."""
    info, model = _router()
    if info["router"] == "tfidf":
        classes, probs = model.classes_, model.predict_proba([text])[0]
    else:
        import torch
        with torch.no_grad():
            probs = model(torch.tensor(embed([text]))).softmax(1)[0].numpy()
        classes = info["classes"]
    best = int(probs.argmax())
    return str(classes[best]), float(probs[best])
