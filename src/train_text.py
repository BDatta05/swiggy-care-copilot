"""Part C: build both ticket classifiers and write docs/text_report.md. Run: python -m src.train_text"""
import json
import math
from collections import Counter
from pathlib import Path
import joblib
import nltk
import pandas as pd
import torch
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from torch import nn
from src.data import md_table, read_tickets
from src.text import STEMMER, build_mlp, classify_ticket, clean_text, embed, preprocess, tfidf_manual

EPOCHS, LR = 150, 0.001


def evaluate(name, y_true, pred, classes):
    r = classification_report(y_true, pred, labels=classes, output_dict=True, zero_division=0)
    table = pd.DataFrame([[c, round(r[c]["precision"], 4), round(r[c]["recall"], 4), round(r[c]["f1-score"], 4),
                           int(r[c]["support"])] for c in classes],
                         columns=["category", "precision", "recall", "F1", "tickets"])
    cm = pd.DataFrame(confusion_matrix(y_true, pred, labels=classes), columns=classes)
    cm.insert(0, "true \\ predicted", classes)
    macro = f1_score(y_true, pred, average="macro")
    text = f"## {name}\n\n{md_table(table)}\n\nMacro-F1: {macro:.4f}\n\n{md_table(cm)}"
    return text, macro, table.F1.tolist()


def main():
    nltk.download("wordnet", quiet=True)
    tk = read_tickets("data/raw/tickets.csv")
    corpus = tk.ticket_text.tolist()
    out = ["# Text classification report"]
    add = out.append

    add("## 1. Cleaning examples")
    sample = tk.sample(5, random_state=42)
    add(md_table(pd.DataFrame({"original": sample.ticket_text.values,
                               "cleaned": [" ".join(clean_text(t)) for t in sample.ticket_text]})))
    lemma = WordNetLemmatizer()
    words = Counter(w for t in corpus for w in clean_text(t))
    rows = []
    for w in ["delivered", "received", "charged", "cancelled", "packed", "missing", "crashes", "quality"]:
        if w in words and STEMMER.stem(w) != lemma.lemmatize(w, pos="v"):
            rows.append([w, STEMMER.stem(w), lemma.lemmatize(w, pos="v")])
    add("I chose Porter stemming. Words where it differs from lemmatization (verb form):")
    add(md_table(pd.DataFrame(rows[:3], columns=["word", "stem (chosen)", "lemma"])))
    add("Routing only needs different forms of a word to match each other, not to be readable words. "
        "Stemming does that, is fast, and needs no dictionary download when the system runs.")

    add("Negation handling: common negative words such as not, no, nor, never and without "
        "are deliberately retained because they change the meaning of customer complaints. "
        "Common contractions such as can't and didn't are expanded to preserve negation. "
        "This helps distinguish statements such as refund received from refund not received.")

    add("## 2. Bag of Words and TF-IDF")
    rows = []
    for name, vec in [("Bag of Words", CountVectorizer(analyzer=preprocess)), ("TF-IDF", TfidfVectorizer(analyzer=preprocess))]:
        m = vec.fit_transform(corpus)
        zero = 100 * (1 - m.nnz / (m.shape[0] * m.shape[1]))
        rows.append([name, len(vec.vocabulary_), f"{m.shape[0]} x {m.shape[1]}", round(zero, 2)])
    add(md_table(pd.DataFrame(rows, columns=["matrix", "vocabulary size", "shape", "zero cells %"])))

    docs = [preprocess(t) for t in corpus]
    i = next(n for n, d in enumerate(docs) if "refund" in d)
    count, total = docs[i].count("refund"), len(docs[i])
    containing = sum("refund" in d for d in docs)
    tf, idf = count / total, math.log(len(docs) / containing)
    add(f"Ticket `{tk.ticket_id[i]}`: \"{corpus[i]}\"\n\nTerms after preprocessing: {', '.join(docs[i])}\n\n"
        f"- tf = {count} / {total} = {tf:.6f}\n"
        f"- idf = ln({len(docs)} / {containing}) = {idf:.6f}\n"
        f"- tf-idf = {tf:.6f} x {idf:.6f} = {tf * idf:.6f}\n\n"
        f"`tfidf_manual(corpus, {i}, \"refund\")` returns {tfidf_manual(corpus, i, 'refund'):.6f}.")
    df_count = Counter(w for d in docs for w in set(d))
    scores = {w: docs[i].count(w) / total * math.log(len(docs) / df_count[w]) for w in set(docs[i])}
    top = sorted(scores.items(), key=lambda x: -x[1])[:5]
    add("Highest-scoring terms of this ticket (up to five):\n\n"
        + md_table(pd.DataFrame([[w, round(s, 6)] for w, s in top], columns=["term", "tf-idf"])))

    add("## 3. Tickets per category")
    add(md_table(tk.category.value_counts().sort_index().rename_axis("category").reset_index(name="tickets")))

    # Split once into development and final test sets, then hold out validation
    # data inside development for classifier selection.
    x_dev, x_te, y_dev, y_te = train_test_split(
        tk.ticket_text, tk.category, test_size=0.2, random_state=42, stratify=tk.category)
    x_tr, x_val, y_tr, y_val = train_test_split(
        x_dev, y_dev, test_size=0.2, random_state=43, stratify=y_dev)
    classes = sorted(tk.category.unique())

    pipe = Pipeline([("tfidf", TfidfVectorizer(analyzer=preprocess)),
                     ("model", LogisticRegression(max_iter=5000))]).fit(x_tr, y_tr)
    pred1_val = pipe.predict(x_val)
    pred1 = pipe.predict(x_te)
    macro1_val = f1_score(y_val, pred1_val, average="macro")
    text, macro1, f1_1 = evaluate("4. Classifier 1: TF-IDF + logistic regression (held-out test)", y_te, pred1, classes)
    add(text)
    Path("models").mkdir(exist_ok=True)
    joblib.dump(pipe, "models/ticket_tfidf_v1.pkl")

    torch.manual_seed(42)
    e_tr, e_val, e_te = (torch.tensor(embed(x)) for x in (x_tr, x_val, x_te))
    assert e_tr.shape[1] == 384
    t_tr = torch.tensor([classes.index(c) for c in y_tr])
    model = build_mlp(len(classes))
    loss_fn = nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=LR)
    losses = []
    model.train()
    for epoch in range(1, EPOCHS + 1):
        optimiser.zero_grad()
        logits = model(e_tr)
        loss = loss_fn(logits, t_tr)
        loss.backward()
        optimiser.step()
        if epoch % 10 == 0:
            losses.append([epoch, round(loss.item(), 6)])
    model.eval()
    with torch.no_grad():
        pred2_val = [classes[j] for j in model(e_val).argmax(1).tolist()]
        pred2 = [classes[j] for j in model(e_te).argmax(1).tolist()]
        train_pred = [classes[j] for j in model(e_tr).argmax(1).tolist()]
    macro2_val = f1_score(y_val, pred2_val, average="macro")
    text, macro2, f1_2 = evaluate("5. Classifier 2: sentence embeddings + PyTorch network (held-out test)", y_te, pred2, classes)
    add(text)
    train_macro = f1_score(y_tr, train_pred, average="macro")
    add(f"Setup: Linear(384, 128), ReLU, Dropout(0.3), Linear(128, 6); CrossEntropyLoss on raw logits; "
        f"Adam with learning rate {LR}; {EPOCHS} full-batch epochs. Dropout is the regularization, because "
        "the training set is small and it stops the network relying on a few embedding values.")
    add(md_table(pd.DataFrame(losses, columns=["epoch", "training loss"])))
    gap = train_macro - macro2_val
    add(f"Loss fell from {losses[0][1]} at epoch 10 to {losses[-1][1]} at epoch {EPOCHS}, so the network fits the training tickets. "
        f"Train macro-F1 is {train_macro:.4f} against {macro2_val:.4f} on validation (gap {gap:.4f}), "
        + ("which suggests some overfitting." if gap > 0.03 else "which suggests little overfitting."))
    torch.save(model.state_dict(), "models/ticket_mlp_v1.pt")

    add("## 6. Comparison and errors")
    comp = pd.DataFrame({"category": classes + ["macro-F1"],
                         "TF-IDF F1": f1_1 + [round(macro1, 4)], "Embedding F1": f1_2 + [round(macro2, 4)]})
    add(md_table(comp))
    router = "mlp" if macro2_val > macro1_val else "tfidf"
    preds = {"TF-IDF": pred1, "Embedding": pred2}
    order = ["Embedding", "TF-IDF"] if router == "mlp" else ["TF-IDF", "Embedding"]
    train_words = {c: Counter(w for t in x_tr[y_tr == c] for w in set(preprocess(t))) for c in classes}
    rows, seen = [], set()
    for name in order:
        for t, true, p in zip(x_te, y_te, preds[name]):
            if true == p or t in seen or (name == order[1] and len(rows) >= 5):
                continue
            seen.add(t)
            shared = [w for w in preprocess(t) if train_words[p][w] > train_words[true][w]]
            if " also " in t.lower():
                cause = "second, distracting complaint in the same ticket"
            elif shared:
                cause = "vocabulary overlap with the predicted class: " + ", ".join(sorted(set(shared))[:4])
            else:
                cause = "ambiguous wording with no strong word for the true class"
            rows.append([name, t, true, p, cause])
    add(md_table(pd.DataFrame(rows, columns=["classifier", "ticket", "true", "predicted", "likely cause"])))
    chosen = "embedding network" if router == "mlp" else "TF-IDF + logistic regression"
    add(f"Validation macro-F1: TF-IDF {macro1_val:.4f}; embedding network {macro2_val:.4f}. "
        f"Chosen for routing: **{chosen}**, selected using validation macro-F1 only. "
        "The final test scores above are reported after this selection and were not used to choose the router.")

    add("## 7. Evaluation protocol and limitations")
    add(
        "The dataset contains 900 synthetic single-label tickets, with 150 tickets per category. "
        "A stratified 64/16/20 split produces 576 training, 144 validation and 180 final test tickets "
        "(96/24/30 per category). The initial development/test split uses random_state=42 and the "
        "training/validation split uses random_state=43; the neural network uses torch.manual_seed(42). "
        "The classifier TF-IDF pipeline is fitted on training tickets only. The separate corpus-wide "
        "Bag-of-Words and TF-IDF table is descriptive analysis and is not used to train or select the classifier. "
        "Sentence embeddings use the pretrained all-MiniLM-L6-v2 encoder with 384 dimensions; the encoder "
        "is not fine-tuned on ticket labels. The final test set is reserved for reporting after model selection "
        "on validation macro-F1. The confidence returned by the prediction function is an uncalibrated model "
        "score and should not be interpreted as a verified probability of correctness. The dataset is synthetic, "
        "so these results do not establish performance on real customer tickets. Some tickets contain multiple "
        "complaints but have one assigned category; a production system may need multilabel classification or "
        "a clearly defined primary-intent annotation policy."
    )

    Path("models/router.json").write_text(json.dumps({"router": router, "classes": classes}), encoding="utf-8")
    Path("docs/text_report.md").write_text("\n\n".join(out) + "\n", encoding="utf-8")
    print(comp.to_string(index=False))
    print("errors listed:", len(rows))
    print("check:", classify_ticket("my order has not arrived and it is late"))


if __name__ == "__main__":
    main()
