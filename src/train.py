"""Part B: refund-risk model. Run after src.segments: python -m src.train"""
from datetime import date
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from src.data import md_table
from src.predict import RISK_THRESHOLD, model_matrix

SCORING = "average_precision"


def metrics(model, X, y, t=0.5):
    p = model.predict_proba(X)[:, 1]
    pred = (p >= t).astype(int)
    return {"precision": round(precision_score(y, pred, zero_division=0), 4),
            "recall": round(recall_score(y, pred), 4),
            "F1": round(f1_score(y, pred), 4), "ROC AUC": round(roc_auc_score(y, p), 4)}


def confusion(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return md_table(pd.DataFrame([["actual no refund", tn, fp], ["actual refund", fn, tp]],
                                 columns=["", "predicted no", "predicted yes"]))


def main():
    df = pd.read_csv("data/processed/orders_model.csv")
    X, y = model_matrix(df), df["refund_requested"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    out = []
    add = out.append

    add("## 2. Train/test split (80/20, stratified, random_state=42)")
    add(md_table(pd.DataFrame([[n, int((s == 0).sum()), int((s == 1).sum())] for n, s in
                               [("train", y_tr), ("test", y_te)]], columns=["part", "no refund", "refund"])))

    add("## 3. Baselines")
    acc = accuracy_score(y_te, [0] * len(y_te))
    add(f"Always predicting \"no refund\" gives test accuracy {acc:.4f}.\n\n"
        "Accuracy is a poor measure here because only about 11% of orders end in a refund request. "
        "A model that never finds a single one still looks highly accurate, so precision, recall, F1 and ROC AUC are reported.")

    models = {
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "random forest": RandomForestClassifier(n_estimators=300, oob_score=True, random_state=42),
        "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss"),
    }
    rows, gaps, cv_ap = [], [], {}
    for name, m in models.items():
        scores = cross_val_score(m, X_tr, y_tr, cv=cv, scoring="roc_auc")
        cv_ap[name] = cross_val_score(m, X_tr, y_tr, cv=cv, scoring=SCORING).mean()
        m.fit(X_tr, y_tr)
        rows.append({"model": name, **metrics(m, X_te, y_te),
                     "CV AUC mean": round(scores.mean(), 4), "CV AUC std": round(scores.std(), 4)})
        train_auc = roc_auc_score(y_tr, m.predict_proba(X_tr)[:, 1])
        gap = train_auc - scores.mean()
        verdict = "strong overfitting" if gap > 0.10 else "mild overfitting" if gap > 0.03 else "little sign of overfitting"
        gaps.append(f"- {name}: training AUC {train_auc:.4f}, CV AUC {scores.mean():.4f}, gap {gap:.4f}, so {verdict}.")
    add("Logistic regression confusion matrix (threshold 0.5):\n\n"
        + confusion(y_te, models["logistic regression"].predict(X_te)))
    add("## 4. Ensembles and cross-validation (metrics at threshold 0.5)\n\n" + md_table(pd.DataFrame(rows)))
    add("\n".join(gaps))
    best_cv = max(rows, key=lambda r: r["CV AUC mean"])
    overfit = [g[2:].split(":")[0] for g in gaps if "strong overfitting" in g]
    add(f"Before tuning, {best_cv['model']} has the best cross-validated AUC ({best_cv['CV AUC mean']}). "
        + (f"{' and '.join(overfit)} fit the training data almost perfectly but score much lower on unseen folds, so extra complexity alone did not help." if overfit else "No model shows strong overfitting."))
    for name in ["random forest", "XGBoost"]:
        add(f"{name} confusion matrix (untuned):\n\n" + confusion(y_te, models[name].predict(X_te)))

    grid = GridSearchCV(RandomForestClassifier(n_estimators=300, oob_score=True, random_state=42),
                        {"max_depth": [4, 8, None], "min_samples_leaf": [1, 5, 20]},
                        cv=cv, scoring=SCORING, n_jobs=-1).fit(X_tr, y_tr)
    rand = RandomizedSearchCV(XGBClassifier(random_state=42, eval_metric="logloss"),
                              {"n_estimators": [50, 100, 200, 300], "max_depth": [2, 3, 4, 6],
                               "learning_rate": [0.01, 0.03, 0.1, 0.3], "subsample": [0.7, 0.85, 1.0],
                               "min_child_weight": [1, 5, 10]},
                              n_iter=20, cv=cv, scoring=SCORING, n_jobs=-1, random_state=42).fit(X_tr, y_tr)
    tuned = {"tuned random forest": grid, "tuned XGBoost": rand}
    champ_name = max(tuned, key=lambda n: tuned[n].best_score_)
    champion = tuned[champ_name].best_estimator_

    add("## 5. Tuning")
    add(f"Scoring metric: average precision (area under the precision-recall curve). It focuses on the rare "
        f"refund class and does not depend on one threshold, which is chosen later from costs.\n\n"
        f"The grid evaluates {len(grid.cv_results_['params'])} combinations. The randomized search evaluates "
        f"{len(rand.cv_results_['params'])} of 576 possible ones.")
    add(md_table(pd.DataFrame([{"model": n, "best_params_": s.best_params_, "CV average precision": round(s.best_score_, 4),
                                **metrics(s.best_estimator_, X_te, y_te)} for n, s in tuned.items()])))
    for n, s in tuned.items():
        add(f"{n} confusion matrix:\n\n" + confusion(y_te, s.best_estimator_.predict(X_te)))
    add(f"Champion (chosen by cross-validated score, not test score): **{champ_name}**. "
        f"For reference, untuned logistic regression has CV average precision {cv_ap['logistic regression']:.4f}.")
    add(f"Tuning moved the random forest's cross-validated average precision from {cv_ap['random forest']:.4f} to {grid.best_score_:.4f} "
        f"and XGBoost's from {cv_ap['XGBoost']:.4f} to {rand.best_score_:.4f}. The gain shows how much of the untuned gap was overfitting that restricting tree depth and leaf size can reduce.")

    probs = champion.predict_proba(X_te)[:, 1]
    rows = []
    for t in [0.2, 0.3, 0.4, 0.5]:
        pred = (probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
        m = metrics(champion, X_te, y_te, t)
        rows.append({"threshold": t, "TN": tn, "FP": fp, "FN": fn, "TP": tp, "precision": m["precision"],
                     "recall": m["recall"], "F1": m["F1"], "cost INR": int(15 * fp + 120 * fn)})
    costs = pd.DataFrame(rows)
    best_t = float(costs.loc[costs["cost INR"].idxmin(), "threshold"])
    add("## 6. Decision threshold (FP = INR 15, FN = INR 120)\n\n" + md_table(costs))
    add(f"Cheapest threshold: {best_t}, recorded as RISK_THRESHOLD. Limitation: this was chosen on the test set, "
        "so the cost shown is likely optimistic for new data.")
    first, last = costs.iloc[0], costs.iloc[-1]
    add(f"Raising the threshold from {first['threshold']} to {last['threshold']} cuts false alarms from {int(first['FP'])} to {int(last['FP'])}, "
        f"but missed refunds rise from {int(first['FN'])} to {int(last['FN'])} and recall falls from {first['recall']} to {last['recall']}. "
        f"A missed refund costs INR 120 against INR 15 for a false alarm, 8 times as much, so catching more refunds pays for the extra checks. "
        + ("The cheapest threshold is the lowest one tested, so an even lower threshold might cost less still." if best_t == costs['threshold'].min() else ""))
    if best_t != RISK_THRESHOLD:
        print(f"ACTION NEEDED: set RISK_THRESHOLD = {best_t} in src/predict.py and rerun")

    add("## 7. Regularization (liblinear solver, C=0.1 for both)")
    coefs = {}
    for name, ratio in [("L2", 0.0), ("L1", 1.0)]:
        m = make_pipeline(StandardScaler(), LogisticRegression(l1_ratio=ratio, C=0.1, solver="liblinear", random_state=42))
        coefs[name] = m.fit(X_tr, y_tr)[-1].coef_[0]
    removed = [c for c, v in zip(X.columns, coefs["L1"]) if v == 0]
    add(md_table(pd.DataFrame([[n, int((v == 0).sum())] for n, v in coefs.items()],
                              columns=["penalty", "coefficients exactly zero"])))
    add("Features removed by L1: " + (", ".join(removed) or "none") + ".")
    kept = [c for c, v in zip(X.columns, coefs["L1"]) if v != 0]
    add(f"L1 keeps {len(kept)} features: " + (", ".join(kept) or "none") + ". These are the inputs a sparse model relies on, while L2 keeps every feature with a smaller weight.")

    forest = grid.best_estimator_
    imp = pd.Series(forest.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
    perm = permutation_importance(forest, X_te, y_te, scoring="roc_auc", n_repeats=20, random_state=42)
    perm = pd.Series(perm.importances_mean, index=X.columns)[imp.index]
    add(f"## 8. Random forest importance\n\nOut-of-bag score (accuracy): {forest.oob_score_:.4f}")
    add(md_table(pd.DataFrame({"feature": imp.index, "impurity importance": imp.round(4).values,
                               "permutation importance (test AUC drop)": perm.round(4).values})))
    noise = [f for f, v in perm.items() if v < 0.002]
    add("The top features make business sense where they measure lateness (delay) and restaurant rating, "
        "since late food from a weaker restaurant is more likely to be refunded. High impurity ranks for columns "
        "with many distinct values do not prove they matter.")
    add("Features with no real signal (permutation importance below 0.002): " + (", ".join(noise) or "none") + ".")

    add(f"## 9. Fairness at threshold {best_t}")
    group = df.loc[X_te.index, "city_tier"]
    pred = pd.Series((probs >= best_t).astype(int), index=X_te.index)
    rows = []
    for g in ["Metro", "Tier-2"]:
        k = group == g
        rows.append({"group": g, "test orders": int(k.sum()), "positives": int(y_te[k].sum()),
                     "share predicted risky": round(pred[k].mean(), 4),
                     "recall": round(recall_score(y_te[k], pred[k]), 4),
                     "precision": round(precision_score(y_te[k], pred[k], zero_division=0), 4)})
    add(md_table(pd.DataFrame(rows)))
    lines = []
    for col in ["share predicted risky", "recall", "precision"]:
        gap = abs(rows[0][col] - rows[1][col])
        lines.append(f"- {col}: absolute gap {gap:.4f}, " + ("acceptable" if gap <= 0.10 else "not acceptable")
                     + " (my limit is 0.10).")
    add("\n".join(lines))
    add("Mitigation for an unacceptable gap: collect more Tier-2 orders and then, using validation data, "
        "set a separate threshold per city tier. These gaps are indicative only, because Tier-2 has very few positive test orders.")

    add("## 9b. Additional fairness checks (same model and threshold)")
    extra = df.loc[X_te.index].copy()
    extra["age_band"] = pd.cut(extra["customer_age"], [0, 30, 45, 100], labels=["18-30", "31-45", "46+"])
    summary = []
    for col in ["payment_mode", "membership_level", "age_band"]:
        rows = []
        for g, k in extra.groupby(col, observed=True).groups.items():
            rows.append({"group": g, "test orders": len(k), "positives": int(y_te[k].sum()),
                         "share predicted risky": round(pred[k].mean(), 4),
                         "recall": round(recall_score(y_te[k], pred[k]), 4),
                         "precision": round(precision_score(y_te[k], pred[k], zero_division=0), 4)})
        add(f"**{col}**\n\n" + md_table(pd.DataFrame(rows)))
        gaps = {m: max(r[m] for r in rows) - min(r[m] for r in rows) for m in ["share predicted risky", "recall", "precision"]}
        summary.append(f"- {col}: gap in share predicted risky {gaps['share predicted risky']:.4f}, recall {gaps['recall']:.4f}, "
                       f"precision {gaps['precision']:.4f}. "
                       + ("All within my 0.10 limit." if max(gaps.values()) <= 0.10 else
                          "Not acceptable for: " + ", ".join(m for m, v in gaps.items() if v > 0.10) + "."))
    add("Gap = highest group value minus lowest group value.\n\n" + "\n".join(summary))
    add("These gaps are indicative only: several groups have fewer than 20 positive test orders, so one order moves recall by several points. "
        "Mitigation I would try first: collect more orders for the small groups, then check the gaps again with cross-validation. "
        "If they persist, I would compare per-group thresholds on validation data, or reweight the training rows, before changing the model. "
        "The dataset has no gender, religion or similar columns, so only these four groups could be checked.")

    base = max(cv_ap, key=cv_ap.get)
    joblib.dump(models[base], "models/model_v1.pkl")
    joblib.dump(champion, "models/model_v2.pkl")
    reg = []
    for f, n, m, params in [("model_v1.pkl", f"{base} (untuned)", models[base], "library defaults (see src/train.py)"),
                            ("model_v2.pkl", champ_name, champion, tuned[champ_name].best_params_)]:
        r = metrics(m, X_te, y_te)
        reg.append({"file": f, "training data": "data/processed/orders_model.csv", "model type": n,
                    "key hyperparameters": params, "test ROC AUC": r["ROC AUC"], "test F1 (0.5)": r["F1"],
                    "date": date.today().isoformat()})
    Path("models/model_registry.md").write_text("# Model registry\n\n" + md_table(pd.DataFrame(reg)) + "\n", encoding="utf-8")

    path = Path("docs/modelling_report.md")
    head = path.read_text(encoding="utf-8").split("\n## 2.")[0].rstrip()
    path.write_text(head + "\n\n" + "\n\n".join(out) + "\n", encoding="utf-8")
    print("\n\n".join(out))


if __name__ == "__main__":
    main()
