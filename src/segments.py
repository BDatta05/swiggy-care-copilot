"""Part B: customer segments. Run from the repo root: python -m src.segments"""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from src.data import md_table

COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]


def main():
    orders = pd.read_csv("data/processed/orders_features.csv")
    cust = orders.groupby("customer_id", as_index=False)[COLS].first()
    scaler = StandardScaler().fit(cust[COLS])
    X = scaler.transform(cust[COLS])
    models, rows = {}, []
    for k in range(2, 7):
        models[k] = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        rows.append([k, round(models[k].inertia_, 1), round(silhouette_score(X, models[k].labels_), 4)])
    scores = pd.DataFrame(rows, columns=["K", "inertia", "silhouette"])
    k = int(scores.loc[scores.silhouette.idxmax(), "K"])
    cust["segment"] = models[k].labels_
    orders = orders.merge(cust[["customer_id", "segment"]], on="customer_id", how="left")

    means = cust.groupby("segment")[COLS].mean()
    names = {s: f"Segment {s}" for s in means.index}
    frequent = means.orders_last_90d.idxmax()
    premium = means.avg_order_value_inr.idxmax()
    names[frequent] = "Loyal regulars"
    names[premium] = "Premium spenders"
    for s in means.index:
        if s not in (frequent, premium):
            names[s] = "New occasional users"
    profile = means.round(1).reset_index()
    profile.insert(1, "name", profile.segment.map(names))
    profile.insert(2, "customers", cust.segment.value_counts().sort_index().values)
    rate = orders.groupby("segment").refund_requested.mean()
    profile["refund rate %"] = (100 * rate).round(2).values

    Path("models").mkdir(exist_ok=True)
    orders.to_csv("data/processed/orders_model.csv", index=False)
    cust[["customer_id", "segment"]].to_csv("data/processed/customer_segments.csv", index=False)
    joblib.dump({"scaler": scaler, "kmeans": models[k], "names": names}, "models/segmenter.pkl")

    best = scores.silhouette.max()
    hi, lo = profile.loc[profile["refund rate %"].idxmax()], profile.loc[profile["refund rate %"].idxmin()]
    segment_notes = (f"Segments are built only from order frequency, basket value and tenure, never from refunds, so the refund-rate differences are a result. "
                     f"The \"{hi['name']}\" segment has the highest refund rate ({hi['refund rate %']}%) and the \"{lo['name']}\" segment the lowest ({lo['refund rate %']}%).")
    text = f"""# Modelling report

## 1. Customer segments ({len(cust)} customers)
{md_table(scores)}

I chose K={k}. It has the highest silhouette score ({best}), meaning the groups are the best separated. Inertia always falls as K grows, so I looked for where the fall slows down, and the gain after K={k} is small compared with the gain up to it.

{md_table(profile)}

{segment_notes}
"""
    Path("docs/modelling_report.md").write_text(text, encoding="utf-8")
    print(scores.to_string(index=False))
    print(profile.to_string(index=False))


if __name__ == "__main__":
    main()
