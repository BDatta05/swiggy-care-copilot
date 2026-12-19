"""Part A: reading, auditing and cleaning orders. Run from the repo root: python -m src.data"""
from pathlib import Path
import pandas as pd

FOUR = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]


def read_orders(path):
    return pd.read_csv(path)


def read_tickets(path):
    return pd.read_csv(path)


def audit_orders(df):
    return {"shape": df.shape, "dtypes": df.dtypes.astype(str), "missing": df.isna().sum(),
            "duplicates": int(df.duplicated().sum()), "describe": df.describe()}


def iqr_fences(s):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    return q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)


def clean_orders(df):
    out = df.drop_duplicates(keep="first").reset_index(drop=True)
    if not pd.api.types.is_datetime64_any_dtype(out["order_date"]):
        out["order_date"] = pd.to_datetime(out["order_date"], format="%d-%m-%Y")
    for col in ["restaurant_rating", "customer_age"]:
        out[col] = out[col].fillna(out[col].median())
    low, high = iqr_fences(out["order_value_inr"])
    out["is_high_value_order"] = (out["order_value_inr"] < low) | (out["order_value_inr"] > high)
    return out


def md_table(df):
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, rule, *rows])


def write_audit(raw):
    a = audit_orders(raw)
    cols = pd.DataFrame({"column": raw.columns, "dtype": a["dtypes"].values, "missing": a["missing"].values})
    desc = a["describe"].round(3).rename_axis("statistic").reset_index()
    clean = clean_orders(raw)
    low, high = iqr_fences(clean["order_value_inr"])
    text = f"""# Data audit

Raw shape: {a['shape'][0]} rows, {a['shape'][1]} columns. Fully duplicated rows: {a['duplicates']}.

## Columns
{md_table(cols)}

## Numeric summary
{md_table(desc)}

## Cleaning choices
- I removed exact duplicate rows so that no order is counted twice. This leaves {len(clean)} orders.
- I changed `order_date` from text into a real date (format `%d-%m-%Y`), so that month and weekday can be taken from it.
- I filled missing restaurant ratings with the median ({raw.drop_duplicates()['restaurant_rating'].median()}), the middle value, because a few very low or high ratings do not pull it much.
- I filled missing customer ages with the median ({raw.drop_duplicates()['customer_age'].median()}) because it is a realistic middle age that extreme values do not pull, unlike the mean.
- I marked {int(clean['is_high_value_order'].sum())} orders as high value (outside {low:.1f} to {high:.1f} INR) but did not delete them, because large orders are real orders and can also be refunded.

## Feature choices
- `distance_band` edges (km): 0, 2, 4, 6, 9, infinity (right edge included).
- `membership_level_code` maps Basic=0, Silver=1, Gold=2. Alphabetical encoding would give Basic=0, Gold=1, Silver=2, which puts Gold below Silver. A model would then read a false order into the column.
- Features are not scaled here. The modelling scaler is fitted on the training part only (Part B), so test-set statistics do not leak into training.
- Known simplification: the cleaning and segmentation statistics in Parts A and B are computed on all rows.
"""
    Path("docs/data_audit.md").write_text(text, encoding="utf-8")


def write_eda(df):
    five = pd.DataFrame([[c, *df[c].quantile([0, .25, .5, .75, 1]).round(2)] for c in FOUR],
                        columns=["column", "min", "Q1", "median", "Q3", "max"])
    outliers, counts = [], {}
    for c in FOUR:
        low, high = iqr_fences(df[c])
        counts[c] = int(((df[c] < low) | (df[c] > high)).sum())
        outliers.append([c, round(low, 2), round(high, 2), counts[c]])
    outliers = pd.DataFrame(outliers, columns=["column", "lower fence", "upper fence", "outliers"])
    skew = df[FOUR].skew()
    top = skew.abs().idxmax()
    corr = df.select_dtypes("number").corr()["refund_requested"].drop("refund_requested")
    corr = corr.sort_values(key=abs, ascending=False).round(4).rename_axis("column").reset_index(name="correlation")
    med, mx = df["order_value_inr"].median(), df["order_value_inr"].max()
    notes_a = f"Order value has a median of {med:.0f} INR but a maximum of {mx:.0f} INR, about {mx / med:.0f} times the median."
    worst = max(counts, key=counts.get)
    injected = int((df["order_value_inr"] >= 4500).sum())
    notes_b = (f"`{worst}` has the most outliers ({counts[worst]}, {100 * counts[worst] / len(df):.1f} percent of orders). "
               f"Only {injected} of the {counts['order_value_inr']} flagged order values are above 4,500 INR (the injected extremes); "
               "the rest are ordinary large baskets, which is why the rule flags far more than the injected values.")
    notes_c = (f"The strongest correlation with refund_requested is `{corr.column[0]}` ({corr.correlation[0]}), followed by "
               f"`{corr.column[1]}` ({corr.correlation[1]}). Every other column has an absolute correlation of "
               f"{corr.correlation.iloc[2:].abs().max():.2f} or less, so no single column predicts refunds on its own.")
    rates, notes_d = [], []
    for g in ["city_tier", "payment_mode", "weather"]:
        t = df.groupby(g)["refund_requested"].agg(["size", "mean"]).reset_index()
        t["mean"] = (100 * t["mean"]).round(2)
        t.columns = [g, "orders", "refund rate %"]
        rates.append(md_table(t))
        hi, lo = t.loc[t["refund rate %"].idxmax()], t.loc[t["refund rate %"].idxmin()]
        notes_d.append(f"- {g}: `{hi[g]}` has the highest refund rate ({hi['refund rate %']}%) and `{lo[g]}` the lowest "
                       f"({lo['refund rate %']}%), a gap of {hi['refund rate %'] - lo['refund rate %']:.2f} percentage points.")
    text = f"""# EDA findings

Computed on the 4,000 unique orders after cleaning (missing ratings are median-filled).

## (a) Five-number summaries
{md_table(five)}

The most skewed column is `{top}` (skewness {skew[top]:.2f}), because a small number of extreme values stretch one tail far from the median. {notes_a}

## (b) Outliers by the 1.5 x IQR rule
{md_table(outliers)}

{notes_b}

## (c) Correlation with refund_requested
{md_table(corr)}

{notes_c}

## (d) Refund rates
""" + "\n\n".join(rates) + "\n\n" + "\n".join(notes_d) + "\n"
    Path("docs/eda_findings.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    Path("docs").mkdir(exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    raw = read_orders("data/raw/orders.csv")
    write_audit(raw)
    clean = clean_orders(raw)
    clean.to_csv("data/processed/orders_clean.csv", index=False)
    write_eda(clean)
    print("clean", clean.shape, "missing", int(clean.isna().sum().sum()))
