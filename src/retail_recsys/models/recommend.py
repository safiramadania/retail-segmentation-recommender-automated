from __future__ import annotations

import pandas as pd


def build_product_meta(df: pd.DataFrame) -> pd.DataFrame:
    product_meta = (
        df.groupby("StockCode")
        .agg(
            Description=("Description", "first"),
            avg_price=("UnitPrice", "mean"),
            n_trans=("InvoiceNo", "nunique"),
        )
        .reset_index()
    )
    product_meta["StockCode"] = product_meta["StockCode"].astype(str)
    product_meta["is_free"] = product_meta["avg_price"] == 0
    return product_meta.set_index("StockCode")


def build_customer_product_frequency(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["CustomerID", "StockCode"])
        .size()
        .reset_index(name="purchase_count")
        .assign(StockCode=lambda x: x["StockCode"].astype(str))
    )


def build_last_basket_per_customer(df: pd.DataFrame) -> pd.DataFrame:
    
    d = df.copy()
    d["InvoiceDate"] = pd.to_datetime(d["InvoiceDate"])
    d["InvoiceNo"] = d["InvoiceNo"].astype(str)
    d["StockCode"] = d["StockCode"].astype(str)

    last_invoice = (
        d.sort_values(["CustomerID", "InvoiceDate"])
        .groupby("CustomerID")
        .tail(1)[["CustomerID", "InvoiceNo"]]
        .drop_duplicates("CustomerID")
    )

    merged = d.merge(last_invoice, on=["CustomerID", "InvoiceNo"], how="inner")

    cust_last_basket = (
        merged.groupby("CustomerID")["StockCode"]
        .apply(list)
        .reset_index(name="last_basket")
    )
    return cust_last_basket

def get_customer_segment(customer_id: int, rfm_df: pd.DataFrame):
    row = rfm_df[rfm_df["CustomerID"] == customer_id]
    if row.empty:
        return None
    return int(row["cluster"].iloc[0])


def get_customer_history(customer_id: int, df_source: pd.DataFrame) -> list[str]:
    cust_df = df_source[df_source["CustomerID"] == customer_id]
    if cust_df.empty:
        return []
    return cust_df["StockCode"].astype(str).unique().tolist()


def get_customer_last_basket(customer_id: int, last_basket_df: pd.DataFrame) -> list[str]:
    row = last_basket_df[last_basket_df["CustomerID"] == customer_id]
    if row.empty:
        return []
    return list(set(map(str, row["last_basket"].iloc[0])))


def get_top_frequent_items(
    customer_id: int,
    cust_prod_freq: pd.DataFrame,
    n_top: int = 3,
    min_count: int = 2,
) -> list[str]:
    rows = cust_prod_freq[cust_prod_freq["CustomerID"] == customer_id]
    if rows.empty:
        return []
    rows = rows[rows["purchase_count"] >= min_count]
    if rows.empty:
        return []
    rows = rows.sort_values("purchase_count", ascending=False)
    return rows["StockCode"].astype(str).head(n_top).tolist()


def recommend_for_customer_freq_aware(
    customer_id: int,
    df_source: pd.DataFrame,
    rfm_df: pd.DataFrame,
    last_basket_df: pd.DataFrame,
    wv,  
    product_meta: pd.DataFrame,  
    cust_prod_freq: pd.DataFrame,
    topn: int = 10,
    per_anchor_candidates: int = 30,
    min_support: int = 5,
    n_top_fav: int = 3,
    min_fav_count: int = 2,
    fav_anchor_weight: float = 1.2,
):

    seg = get_customer_segment(customer_id, rfm_df)

    purchased = set(get_customer_history(customer_id, df_source))
    last_basket = get_customer_last_basket(customer_id, last_basket_df)
    fav_items = get_top_frequent_items(
        customer_id, cust_prod_freq, n_top=n_top_fav, min_count=min_fav_count
    )

    if (not last_basket) and (not fav_items):
        return None

    fav_set = set(fav_items)

    anchors: list[tuple[str, float]] = []
    for code in last_basket:
        anchors.append((code, fav_anchor_weight if code in fav_set else 1.0))
    for code in fav_set:
        if code not in [a[0] for a in anchors]:
            anchors.append((code, fav_anchor_weight))

    scores: dict[str, float] = {}

    for code, weight in anchors:
        if code not in wv:
            continue

        try:
            sims = wv.most_similar(code, topn=per_anchor_candidates)
        except KeyError:
            continue

        for sim_code, sim_score in sims:
            sim_code = str(sim_code)

            if sim_code in purchased or sim_code == code:
                continue
            if sim_code not in product_meta.index:
                continue

            weighted_score = float(sim_score) * float(weight)

            if sim_code not in scores:
                scores[sim_code] = weighted_score
            else:
                scores[sim_code] = max(scores[sim_code], weighted_score)

    if not scores:
        return None

    rec_df = (
        pd.DataFrame([{"StockCode": sc, "score": score} for sc, score in scores.items()])
        .set_index("StockCode")
        .join(product_meta, how="left")
        .reset_index()
    )

    rec_df = rec_df[~rec_df["is_free"]]
    rec_df = rec_df[rec_df["n_trans"] >= min_support]

    if rec_df.empty:
        return None

    rec_df = rec_df.sort_values("score", ascending=False).head(topn)
    rec_df.insert(0, "CustomerID", customer_id)
    rec_df.insert(1, "cluster", seg)

    return rec_df[["CustomerID", "cluster", "StockCode", "Description", "avg_price", "n_trans", "score"]]
