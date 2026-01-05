from __future__ import annotations
import pandas as pd

from retail_recsys.features.rfm import build_rfm, add_log_features
from retail_recsys.models.recommend import (
    build_customer_product_frequency,
    build_last_basket_per_customer,
    recommend_for_customer_freq_aware,
)

def recommend_most_popular(df_hist: pd.DataFrame, k: int = 10) -> list[str]:
    return (
        df_hist["StockCode"]
        .astype(str)
        .value_counts()
        .head(k)
        .index
        .tolist()
    )

def offline_hitrate_at_k(
    df: pd.DataFrame,
    product_meta: pd.DataFrame,  
    kmeans_model,
    scaler,
    k: int = 10,
    wv=None,  
    rec_kwargs: dict | None = None,
    baseline_fn=None,
) -> float:
    rec_kwargs = rec_kwargs or {}

    d = df.copy()
    d["InvoiceDate"] = pd.to_datetime(d["InvoiceDate"])
    d["InvoiceNo"] = d["InvoiceNo"].astype(str)
    d["StockCode"] = d["StockCode"].astype(str)

    hits, total = 0, 0

    for cust_id, grp in d.sort_values("InvoiceDate").groupby("CustomerID"):
        invs = (
            grp[["InvoiceNo", "InvoiceDate"]]
            .drop_duplicates()
            .sort_values("InvoiceDate")["InvoiceNo"]
            .tolist()
        )
        if len(invs) < 2:
            continue

        test_inv = invs[-1]
        hist_invs = set(invs[:-1])

        df_hist = grp[grp["InvoiceNo"].isin(hist_invs)].copy()
        df_test = grp[grp["InvoiceNo"] == test_inv].copy()
        test_items = set(df_test["StockCode"].tolist())
        if not test_items:
            continue

        # baseline path
        if baseline_fn is not None:
            rec_items = baseline_fn(df_hist, k=k)

        else:
            if wv is None:
                raise ValueError("wv wajib diisi kalau baseline_fn=None")

            # cluster assignment from history only
            rfm = build_rfm(df_hist)
            rfm_log = add_log_features(rfm)
            X_scaled = scaler.transform(rfm_log[["Recency", "F_log", "M_log"]])
            rfm_log["cluster"] = kmeans_model.predict(X_scaled)

            last_basket = build_last_basket_per_customer(df_hist)
            cust_freq = build_customer_product_frequency(df_hist)

            rec_df = recommend_for_customer_freq_aware(
                customer_id=int(cust_id),
                df_source=df_hist,
                rfm_df=rfm_log,
                last_basket_df=last_basket,
                wv=wv,
                product_meta=product_meta,
                cust_prod_freq=cust_freq,
                topn=k,
                **rec_kwargs,
            )
            rec_items = [] if rec_df is None else rec_df["StockCode"].astype(str).tolist()

        total += 1
        if test_items.intersection(set(rec_items)):
            hits += 1

    return hits / total if total else 0.0
