from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st
import yaml

from retail_recsys.models.word2vec import load_word2vec
from retail_recsys.models.recommend import (
    build_customer_product_frequency,
    build_last_basket_per_customer,
    build_product_meta,
    get_customer_history,
    get_customer_last_basket,
    get_top_frequent_items,
    recommend_for_customer_freq_aware,
)

st.set_page_config(page_title="Retail Recsys Demo", layout="wide")


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@st.cache_data(show_spinner=False)
def load_data_and_artifacts(config_path: str):
    cfg = load_yaml(config_path)

    df = pd.read_parquet(cfg["data_path"])
    df["StockCode"] = df["StockCode"].astype(str)
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")

    seg_art = Path(cfg["segmentation"]["artifacts_dir"])
    rfm_df = pd.read_parquet(seg_art / "rfm_with_cluster.parquet")

    art_dir = Path(cfg["artifacts_dir"])
    w2v = load_word2vec(art_dir / "w2v.model")
    product_meta = pd.read_parquet(art_dir / "product_meta.parquet").set_index("StockCode")
    last_basket_df = pd.read_parquet(art_dir / "last_basket.parquet")
    cust_freq = pd.read_parquet(art_dir / "cust_prod_freq.parquet")

    return cfg, df, rfm_df, w2v, product_meta, last_basket_df, cust_freq


def customer_overview(customer_id: int, df: pd.DataFrame, rfm_df: pd.DataFrame):
    cust = df[df["CustomerID"] == customer_id]
    rfm_row = rfm_df[rfm_df["CustomerID"] == customer_id]

    if cust.empty:
        return None

    overview = {
        "n_invoices": int(cust["InvoiceNo"].nunique()),
        "n_items_unique": int(cust["StockCode"].nunique()),
        "total_revenue": float((cust["Quantity"] * cust["UnitPrice"]).sum())
        if "Quantity" in cust.columns and "UnitPrice" in cust.columns
        else None,
        "last_purchase": str(cust["InvoiceDate"].max().date()) if cust["InvoiceDate"].notna().any() else None,
    }

    if not rfm_row.empty:
        overview["cluster"] = int(rfm_row["cluster"].iloc[0])
        for col in ["Recency", "Frequency", "Monetary"]:
            if col in rfm_row.columns:
                overview[col] = float(rfm_row[col].iloc[0])
    return overview


def explain_recommendations(
    recs: pd.DataFrame,
    wv,
    anchors: list[str],
    top_reason: int = 1,
) -> pd.DataFrame:
    """
    Buat alasan sederhana: untuk tiap recommended item, cari anchor yang paling similar.
    """
    if recs is None or recs.empty or not anchors:
        return recs

    reasons = []
    for code in recs["StockCode"].astype(str).tolist():
        best = None
        for a in anchors:
            if a in wv and code in wv:
                try:
                    s = float(wv.similarity(a, code))
                except KeyError:
                    continue
                if best is None or s > best["sim"]:
                    best = {"anchor": a, "sim": s}
        if best:
            reasons.append(f"Similar to {best['anchor']} (sim={best['sim']:.2f})")
        else:
            reasons.append("—")

    out = recs.copy()
    out.insert(out.columns.get_loc("Description") + 1, "reason", reasons)
    return out

st.title("Retail Segmentation + Recommender Demo")

with st.sidebar:
    st.header("Settings")
    config_path = st.text_input("Config path", value="configs/recommender.yaml")
    customer_id = st.number_input("Customer ID", min_value=0, value=12348, step=1)

    topk = st.slider("Top-K", 5, 30, 10)

    st.subheader("Filters")
    min_support = st.slider("Min support (n_trans)", 1, 500, 5)
    hide_free = st.checkbox("Hide free items", value=True)

    st.subheader("Sort")
    sort_by = st.selectbox("Sort by", ["score", "n_trans", "avg_price"], index=0)
    sort_desc = st.checkbox("Descending", value=True)

    show_reason = st.checkbox("Show reason (explainability)", value=True)

run = st.button("Recommend", type="primary")

cfg, df, rfm_df, w2v, product_meta, last_basket_df, cust_freq = load_data_and_artifacts(config_path)

# Customer overview card
ov = customer_overview(int(customer_id), df, rfm_df)
if ov is None:
    st.warning("Customer not found in dataset.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Cluster", ov.get("cluster", "—"))
c2.metric("# Invoices", ov["n_invoices"])
c3.metric("# Unique Items", ov["n_items_unique"])
if ov.get("total_revenue") is not None:
    c4.metric("Total Revenue", f"{ov['total_revenue']:.2f}")
else:
    c4.metric("Last Purchase", ov.get("last_purchase", "—"))

# Show customer baskets/favorites
with st.expander("Customer context (last basket, favorites, history)", expanded=False):
    last_basket = get_customer_last_basket(int(customer_id), last_basket_df)
    fav_items = get_top_frequent_items(int(customer_id), cust_freq, n_top=5, min_count=2)
    history = get_customer_history(int(customer_id), df)

    colA, colB, colC = st.columns(3)
    colA.write("**Last basket (unique items)**")
    colA.write(last_basket[:30] if last_basket else "—")

    colB.write("**Top frequent items**")
    colB.write(fav_items if fav_items else "—")

    colC.write("**History size**")
    colC.write(f"{len(history)} unique items")

if run:
    rec_cfg = cfg["recs"]

    recs = recommend_for_customer_freq_aware(
        customer_id=int(customer_id),
        df_source=df,
        rfm_df=rfm_df,
        last_basket_df=last_basket_df,
        wv=w2v.wv,
        product_meta=product_meta,
        cust_prod_freq=cust_freq,
        topn=int(topk),
        per_anchor_candidates=rec_cfg["per_anchor_candidates"],
        min_support=int(min_support),
        n_top_fav=rec_cfg["n_top_fav"],
        min_fav_count=rec_cfg["min_fav_count"],
        fav_anchor_weight=rec_cfg["fav_anchor_weight"],
    )

    if recs is None or recs.empty:
        st.warning("No recommendations (cold start / filtered out).")
        st.stop()

    if hide_free and "avg_price" in recs.columns:
        recs = recs[recs["avg_price"] > 0].copy()

    if show_reason:
        anchors = []
        anchors.extend(get_customer_last_basket(int(customer_id), last_basket_df))
        anchors.extend(get_top_frequent_items(int(customer_id), cust_freq, n_top=3, min_count=2))
        anchors = list(dict.fromkeys([str(a) for a in anchors]))
        recs = explain_recommendations(recs, w2v.wv, anchors)

    # sort
    if sort_by in recs.columns:
        recs = recs.sort_values(sort_by, ascending=not sort_desc)

    st.subheader("Recommendations")
    st.dataframe(recs, use_container_width=True, hide_index=True)

    st.download_button(
        "Download CSV",
        data=recs.to_csv(index=False).encode("utf-8"),
        file_name=f"recs_customer_{int(customer_id)}.csv",
        mime="text/csv",
    )

    with st.expander("Debug: Similar items from a chosen anchor", expanded=False):
        anchor = st.selectbox("Pick an anchor item", options=recs["StockCode"].astype(str).tolist())
        if anchor and anchor in w2v.wv:
            st.write(w2v.wv.most_similar(anchor, topn=20))
        else:
            st.write("Anchor not in vocabulary.")
