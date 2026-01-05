from __future__ import annotations
from pathlib import Path
import pandas as pd
import streamlit as st
import yaml
import joblib

from retail_recsys.models.word2vec import load_word2vec
from retail_recsys.models.recommend import recommend_for_customer_freq_aware

def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

st.title("Retail Segmentation + Recommender Demo")

cfg = load_yaml("configs/recommender.yaml")
df = pd.read_parquet(cfg["data_path"])
df["StockCode"] = df["StockCode"].astype(str)

seg_art = Path(cfg["segmentation"]["artifacts_dir"])
rfm_df = pd.read_parquet(seg_art / "rfm_with_cluster.parquet")

art_dir = Path(cfg["artifacts_dir"])
w2v = load_word2vec(art_dir / "w2v.model")
product_meta = pd.read_parquet(art_dir / "product_meta.parquet").set_index("StockCode")
last_basket_df = pd.read_parquet(art_dir / "last_basket.parquet")
cust_freq = pd.read_parquet(art_dir / "cust_prod_freq.parquet")

customer_id = st.number_input("Customer ID", min_value=0, value=12346, step=1)
k = st.slider("Top-K", 5, 20, 10)

if st.button("Recommend"):
    rec_cfg = cfg["recs"]
    recs = recommend_for_customer_freq_aware(
        customer_id=int(customer_id),
        df_source=df,
        rfm_df=rfm_df,
        last_basket_df=last_basket_df,
        wv=w2v.wv,
        product_meta=product_meta,
        cust_prod_freq=cust_freq,
        topn=int(k),
        per_anchor_candidates=rec_cfg["per_anchor_candidates"],
        min_support=rec_cfg["min_support"],
        n_top_fav=rec_cfg["n_top_fav"],
        min_fav_count=rec_cfg["min_fav_count"],
        fav_anchor_weight=rec_cfg["fav_anchor_weight"],
    )

    if recs is None or recs.empty:
        st.warning("No recommendations.")
    else:
        st.dataframe(recs)
