from __future__ import annotations
import pandas as pd
import numpy as np


def build_rfm(df: pd.DataFrame, snapshot_date: pd.Timestamp | None = None) -> pd.DataFrame:
    d = df.copy()
    d["InvoiceDate"] = pd.to_datetime(d["InvoiceDate"])

    if snapshot_date is None:
        snapshot_date = d["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = (
        d.groupby("CustomerID")
        .agg(
            LastPurchaseDate=("InvoiceDate", "max"),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("Revenue", "sum"),
        )
        .reset_index()
    )
    rfm["Recency"] = (snapshot_date - rfm["LastPurchaseDate"]).dt.days
    rfm = rfm[["CustomerID", "Recency", "Frequency", "Monetary", "LastPurchaseDate"]]
    return rfm


def add_log_features(rfm: pd.DataFrame) -> pd.DataFrame:
    r = rfm.copy()
    r["F_log"] = np.log1p(r["Frequency"])
    r["M_log"] = np.log1p(r["Monetary"])
    return r
