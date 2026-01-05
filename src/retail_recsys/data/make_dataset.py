from __future__ import annotations
import pandas as pd


def clean_online_retail(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # types
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")

    # cancel flag
    df["IsCancel"] = df["InvoiceNo"].str.startswith("C", na=False)

    # drop missing customer
    df = df[df["CustomerID"].notna()].copy()

    # drop duplicates
    df = df.drop_duplicates()

    # revenue
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]

    # filters 
    df = df[~df["IsCancel"]]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] >= 0)]

    # normalize CustomerID type
    df["CustomerID"] = df["CustomerID"].astype("Int64")

    return df
