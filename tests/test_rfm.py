import pandas as pd
from retail_recsys.features.rfm import build_rfm, add_log_features

def test_build_rfm_basic():
    df = pd.DataFrame({
        "CustomerID":[1,1,2],
        "InvoiceNo":["A","B","C"],
        "InvoiceDate":["2020-01-01","2020-01-10","2020-01-05"],
        "Revenue":[10,20,5],
    })
    rfm = build_rfm(df)
    assert set(rfm.columns) >= {"CustomerID","Recency","Frequency","Monetary"}
    assert rfm.loc[rfm.CustomerID==1,"Frequency"].iloc[0] == 2
    rfm_log = add_log_features(rfm)
    assert "F_log" in rfm_log.columns and "M_log" in rfm_log.columns
