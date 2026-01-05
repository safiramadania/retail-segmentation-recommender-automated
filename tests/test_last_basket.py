import pandas as pd
from retail_recsys.models.recommend import build_last_basket_per_customer

def test_last_basket_is_invoice_level():
    df = pd.DataFrame({
        "CustomerID":[1,1,1,1],
        "InvoiceNo":["A","A","B","B"],
        "InvoiceDate":["2020-01-01","2020-01-01","2020-01-10","2020-01-10"],
        "StockCode":["X","Y","Z","W"],
    })
    lb = build_last_basket_per_customer(df)
    basket = lb[lb.CustomerID==1]["last_basket"].iloc[0]
    assert set(basket) == {"Z","W"}  
