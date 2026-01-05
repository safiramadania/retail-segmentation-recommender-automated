from __future__ import annotations

from pathlib import Path
from typing import List
import pandas as pd
from gensim.models import Word2Vec


def build_sentences(
    df: pd.DataFrame,
    min_items_per_invoice: int = 2,
    dedup_within_invoice: bool = False,
) -> List[List[str]]:

    d = df.copy()
    d["InvoiceNo"] = d["InvoiceNo"].astype(str)
    d["StockCode"] = d["StockCode"].astype(str)

    if "InvoiceDate" in d.columns:
        d["InvoiceDate"] = pd.to_datetime(d["InvoiceDate"], errors="coerce")
        d = d.sort_values(["InvoiceNo", "InvoiceDate"])
    else:
        d = d.sort_values(["InvoiceNo"])

    invoices = d.groupby("InvoiceNo")["StockCode"].apply(list).reset_index(name="Products")
    invoices["n_items"] = invoices["Products"].str.len()

    invoices = invoices[invoices["n_items"] >= min_items_per_invoice].copy()
    sentences = invoices["Products"].tolist()

    if dedup_within_invoice:
        sentences = [list(dict.fromkeys(s)) for s in sentences]

    return sentences


def train_word2vec(
    sentences: List[List[str]],
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 2,
    workers: int = 4,
    sg: int = 1,
    negative: int = 10,
    epochs: int = 30,
    seed: int = 42,
) -> Word2Vec:

    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=workers,
        sg=sg,
        negative=negative,
        epochs=epochs,
        seed=seed,
    )
    return model


def save_word2vec(model: Word2Vec, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(path))


def load_word2vec(path: str | Path) -> Word2Vec:
    return Word2Vec.load(str(path))
