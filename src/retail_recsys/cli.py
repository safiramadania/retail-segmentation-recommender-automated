from __future__ import annotations

from pathlib import Path
import json
import typer
import pandas as pd
import yaml
import joblib

from retail_recsys.data.make_dataset import clean_online_retail
from retail_recsys.features.rfm import build_rfm, add_log_features
from retail_recsys.models.segmentation import scale_features, kmeans_metrics, fit_kmeans_and_profile
from retail_recsys.models.word2vec import build_sentences, train_word2vec, save_word2vec, load_word2vec
from retail_recsys.models.recommend import (
    build_product_meta,
    build_customer_product_frequency,
    build_last_basket_per_customer,
    recommend_for_customer_freq_aware,
)
from retail_recsys.evaluation.evaluation import offline_hitrate_at_k, recommend_most_popular

app = typer.Typer(add_completion=False)


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path.resolve()}")

    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if cfg is None:
        raise ValueError(f"Config is empty or invalid YAML: {path.resolve()}")

    return cfg


def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_df(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def write_df(df: pd.DataFrame, path: str | Path, fmt: str = "parquet") -> None:
    path = Path(path)
    ensure_dir(path.parent)
    if fmt == "parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)

@app.command("download-data")
def download_data(config: str = "configs/data.yaml"):

    cfg = load_yaml(config)
    raw = cfg["raw"]
    out_path = Path(raw["output_path"])
    ensure_dir(out_path.parent)

    source = raw.get("source", "gdrive")
    if source == "local":
        typer.echo("raw.source=local -> skip download.")
        raise typer.Exit()

    file_id = raw.get("gdrive_file_id")
    if not file_id or "PASTE" in str(file_id):
        raise typer.BadParameter("Isi raw.gdrive_file_id di configs/data.yaml")

    try:
        import gdown
    except ImportError as e:
        raise typer.BadParameter("Install gdown dulu: pip install gdown (atau pip install -e .[data])") from e

    url = f"https://drive.google.com/uc?id={file_id}"
    typer.echo(f"Downloading -> {out_path}")
    gdown.download(url, str(out_path), quiet=False)
    typer.echo("Done.")

@app.command("make-dataset")
def make_dataset(config: str = "configs/data.yaml"):
    cfg = load_yaml(config)
    raw_path = cfg["raw"]["output_path"]
    out_path = cfg["processed"]["output_path"]
    out_fmt = cfg["processed"].get("format", "parquet")

    df = read_df(raw_path)
    clean = clean_online_retail(df)

    write_df(clean, out_path, fmt=out_fmt)
    typer.echo(f"Saved processed -> {out_path} (rows={len(clean):,})")


@app.command("train-segmentation")
def train_segmentation(config: str = "configs/segmentation.yaml"):
    cfg = load_yaml(config)
    data_path = cfg["data_path"]
    art_dir = ensure_dir(cfg["artifacts_dir"])
    out_dir = ensure_dir(cfg["outputs_dir"])

    df = read_df(data_path)
    rfm = build_rfm(df)
    rfm_log = add_log_features(rfm)

    X, scaler = scale_features(rfm_log)

    kmin = cfg["kmeans"]["k_search"]["k_min"]
    kmax = cfg["kmeans"]["k_search"]["k_max"]
    metrics = kmeans_metrics(X, k_min=kmin, k_max=kmax, seed=cfg["kmeans"]["seed"])
    metrics.to_csv(out_dir / "k_search_metrics.csv", index=False)

    km, labeled, profile = fit_kmeans_and_profile(
        rfm_log,
        X,
        k=cfg["kmeans"]["k"],
        seed=cfg["kmeans"]["seed"],
    )

    labeled.to_csv(out_dir / "rfm_with_cluster.csv", index=False)
    profile.to_csv(out_dir / "cluster_profile.csv", index=False)

    joblib.dump(km, art_dir / "kmeans.joblib")
    joblib.dump(scaler, art_dir / "scaler.joblib")
    labeled.to_parquet(art_dir / "rfm_with_cluster.parquet", index=False)

    (art_dir / "meta.json").write_text(
        json.dumps({"k": cfg["kmeans"]["k"], "features": ["Recency", "F_log", "M_log"]}, indent=2),
        encoding="utf-8",
    )

    typer.echo(f"Saved segmentation artifacts -> {art_dir}")
    typer.echo(f"Saved reports -> {out_dir}")


@app.command("train-recommender")
def train_recommender(config: str = "configs/recommender.yaml"):
    cfg = load_yaml(config)
    data_path = cfg["data_path"]
    art_dir = ensure_dir(cfg["artifacts_dir"])
    out_dir = ensure_dir(cfg["outputs_dir"])

    df = read_df(data_path)
    df["StockCode"] = df["StockCode"].astype(str)

    sentences = build_sentences(
        df,
        min_items_per_invoice=cfg["w2v"].get("min_items_per_invoice", 2),
        dedup_within_invoice=cfg["w2v"].get("dedup_within_invoice", False),
    )

    model = train_word2vec(
        sentences,
        vector_size=cfg["w2v"]["vector_size"],
        window=cfg["w2v"]["window"],
        min_count=cfg["w2v"]["min_count"],
        workers=cfg["w2v"]["workers"],
        sg=cfg["w2v"]["sg"],
        negative=cfg["w2v"]["negative"],
        epochs=cfg["w2v"]["epochs"],
        seed=cfg["w2v"]["seed"],
    )
    save_word2vec(model, art_dir / "w2v.model")

    product_meta = build_product_meta(df)
    product_meta.reset_index().to_parquet(art_dir / "product_meta.parquet", index=False)

    last_basket = build_last_basket_per_customer(df)
    last_basket.to_parquet(art_dir / "last_basket.parquet", index=False)

    cust_freq = build_customer_product_frequency(df)
    cust_freq.to_parquet(art_dir / "cust_prod_freq.parquet", index=False)

    (out_dir / "training_summary.json").write_text(
        json.dumps({"n_sentences": len(sentences), "n_unique_items": int(df["StockCode"].nunique())}, indent=2),
        encoding="utf-8",
    )

    typer.echo(f"Saved recommender artifacts -> {art_dir}")
    typer.echo(f"Saved reports -> {out_dir}")

@app.command("recommend")
def recommend(
    customer_id: int = typer.Option(..., "--customer-id", "-c"),
    k: int = typer.Option(10, "--k", "-k"),
    config: str = typer.Option("configs/recommender.yaml", "--config"),
    save_csv: str | None = typer.Option(None, "--save-csv"),
):

    cfg = load_yaml(config)

    # Load processed transactions
    df = read_df(cfg["data_path"])
    df["StockCode"] = df["StockCode"].astype(str)

    # Load segmentation artifact (cluster per customer)
    seg_art = Path(cfg["segmentation"]["artifacts_dir"])
    rfm_df_path = seg_art / "rfm_with_cluster.parquet"
    if not rfm_df_path.exists():
        raise FileNotFoundError(
            f"Missing segmentation artifact: {rfm_df_path}. Run: retail-recsys train-segmentation"
        )
    rfm_df = pd.read_parquet(rfm_df_path)

    # Load recommender artifacts
    art_dir = Path(cfg["artifacts_dir"])
    w2v_path = art_dir / "w2v.model"
    if not w2v_path.exists():
        raise FileNotFoundError(
            f"Missing recommender artifact: {w2v_path}. Run: retail-recsys train-recommender"
        )

    w2v = load_word2vec(w2v_path)
    product_meta = pd.read_parquet(art_dir / "product_meta.parquet").set_index("StockCode")
    last_basket_df = pd.read_parquet(art_dir / "last_basket.parquet")
    cust_freq = pd.read_parquet(art_dir / "cust_prod_freq.parquet")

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
        typer.echo("No recommendations (cold start / filtered out).")
        raise typer.Exit(code=0)

    typer.echo(recs.to_string(index=False))

    if save_csv:
        out_path = Path(save_csv)
        ensure_dir(out_path.parent)
        recs.to_csv(out_path, index=False)
        typer.echo(f"\nSaved -> {out_path}")

@app.command("eval")
def eval_recommender(k: int = typer.Option(10, "--k"), config: str = "configs/recommender.yaml"):
    cfg = load_yaml(config)
    df = read_df(cfg["data_path"])
    df["StockCode"] = df["StockCode"].astype(str)

    seg_art = Path(cfg["segmentation"]["artifacts_dir"])
    kmeans_model = joblib.load(seg_art / "kmeans.joblib")
    scaler = joblib.load(seg_art / "scaler.joblib")

    art_dir = Path(cfg["artifacts_dir"])
    w2v = load_word2vec(art_dir / "w2v.model")
    product_meta = pd.read_parquet(art_dir / "product_meta.parquet").set_index("StockCode")

    rec_cfg = cfg["recs"]
    rec_kwargs = dict(
        per_anchor_candidates=rec_cfg["per_anchor_candidates"],
        min_support=rec_cfg["min_support"],
        n_top_fav=rec_cfg["n_top_fav"],
        min_fav_count=rec_cfg["min_fav_count"],
        fav_anchor_weight=rec_cfg["fav_anchor_weight"],
    )

    hit_model = offline_hitrate_at_k(
        df=df,
        product_meta=product_meta,
        kmeans_model=kmeans_model,
        scaler=scaler,
        k=k,
        wv=w2v.wv,
        rec_kwargs=rec_kwargs,
    )

    hit_pop = offline_hitrate_at_k(
        df=df,
        product_meta=product_meta,
        kmeans_model=kmeans_model,
        scaler=scaler,
        k=k,
        baseline_fn=recommend_most_popular,
    )

    typer.echo(f"HitRate@{k} Word2Vec:     {hit_model:.4f}")
    typer.echo(f"HitRate@{k} MostPopular: {hit_pop:.4f}")


if __name__ == "__main__":
    app()
