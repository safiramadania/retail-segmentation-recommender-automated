# Retail Segmentation & Product Recommender — Automated Pipeline (v2)

An end-to-end, reproducible pipeline for **customer segmentation (RFM + KMeans)** and **product recommendation (Word2Vec + frequency-aware personalization)** using retail transaction data.

This repository is the **automated / production-ish version (v2)** of my previous capstone project (v1), which was primarily notebook-based (EDA, experimentation, and prototyping).

- **v1 (Notebook / Research):** exploratory analysis and model prototyping in notebooks  
- **v2 (This repo – Automated Pipeline):** reproducible CLI pipeline + YAML configs + exported artifacts + unit tests + CI
  
### **v1 repository:** https://github.com/safiramadania/capstone-retail-segmentation-recommender
---

## Why this “v2” exists (what’s different from v1)

In **v1**, I focused on exploration and prototyping in notebooks (EDA, trial-and-error, storytelling).

In **v2 (this repo)**, I turned that work into something closer to a real workflow:
- ✅ Modular code under `src/`
- ✅ CLI commands to run the pipeline from scratch
- ✅ YAML configs (no hardcoded paths/params)
- ✅ Exported artifacts (models + helper tables)
- ✅ Unit tests + CI (GitHub Actions)

If you want to *read the narrative*, check **v1**.  
If you want to *run the pipeline*, this **v2** is the one.

---

## What this project does

### 1) Customer Segmentation (RFM → KMeans)
**RFM features per customer**
- **Recency**: days since last purchase (snapshot = max date + 1 day)
- **Frequency**: number of unique invoices
- **Monetary**: total revenue

Then:
- `log1p` transform for Frequency & Monetary
- Standard scaling
- **KMeans clustering** (default `k=5`)
- Profiling output: average R/F/M + customer share + revenue share per cluster

### 2) Product Recommendation (Word2Vec + “freq-aware” logic)
**Word2Vec training**
- Each invoice is a “sentence”
- Each product `StockCode` is a “word”
- Word2Vec learns item-to-item similarity from co-purchase patterns

**Frequency-aware recommender**
- Anchors = **last basket** + **top frequent items**
- Frequent favorites get higher weight (`fav_anchor_weight`)
- Candidate scoring uses: `max(similarity × weight)` across anchors
- Filters:
  - excludes items already purchased
  - excludes free items (`avg_price == 0`)
  - excludes low-support items (`n_trans < min_support`)

### 3) Offline Evaluation (HitRate@K + baseline)
Uses a **next-basket** evaluation per customer:
- History = all invoices except the last one
- Test = last invoice
- HitRate@K = 1 if any test item appears in Top-K recommendations

Baseline:
- **Most Popular** items from history

> Important: helper tables (RFM, last basket, freq) are built from **history only** to avoid leakage.

---

## Quickstart (Windows)

> Recommended Python: **3.11** (project targets `>=3.10,<3.12`)

### 1) Create & activate venv:
```bat
py -3.11 -m venv .venv
.\.venv\Scripts\activate
python -m pip install -U pip
```
### 2) install
```bat
pip install -e ".[dev,data,demo]"
```
### 3) Run end-to-end:
```bat
retail-recsys download-data
retail-recsys make-dataset
retail-recsys train-segmentation
retail-recsys train-recommender
retail-recsys eval --k 10
retail-recsys recommend -c 12346 -k 10
```
---
## Streamlit Demo

This project includes an interactive Streamlit app to explore:
- Customer **cluster** overview (segmentation result)
- Top-K **product recommendations** (Word2Vec + frequency-aware logic)
- Basic **explanations** (recommended because similar to items in last basket / frequent items)
- Filters (Top-K, min support, sorting) + CSV download

Run the demo:

```bat
streamlit run src/retail_recsys/serving/streamlit_app.py
```
---
## Outputs
<img width="943" height="281" alt="image" src="https://github.com/user-attachments/assets/ebf1a65b-7787-4459-a242-093e1c18f8d9" />

Generated artifacts (not committed):

- `data/processed/transactions.parquet`
- `artifacts/segmentation/` → `kmeans.joblib`, `scaler.joblib`, `rfm_with_cluster.parquet`
- `artifacts/recommender/` → `w2v.model`, `product_meta.parquet`, `last_basket.parquet`, `cust_prod_freq.parquet`
- `reports/segmentation/` → `k_search_metrics.csv`, `cluster_profile.csv`
- `reports/recommender/` → `training_summary.json`
---
## Repo structure

```text
.
├─ .github/
│  └─ workflows/
│     └─ ci.yml
├─ configs/
│  ├─ data.yaml
│  ├─ segmentation.yaml
│  └─ recommender.yaml
├─ src/
│  └─ retail_recsys/
│     ├─ cli.py
|     ├─ __init__.py
│     ├─ data/
│     │  ├─ __init__.py
│     │  └─ make_dataset.py
│     ├─ evaluation/
│     │  ├─ __init__.py
│     │  └─ evaluation.py
│     ├─ features/
│     │  ├─ __init__.py
│     │  └─ rfm.py
│     ├─ models/
│     │  ├─ __init__.py
│     │  ├─ segmentation.py
│     │  ├─ word2vec.py
│     │  └─ recommend.py
│     └─ serving/
│        ├─ __init__.py
│        └─ streamlit_app.py
├─ tests/
│  ├─ test_last_basket.py
│  └─ test_rfm.py
├─ .gitignore
├─ Makefile
├─ pyproject.toml
└─ README.md
```
---
## Author

Safira Madania  
- GitHub: https://github.com/safiramadania  
- LinkedIn: https://www.linkedin.com/in/safira-madania/
