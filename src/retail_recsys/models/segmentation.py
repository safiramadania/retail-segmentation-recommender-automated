from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


FEATURES = ["Recency", "F_log", "M_log"]


def scale_features(rfm_log: pd.DataFrame, features=FEATURES):
    scaler = StandardScaler()
    X = scaler.fit_transform(rfm_log[features])
    return X, scaler


def kmeans_metrics(X_scaled: np.ndarray, k_min: int = 2, k_max: int = 8, seed: int = 42) -> pd.DataFrame:
    rows = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=seed, n_init=10, max_iter=300)
        labels = km.fit_predict(X_scaled)

        rows.append(
            {
                "K": k,
                "inertia": float(km.inertia_),
                "silhouette": float(silhouette_score(X_scaled, labels)),
                "davies_bouldin": float(davies_bouldin_score(X_scaled, labels)),
                "calinski_harabasz": float(calinski_harabasz_score(X_scaled, labels)),
            }
        )
    return pd.DataFrame(rows)


def fit_kmeans_and_profile(rfm_log: pd.DataFrame, X_scaled: np.ndarray, k: int = 5, seed: int = 42):
    km = KMeans(n_clusters=k, random_state=seed, n_init=10, max_iter=300)
    labels = km.fit_predict(X_scaled)

    out = rfm_log.copy()
    out["cluster"] = labels

    profile = (
        out.groupby("cluster")
        .agg(
            avg_recency=("Recency", "mean"),
            avg_frequency=("Frequency", "mean"),
            avg_monetary=("Monetary", "mean"),
            n_customers=("CustomerID", "nunique"),
            total_revenue=("Monetary", "sum"),
        )
        .reset_index()
    )

    profile["customer_pct"] = profile["n_customers"] / profile["n_customers"].sum()
    profile["revenue_pct"] = profile["total_revenue"] / profile["total_revenue"].sum()
    profile = profile.sort_values("avg_monetary", ascending=False)

    return km, out, profile
