"""Data loading, leakage-free user split, and taste-cluster construction.

v1 trained matrix factorisation on *all* users and only then split the
predicted matrix, so the "cold" test user was already in training, and it
filled missing ratings with 0 (treating "not rated" as a 0-star rating).

Here the split is by user, before anything is fit: clusters, item means and
popularity are computed from training users only. Held-out users are the
simulated cold users and are never seen during fitting.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    ratings: pd.DataFrame
    movies: pd.DataFrame
    item_ids: np.ndarray          # movieIds kept after the popularity filter
    item_index: dict[int, int]    # movieId -> column
    train_users: np.ndarray
    test_users: np.ndarray
    # cluster_centroids[k, j] = shrunk mean rating of item j in cluster k
    cluster_centroids: np.ndarray
    global_item_mean: np.ndarray  # shrunk mean rating per item (train only)
    item_popularity: np.ndarray   # train rating count per item


def _kmeans(X: np.ndarray, k: int, rng: np.random.Generator,
            n_init: int = 4, max_iter: int = 100) -> np.ndarray:
    """Small deterministic KMeans (k-means++ seeding), numpy only."""
    best_labels, best_inertia = None, np.inf
    n = X.shape[0]
    for _ in range(n_init):
        centers = [X[rng.integers(n)]]
        for _ in range(1, k):
            d2 = np.min(((X[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
            probs = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1 / n)
            centers.append(X[rng.choice(n, p=probs)])
        centers = np.array(centers)
        labels = np.zeros(n, dtype=int)
        for _ in range(max_iter):
            dists = ((X[:, None, :] - centers[None]) ** 2).sum(-1)
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels):
                labels = new_labels
                break
            labels = new_labels
            for j in range(k):
                members = X[labels == j]
                if len(members):
                    centers[j] = members.mean(axis=0)
        inertia = float(((X - centers[labels]) ** 2).sum())
        if inertia < best_inertia:
            best_labels, best_inertia = labels.copy(), inertia
    return best_labels


def load_dataset(data_dir: str | Path, *, n_clusters: int = 10,
                 min_item_ratings: int = 20, test_fraction: float = 0.3,
                 seed: int = 42, shrinkage: float = 10.0) -> Dataset:
    data_dir = Path(data_dir)
    ratings = pd.read_csv(data_dir / "ratings.csv")
    movies = pd.read_csv(data_dir / "movies.csv")
    rng = np.random.default_rng(seed)

    # Keep items with enough ratings for a stable centroid estimate.
    counts = ratings.groupby("movieId").size()
    item_ids = np.sort(counts[counts >= min_item_ratings].index.to_numpy())
    item_index = {int(m): j for j, m in enumerate(item_ids)}
    ratings = ratings[ratings["movieId"].isin(item_index)].copy()

    # Split USERS before fitting anything (the leakage fix).
    users = np.sort(ratings["userId"].unique())
    rng.shuffle(users)
    n_test = int(round(len(users) * test_fraction))
    test_users, train_users = np.sort(users[:n_test]), np.sort(users[n_test:])

    train = ratings[ratings["userId"].isin(train_users)]
    n_items = len(item_ids)

    # Global (train-only) shrunk item means + popularity.
    global_mean = float(train["rating"].mean())
    item_sum = np.zeros(n_items)
    item_cnt = np.zeros(n_items)
    cols = train["movieId"].map(item_index).to_numpy()
    np.add.at(item_sum, cols, train["rating"].to_numpy())
    np.add.at(item_cnt, cols, 1)
    global_item_mean = (item_sum + shrinkage * global_mean) / (item_cnt + shrinkage)

    # User vectors for clustering: ratings centred on the item mean,
    # missing = 0 (= "average for this item", not a 0-star rating).
    user_row = {int(u): i for i, u in enumerate(train_users)}
    X = np.zeros((len(train_users), n_items))
    rows = train["userId"].map(user_row).to_numpy()
    X[rows, cols] = train["rating"].to_numpy() - global_item_mean[cols]
    # SVD embedding so clustering is not dominated by sparsity.
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    emb = U[:, :32] * S[:32]
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-9)

    labels = _kmeans(emb, n_clusters, rng)

    # Cluster centroids in item space: shrunk mean rating per item.
    centroids = np.tile(global_item_mean, (n_clusters, 1))
    for k in range(n_clusters):
        members = train_users[labels == k]
        sub = train[train["userId"].isin(members)]
        s = np.zeros(n_items)
        c = np.zeros(n_items)
        sub_cols = sub["movieId"].map(item_index).to_numpy()
        np.add.at(s, sub_cols, sub["rating"].to_numpy())
        np.add.at(c, sub_cols, 1)
        centroids[k] = (s + shrinkage * global_item_mean) / (c + shrinkage)

    return Dataset(
        ratings=ratings, movies=movies, item_ids=item_ids,
        item_index=item_index, train_users=train_users, test_users=test_users,
        cluster_centroids=centroids, global_item_mean=global_item_mean,
        item_popularity=item_cnt,
    )
