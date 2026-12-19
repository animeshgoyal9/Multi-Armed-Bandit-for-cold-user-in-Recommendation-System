"""Offline cold-user simulation and evaluation.

Each held-out user is a cold user. Their rated movies form the candidate
pool; at every step a policy picks a taste cluster (arm), the system
recommends the highest-centroid movie still in the pool, the user's true
rating is revealed as reward = rating / 5, the movie is removed (no
repeats -- v1 could recommend the same movie every pull), and the policy
updates on exactly that reward.

Known limitation of offline simulation: rewards are only observable for
movies the user actually rated, so absolute reward levels are optimistic
relative to live traffic. Comparisons between policies on the same pools
are still meaningful, and every policy sees identical pools.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .bandits import POLICIES
from .data import Dataset


def user_pools(ds: Dataset) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """userId -> (item columns, rewards) for held-out users."""
    test = ds.ratings[ds.ratings["userId"].isin(ds.test_users)]
    pools = {}
    for uid, group in test.groupby("userId"):
        cols = group["movieId"].map(ds.item_index).to_numpy()
        rewards = group["rating"].to_numpy() / 5.0
        pools[int(uid)] = (cols, rewards)
    return pools


def run_episode(policy, scores: np.ndarray, cols: np.ndarray,
                rewards: np.ndarray, horizon: int) -> np.ndarray:
    """scores[k, j]: cluster k's score for item j. Returns per-step rewards."""
    remaining = list(range(len(cols)))
    out = []
    for _ in range(min(horizon, len(cols))):
        arm = policy.select_arm()
        # Best remaining movie for the chosen cluster; removed after use.
        best = max(remaining, key=lambda i: scores[arm, cols[i]])
        remaining.remove(best)
        reward = float(rewards[best])
        policy.update(arm, reward)
        out.append(reward)
    return np.array(out)


def run_popularity(ds: Dataset, cols, rewards, horizon: int) -> np.ndarray:
    order = np.argsort(-ds.global_item_mean[cols])
    return rewards[order[:horizon]]


def run_oracle(cols, rewards, horizon: int) -> np.ndarray:
    return np.sort(rewards)[::-1][:horizon]


def evaluate(ds: Dataset, *, horizon: int = 20, n_seeds: int = 5,
             max_users: int | None = None, base_seed: int = 0) -> pd.DataFrame:
    """Per-policy mean reward by step, averaged over users and seeds."""
    pools = user_pools(ds)
    user_ids = sorted(pools)
    # Only users who can fill the horizon, so step t means the same thing
    # for every user in the average.
    user_ids = [u for u in user_ids if len(pools[u][0]) >= horizon]
    if max_users:
        user_ids = user_ids[:max_users]
    n_arms = ds.cluster_centroids.shape[0]

    rows = []
    for name in [*POLICIES, "popularity", "oracle"]:
        curves = []
        for seed in range(n_seeds):
            for uid in user_ids:
                cols, rewards = pools[uid]
                if name == "popularity":
                    curve = run_popularity(ds, cols, rewards, horizon)
                elif name == "oracle":
                    curve = run_oracle(cols, rewards, horizon)
                else:
                    rng = np.random.default_rng(base_seed + seed * 100_003 + uid)
                    policy = POLICIES[name](n_arms, rng)
                    curve = run_episode(policy, ds.cluster_centroids,
                                        cols, rewards, horizon)
                curves.append(curve)
        curves = np.array(curves)
        for step in range(horizon):
            rows.append({
                "policy": name,
                "step": step + 1,
                "mean_reward": float(curves[:, step].mean()),
                "cum_reward": float(curves[:, :step + 1].sum(axis=1).mean()),
                "cum_reward_se": float(
                    curves[:, :step + 1].sum(axis=1).std(ddof=1)
                    / np.sqrt(len(curves))),
                "n_episodes": len(curves),
            })
    return pd.DataFrame(rows)
