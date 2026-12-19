"""Run the cold-user evaluation and write results/ (CSV, JSON, plot)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mab_cold_user import evaluate, load_dataset

ROOT = Path(__file__).parent
HORIZON = 20
N_SEEDS = 5


def main() -> None:
    data_dir = ROOT / "data"
    if not (data_dir / "ratings.csv").exists():
        # In the GitHub repo the MovieLens CSVs already live in project/src/.
        data_dir = ROOT / "project" / "src"
    ds = load_dataset(data_dir, n_clusters=5, seed=42)
    print(f"train users={len(ds.train_users)}  cold (test) users={len(ds.test_users)}"
          f"  items kept={len(ds.item_ids)}  clusters={ds.cluster_centroids.shape[0]}")

    results = evaluate(ds, horizon=HORIZON, n_seeds=N_SEEDS)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    results.to_csv(out / "results.csv", index=False)

    summary = {}
    for policy, group in results.groupby("policy"):
        at = group.set_index("step")
        summary[policy] = {
            f"cum_reward@{h}": round(float(at.loc[h, "cum_reward"]), 3)
            for h in (5, 10, 20)
        }
        summary[policy]["mean_reward@20"] = round(
            float(at.loc[20, "cum_reward"]) / 20, 3)
    summary["_meta"] = {
        "horizon": HORIZON, "n_seeds": N_SEEDS,
        "n_episodes_per_policy": int(results["n_episodes"].iloc[0]),
        "train_users": int(len(ds.train_users)),
        "cold_users": int(len(ds.test_users)),
        "items": int(len(ds.item_ids)),
        "clusters": int(ds.cluster_centroids.shape[0]),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for policy, group in results.groupby("policy"):
        style = "--" if policy in ("oracle", "popularity") else "-"
        ax.plot(group["step"], group["cum_reward"], style, label=policy)
        ax.fill_between(group["step"],
                        group["cum_reward"] - 1.96 * group["cum_reward_se"],
                        group["cum_reward"] + 1.96 * group["cum_reward_se"],
                        alpha=0.15)
    ax.set_xlabel("Recommendations shown to the cold user")
    ax.set_ylabel("Cumulative reward (rating / 5)")
    ax.set_title("Cold-user bandits: cumulative reward over first 20 recommendations")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "cumulative_reward.png", dpi=150)
    fig.savefig(out / "cumulative_reward.svg")
    print(f"wrote {out}/results.csv, summary.json, cumulative_reward.png")


if __name__ == "__main__":
    main()
