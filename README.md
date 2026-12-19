# Multi-Armed Bandit for the Cold-User Problem — v2

Cluster existing users by taste, treat each cluster as a bandit arm, and let
a bandit learn which cluster a brand-new (cold) user belongs to from their
first few ratings. MovieLens (ml-latest-small), 5 taste clusters.

Original write-up: https://towardsdatascience.com/solving-cold-user-problem-for-recommendation-system-using-multi-armed-bandit-d36e42fe8d44

![How it works](results/how_it_works.svg)

![Cluster taste profiles](results/cluster_taste_profiles.svg)

## Results (honest version)

427 training users, 183 held-out cold users, 1,297 movies, horizon = first
20 recommendations, 5 seeds, 850 episodes per policy. Reward = rating / 5.

| Policy | Cum. reward @5 | @10 | @20 | Mean reward |
|---|---|---|---|---|
| Oracle (best possible) | 4.867 | 9.511 | 18.060 | 0.903 |
| Popularity baseline | 4.095 | 8.151 | 15.898 | 0.795 |
| Epsilon-greedy (ε=0.1) | 4.051 | 8.115 | 15.895 | 0.795 |
| Thompson sampling | 4.064 | 8.072 | 15.847 | 0.792 |
| UCB1 | 4.051 | 8.066 | 15.833 | 0.792 |
| Random arm | 4.068 | 8.063 | 15.812 | 0.791 |

![Cumulative reward](results/cumulative_reward.svg)

![Oracle gap](results/oracle_gap.svg)

**Finding:** with a correct evaluation, the bandits beat random arm
selection but only *tie* the popularity baseline over 20 recommendations.
The oracle gap (18.06 vs ~15.9) shows the headroom is not in choosing the
cluster — cluster centroids share the same beloved movies (Shawshank,
Godfather, Casablanca appear near the top of most clusters) — it is in
item-level personalisation within/across clusters. That points to the v3
direction: contextual bandits (item features + revealed ratings as
context), slate recommendations, and active elicitation of maximally
informative onboarding movies.

Caveat: offline simulation can only reveal rewards for movies the user
actually rated, so absolute reward levels are optimistic vs live traffic.
All policies face identical candidate pools, so comparisons are fair.

## What was fixed from v1

1. **Epsilon-greedy off-by-one:** it updated the newly picked arm with the
   previous movie's reward, and crashed on the first call
   (`last_reward=None`).
2. **Thompson reward-scale mismatch:** `alpha += reward` with reward
   normalised to [0, 1], but `beta += 5 - reward` assuming 0–5 ratings.
3. **UCB scalar state:** mean/delta were scalars overwritten each step
   instead of per-arm arrays; it also returned an arm index while the
   other policies returned a movie id. All policies now share one
   interface: `select_arm()` / `update(arm, reward)`.
4. **Repeated recommendations:** the line removing a recommended movie
   was commented out, so argmax could return the same film every pull.
5. **Train/test leakage:** matrix factorisation was trained on all users
   before splitting, so the "cold" user was in training; missing ratings
   were filled with 0 (a 0-star rating). v2 splits by user before fitting
   anything and centres on item means.
6. **No statistical power:** v1 ran T=5 steps, N=2 runs, ~1 test user.
   v2 runs 183 cold users × 5 seeds with standard errors.

Each bug has a regression test in `tests/test_bandits.py`.

## Run it

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 run_experiment.py   # writes results/results.csv, summary.json, plot
```

Data: MovieLens ml-latest-small (`data/ratings.csv`, `data/movies.csv`; in the GitHub repo these already live in `project/src/` and are reused from there).
