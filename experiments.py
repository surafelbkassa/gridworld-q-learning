"""Multi-seed experiments: baseline, one-factor-at-a-time sweeps, random baseline.
Run:  python experiments.py      (~20 s)  -> results/results_table.md, results.csv,
                                              comparison.png
Uses the harder 8x8 maze so differences between settings are visible."""
import csv
import os
import warnings

import numpy as np

from agent import QLearningAgent
from environment import MAZE_8x8, GridWorld
from evaluate import evaluate_policy
from train import train_agent

warnings.filterwarnings("ignore", message="Mean of empty slice")

SEEDS = list(range(10))
EVAL_EPISODES = 100
BASE = dict(alpha=0.1, gamma=0.99, episodes=2000, epsilon_decay=0.995)


def run(cfg):
    """Train once per seed, evaluate greedily; return per-seed metric dicts."""
    out = []
    for seed in SEEDS:
        env = GridWorld(**MAZE_8x8)
        agent = QLearningAgent(env.rows, env.cols, env.actions, cfg["alpha"],
                               cfg["gamma"], 1.0, 0.05, cfg["epsilon_decay"], seed=seed)
        train_agent(env, agent, cfg["episodes"])
        out.append(evaluate_policy(env, agent, EVAL_EPISODES))
    return out


def summarize(rows):
    return {
        "success": np.mean([r["success_rate"] for r in rows]),
        "success_sd": np.std([r["success_rate"] for r in rows]),
        "ret": np.mean([r["avg_return"] for r in rows]),
        "ret_sd": np.std([r["avg_return"] for r in rows]),
        "steps": np.nanmean([r["avg_steps"] for r in rows]),
        "n_success": np.mean([r["n_success"] for r in rows]),
        "full": sum(r["success_rate"] == 100 for r in rows),
    }


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs("results", exist_ok=True)
    configs = [("BASELINE", BASE)]
    for k, vals in [("alpha", (0.001, 0.01, 0.05, 0.5, 1.0)),
                    ("gamma", (0.1, 0.5, 0.9, 0.95)),
                    ("epsilon_decay", (0.95, 0.99, 0.999)),
                    ("episodes", (10, 25, 50, 100, 300, 1000))]:
        for v in vals:
            configs.append((f"{k}={v}", {**BASE, k: v}))   # change ONE factor

    results = [(n, c, summarize(run(c))) for n, c in configs]

    # random-action baseline: same env, same eval episodes and step limit
    env = GridWorld(**MAZE_8x8)
    rand_rows = [evaluate_policy(env, None, EVAL_EPISODES, True, seed=s) for s in SEEDS]
    rand = summarize(rand_rows)
    results.append(("RANDOM BASELINE", None, rand))

    def f(x):
        return "n/a" if np.isnan(x) else f"{x:.1f}"

    lines = [f"Eval: {EVAL_EPISODES} greedy episodes per agent; {len(SEEDS)} training seeds; "
             "means over seeds.\n",
             "| Config | Success % (±sd) | Avg return (±sd) | Avg steps to goal | "
             "Successful eps (of 100) | Seeds at 100% |", "|---|---|---|---|---|---|"]
    with open("results/results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "success_rate", "success_sd", "avg_return", "return_sd",
                    "avg_steps", "avg_n_success", "seeds_at_100"])
        for n, _, s in results:
            lines.append(f"| {n} | {s['success']:.1f} (±{s['success_sd']:.1f}) | "
                         f"{s['ret']:.1f} (±{s['ret_sd']:.1f}) | {f(s['steps'])} | "
                         f"{s['n_success']:.1f} | {s['full']}/{len(SEEDS)} |")
            w.writerow([n, s["success"], s["success_sd"], s["ret"], s["ret_sd"],
                        s["steps"], s["n_success"], s["full"]])
    open("results/results_table.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    names = [r[0] for r in results]
    colors = ["tab:green" if n == "BASELINE" else "tab:red" if n.startswith("RANDOM")
              else "tab:blue" for n in names]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].bar(range(len(names)), [r[2]["success"] for r in results],
              yerr=[r[2]["success_sd"] for r in results], color=colors, capsize=2)
    ax[0].set_ylabel("Success rate (%)"); ax[0].set_title("Success rate")
    ax[1].bar(range(len(names)),
              [0 if np.isnan(r[2]["steps"]) else r[2]["steps"] for r in results], color=colors)
    ax[1].set_ylabel("Avg steps (successful episodes)"); ax[1].set_title("Route length")
    for a in ax:
        a.set_xticks(range(len(names)))
        a.set_xticklabels(names, rotation=75, ha="right", fontsize=8)
    plt.tight_layout()
    plt.savefig("results/comparison.png", dpi=150)
