"""Greedy evaluation of a trained Q-table. Run:  python evaluate.py"""
import random

import numpy as np

from agent import QLearningAgent
from environment import GridWorld

EVAL_EPISODES = 100


def evaluate_policy(env, agent, episodes=EVAL_EPISODES, random_policy=False, seed=0):
    """Return the three required metrics (+ counts). Greedy unless random_policy."""
    rng = random.Random(seed)
    returns, success_steps, best_route = [], [], None
    for _ in range(episodes):
        state, total, over = env.reset(), 0, False
        terminated, route = False, [state]
        while not over:
            action = rng.choice(env.actions) if random_policy else agent.greedy_action(state)
            state, reward, terminated, truncated = env.step(action)
            total += reward
            route.append(state)
            over = terminated or truncated
        returns.append(total)
        if terminated:
            success_steps.append(env.step_count)
            best_route = best_route or route
    return {
        "success_rate": 100 * len(success_steps) / episodes,
        "avg_return": float(np.mean(returns)),
        "avg_steps": float(np.mean(success_steps)) if success_steps else float("nan"),
        "n_success": len(success_steps),
        "episodes": episodes,
        "route": best_route,
    }


if __name__ == "__main__":
    env = GridWorld()
    agent = QLearningAgent(env.rows, env.cols, env.actions)
    agent.q_table = np.load("results/q_table.npy")
    agent.epsilon = 0.0
    m = evaluate_policy(env, agent)
    steps = "n/a" if np.isnan(m["avg_steps"]) else f"{m['avg_steps']:.2f}"
    print("\n===== EVALUATION RESULTS =====")
    print(f"Evaluation episodes: {m['episodes']}")
    print(f"Successful episodes: {m['n_success']}")
    print(f"Success rate: {m['success_rate']:.2f}%")
    print(f"Average episode return: {m['avg_return']:.2f}")
    print(f"Average steps among successful episodes: {steps}")
    if m["route"]:
        print("\n===== LEARNED ROUTE =====")
        print(" -> ".join(str(p) for p in m["route"]))
    else:
        print("\nThe agent did not reach the goal in any evaluation episode.")
