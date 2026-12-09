"""Train one Q-learning agent. Run:  python train.py"""
import os
import random

import numpy as np

from agent import QLearningAgent
from environment import GridWorld

# ---- Training configuration -------------------------------------------
SEED = 42
EPISODES = 5000
ALPHA, GAMMA = 0.1, 0.99
EPS_START, EPS_MIN, EPS_DECAY = 1.0, 0.05, 0.995   # decay applied once per episode


def train_agent(env, agent, episodes):
    """Run Q-learning. Returns per-episode total rewards and success flags."""
    rewards, successes = [], []
    for _ in range(episodes):
        state, total, over = env.reset(), 0, False
        terminated = False
        while not over:
            action = agent.choose_action(state)
            next_state, reward, terminated, truncated = env.step(action)
            agent.learn(state, action, reward, next_state, terminated)
            state, total = next_state, total + reward
            over = terminated or truncated
        agent.decay_epsilon()
        rewards.append(total)
        successes.append(int(terminated))
    return rewards, successes


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    random.seed(SEED)
    np.random.seed(SEED)
    env = GridWorld()
    agent = QLearningAgent(env.rows, env.cols, env.actions, ALPHA, GAMMA,
                           EPS_START, EPS_MIN, EPS_DECAY, seed=SEED)
    rewards, successes = train_agent(env, agent, EPISODES)
    for i in range(500, EPISODES + 1, 500):
        print(f"Episode {i}/{EPISODES} | recent success: "
              f"{np.mean(successes[i-500:i]) * 100:.1f}%")

    os.makedirs("results", exist_ok=True)
    np.save("results/q_table.npy", agent.q_table)

    plt.figure(figsize=(10, 5))
    plt.plot(rewards, alpha=0.3, label="Episode reward")
    w = 100
    plt.plot(range(w - 1, len(rewards)), np.convolve(rewards, np.ones(w) / w, "valid"),
             label=f"{w}-episode moving average")
    plt.xlabel("Episode"); plt.ylabel("Total reward")
    plt.title("Q-Learning Training Performance"); plt.legend(); plt.grid(True)
    plt.savefig("results/training_plot.png", dpi=150)
    print("Saved results/q_table.npy and results/training_plot.png")
