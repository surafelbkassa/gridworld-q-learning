
import random
import numpy as np
import matplotlib.pyplot as plt

from environment import GridWorld
from agent import QLearningAgent


# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)


# Initialize environment and agent
env = GridWorld()

agent = QLearningAgent(
    rows=env.rows,
    cols=env.cols,
    actions=env.actions,
    alpha=0.1,
    gamma=0.99,
    epsilon=1.0,
    epsilon_min=0.05,
    epsilon_decay=0.995
)


# Training configuration
EPISODES = 5000

episode_rewards = []
success_history = []


# Training loop
for episode in range(EPISODES):

    state = env.reset()

    total_reward = 0
    done = False

    while not done:

        # Choose an action
        action = agent.choose_action(state)

        # Interact with the environment
        next_state, reward, done = env.step(action)

        # Learn from the experience
        agent.learn(state, action, reward, next_state, done)

        state = next_state
        total_reward += reward

    # Record results
    episode_rewards.append(total_reward)

    if state == env.goal:
        success_history.append(1)
    else:
        success_history.append(0)

    # Reduce exploration
    agent.decay_epsilon()

    if (episode + 1) % 500 == 0:
        recent_success = np.mean(success_history[-500:]) * 100

        print(
            f"Episode {episode + 1}/{EPISODES} | "
            f"Success rate: {recent_success:.2f}% | "
            f"Epsilon: {agent.epsilon:.3f}"
        )


# Save the learned Q-table
np.save("q_table.npy", agent.q_table)


# Plot training rewards
plt.figure(figsize=(10, 5))
plt.plot(episode_rewards, alpha=0.3, label="Episode reward")

# Moving average
window = 100

if len(episode_rewards) >= window:
    moving_average = np.convolve(
        episode_rewards,
        np.ones(window) / window,
        mode="valid"
    )

    plt.plot(
        range(window - 1, len(episode_rewards)),
        moving_average,
        label="100-episode moving average"
    )

plt.xlabel("Episode")
plt.ylabel("Total reward")
plt.title("Q-Learning Training Performance")
plt.legend()
plt.grid(True)
plt.savefig("training_plot.png")
plt.show()
