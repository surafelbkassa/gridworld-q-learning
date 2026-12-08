
import numpy as np

from environment import GridWorld
from agent import QLearningAgent


# Initialize environment
env = GridWorld()

# Initialize agent with the same configuration
agent = QLearningAgent(
    rows=env.rows,
    cols=env.cols,
    actions=env.actions,
    alpha=0.1,
    gamma=0.99
)

# Load the Q-table learned during training
agent.q_table = np.load("q_table.npy")

# Disable exploration
agent.epsilon = 0.0

# Evaluation configuration
EVALUATION_EPISODES = 100

successes = 0
total_returns = []
successful_steps = []

best_route = []


# Run evaluation episodes
for episode in range(EVALUATION_EPISODES):

    state = env.reset()
    done = False

    total_reward = 0
    steps = 0
    route = [state]

    while not done:

        action = agent.choose_action(state)

        next_state, reward, done = env.step(action)

        state = next_state
        route.append(state)

        total_reward += reward
        steps += 1

    total_returns.append(total_reward)

    if state == env.goal:
        successes += 1
        successful_steps.append(steps)

        if not best_route:
            best_route = route


# Calculate evaluation metrics
success_rate = (successes / EVALUATION_EPISODES) * 100

average_return = np.mean(total_returns)

if successful_steps:
    average_successful_steps = np.mean(successful_steps)
else:
    average_successful_steps = 0


# Display results
print("\n===== EVALUATION RESULTS =====")

print(f"Evaluation episodes: {EVALUATION_EPISODES}")
print(f"Successful episodes: {successes}")
print(f"Success rate: {success_rate:.2f}%")
print(f"Average episode return: {average_return:.2f}")
print(f"Average steps among successful episodes: {average_successful_steps:.2f}")


# Display one successful route
if best_route:
    print("\n===== LEARNED ROUTE =====")

    for position in best_route:
        print(position, end=" -> ")

    print("GOAL")
else:
    print("\nThe agent did not reach the goal in any evaluation episode.")
