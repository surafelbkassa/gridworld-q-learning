
import numpy as np
import matplotlib.pyplot as plt

from environment import GridWorld
from agent import QLearningAgent


env = GridWorld()

agent = QLearningAgent(
    rows=env.rows,
    cols=env.cols,
    actions=env.actions
)

agent.q_table = np.load("q_table.npy")
agent.epsilon = 0.0


# Generate the greedy route
state = env.reset()
route = [state]
done = False

while not done:
    action = agent.choose_action(state)
    next_state, reward, done = env.step(action)

    state = next_state
    route.append(state)


# Draw the grid
grid = np.zeros((env.rows, env.cols))

for row, col in env.obstacles:
    grid[row, col] = -1

plt.figure(figsize=(7, 7))
plt.imshow(grid, cmap="Greys", origin="upper")

# Draw the learned route
route_rows = [position[0] for position in route]
route_cols = [position[1] for position in route]

plt.plot(
    route_cols,
    route_rows,
    marker="o",
    linewidth=2,
    markersize=8,
    label="Learned route"
)

# Mark start and goal
plt.scatter(0, 0, marker="s", s=180, label="Start")
plt.scatter(4, 4, marker="*", s=300, label="Goal")

# Label each cell
for row in range(env.rows):
    for col in range(env.cols):
        if (row, col) in env.obstacles:
            label = "X"
        elif (row, col) == env.start:
            label = "S"
        elif (row, col) == env.goal:
            label = "G"
        else:
            label = ""

        plt.text(col, row, label, ha="center", va="center", fontsize=12)

plt.xticks(range(env.cols))
plt.yticks(range(env.rows))
plt.grid(True)
plt.title("Learned Q-Learning Route")
plt.legend()
plt.savefig("learned_route.png")
plt.show()
