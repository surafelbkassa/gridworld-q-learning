
from environment import GridWorld
from agent import QLearningAgent

env = GridWorld()

agent = QLearningAgent(
    rows=env.rows,
    cols=env.cols,
    actions=env.actions
)

state = env.reset()

action = agent.choose_action(state)

print("Starting state:", state)
print("Chosen action:", action)
print("Q-table shape:", agent.q_table.shape)

next_state, reward, done = env.step(action)

agent.learn(state, action, reward, next_state, done)

print("Next state:", next_state)
print("Reward:", reward)
print("Updated Q-value:", agent.q_table[
    agent.state_to_index(state),
    agent.actions.index(action)
])
