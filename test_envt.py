from environment import GridWorld

env = GridWorld()

state = env.reset()
print("Starting position:", state)

state, reward, done = env.step("right")

print("New position:", state)
print("Reward:", reward)
print("Episode finished:", done)