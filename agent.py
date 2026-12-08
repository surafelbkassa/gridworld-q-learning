
import numpy as np
import random


class QLearningAgent:
    def __init__(
        self,
        rows,
        cols,
        actions,
        alpha=0.1,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995
    ):
        self.rows = rows
        self.cols = cols
        self.actions = actions

        # Learning hyperparameters
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-table: one row per state, one column per action
        self.q_table = np.zeros((rows * cols, len(actions)))

    def state_to_index(self, state):
        row, col = state
        return row * self.cols + col

    def choose_action(self, state):
        state_index = self.state_to_index(state)

        # Exploration: choose a random action
        if random.random() < self.epsilon:
            return random.choice(self.actions)

        # Exploitation: choose the action with the highest Q-value
        best_action_index = np.argmax(self.q_table[state_index])

        return self.actions[best_action_index]

    def learn(self, state, action, reward, next_state, done):
        state_index = self.state_to_index(state)
        next_state_index = self.state_to_index(next_state)

        action_index = self.actions.index(action)

        # No future reward when the episode is terminal
        if done:
            future_value = 0
        else:
            future_value = np.max(self.q_table[next_state_index])

        # Q-learning update
        old_value = self.q_table[state_index, action_index]

        new_value = old_value + self.alpha * (
            reward + self.gamma * future_value - old_value
        )

        self.q_table[state_index, action_index] = new_value

    def decay_epsilon(self):
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )
