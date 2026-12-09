"""Tabular Q-learning agent with epsilon-greedy exploration."""
import random

import numpy as np


class QLearningAgent:
    def __init__(self, rows, cols, actions, alpha=0.1, gamma=0.99,
                 epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995, seed=None):
        self.rows, self.cols, self.actions = rows, cols, actions
        self.alpha, self.gamma = alpha, gamma
        self.epsilon = epsilon
        self.epsilon_min, self.epsilon_decay = epsilon_min, epsilon_decay
        self.rng = random.Random(seed)   # own RNG -> reproducible per seed
        # Q-table: one row per state, one column per action
        self.q_table = np.zeros((rows * cols, len(actions)))

    def state_to_index(self, state):
        row, col = state
        return row * self.cols + col

    def greedy_action(self, state):
        """Best known action (ties -> lowest index, so evaluation is deterministic)."""
        return self.actions[int(np.argmax(self.q_table[self.state_to_index(state)]))]

    def choose_action(self, state):
        """Epsilon-greedy: explore with probability epsilon, else exploit."""
        if self.rng.random() < self.epsilon:
            return self.rng.choice(self.actions)
        return self.greedy_action(state)

    def learn(self, state, action, reward, next_state, terminated):
        """Q-learning update. `terminated` must be True only when the goal is
        reached; a time-limit truncation still bootstraps from the next state."""
        s = self.state_to_index(state)
        n = self.state_to_index(next_state)
        a = self.actions.index(action)
        future = 0.0 if terminated else np.max(self.q_table[n])
        old = self.q_table[s, a]
        self.q_table[s, a] = old + self.alpha * (reward + self.gamma * future - old)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
