"""GridWorld environment (deterministic)."""

# Optional harder 8x8 maze used by experiments.py (S=(0,0), G=(7,7)).
MAZE_8x8 = dict(
    rows=8, cols=8, start=(0, 0), goal=(7, 7),
    obstacles=[(0, 4), (1, 1), (1, 4), (1, 6), (2, 1), (2, 6), (3, 1), (3, 2),
               (3, 3), (3, 4), (3, 6), (4, 6), (5, 0), (5, 1), (5, 2), (5, 4),
               (5, 5), (5, 6), (7, 1), (7, 2), (7, 3), (7, 4), (7, 5)],
    max_steps=200,
)


class GridWorld:
    ACTIONS = ["up", "down", "left", "right"]

    # Rewards
    STEP_REWARD = -1       # ordinary move
    BOUNDARY_REWARD = -2   # tried to leave the grid (stay in place)
    OBSTACLE_REWARD = -5   # tried to enter an obstacle (stay in place)
    GOAL_REWARD = 20       # reached the goal (terminal)

    def __init__(self, rows=5, cols=5, start=(0, 0), goal=(4, 4),
                 obstacles=((1, 1), (1, 2), (3, 2)), max_steps=100):
        self.rows, self.cols = rows, cols
        self.start, self.goal = start, goal
        self.obstacles = list(obstacles)
        self.max_steps = max_steps
        self.actions = list(self.ACTIONS)
        self.step_count = 0
        self.state = self.start

    def reset(self):
        """Return to the start state."""
        self.state = self.start
        self.step_count = 0
        return self.state

    def step(self, action):
        """Apply an action. Returns (next_state, reward, terminated, truncated).

        terminated = the goal was reached (true end of the task)
        truncated  = the step limit was hit (time cut-off, NOT a true end)
        """
        row, col = self.state
        if action == "up":
            row -= 1
        elif action == "down":
            row += 1
        elif action == "left":
            col -= 1
        elif action == "right":
            col += 1
        else:
            raise ValueError(f"Invalid action: {action}")

        self.step_count += 1

        if row < 0 or row >= self.rows or col < 0 or col >= self.cols:
            reward = self.BOUNDARY_REWARD          # boundary: stay in place
        elif (row, col) in self.obstacles:
            reward = self.OBSTACLE_REWARD          # obstacle: stay in place
        else:
            self.state = (row, col)
            reward = self.STEP_REWARD

        terminated = self.state == self.goal
        if terminated:
            reward = self.GOAL_REWARD
        truncated = (not terminated) and self.step_count >= self.max_steps
        return self.state, reward, terminated, truncated
