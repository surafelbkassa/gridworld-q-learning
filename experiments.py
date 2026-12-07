class GridWorld:
    def __init__(self):
        self.rows = 5
        self.cols = 5

        self.start = (0,0)
        self.goal = (4,4)

        self.obstacles = [
            (1,1),
            (1,2),
            (3,2)
        ]

        self.actions = ["up", "down", "left", "right"]
        self.max_steps = 100
        self.step_count = 0
        self.state = self.start
    
    def reset(self):
        self.state = self.start
        self.step_count = 0
        return self.state

    def step(self, action):

        row, col = self.state

        if action == "up":
            row -= 1
        elif action == "down":
            row += 1
        elif action == "right":
            col += 1
        elif action == "down":
            col -= 1
        else:
            raise ValueError("Invalid action")
        self.step_count += 1

        if row < 0 or row > self.row or col < 0 or col > self.col:
            next_state = self.state
            reward = -2
        elif (row, col) in self.obstacles:
            next_state = self.state
            reward = -5
        else:
            next_state = self.state
        
        if self.state == self.goal:
            reward = 20
            done  = True
        elif self.step_count > self.max_steps:
            done = True
        else:
            done = False
        return self.state, reward, done
