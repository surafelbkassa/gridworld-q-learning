# GridWorld Q-Learning

A from-scratch (NumPy) tabular Q-learning agent that learns a route through a
grid by trial and error, never being shown the route.

## Run
```bash
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
python train.py         # trains on the 5x5 grid -> results/q_table.npy, training_plot.png
python evaluate.py      # greedy evaluation, prints the 3 metrics + route
python visualize.py     # results/learned_route.png
python experiments.py   # seeds, sweeps, random baseline on the 8x8 maze (~30 s)
python -m pytest        # unit tests
```

## Project layout
| File | Role |
|---|---|
| `environment.py` | `GridWorld` rules, rewards, termination (+ the 8x8 maze layout) |
| `agent.py` | Q-table, epsilon-greedy choice, Q-learning update, epsilon decay |
| `train.py` | Training loop and training plot |
| `evaluate.py` | Greedy evaluation and the three metrics (also used for the random baseline) |
| `experiments.py` | 10 seeds, one-factor-at-a-time sweeps, random baseline, results table/plot |
| `visualize.py` | Draws the learned route |
| `tests/` | Unit tests for the environment and agent |
| `results/` | Generated tables and plots |
| `REPORT.md` | Short technical report |

## How it works

**GridWorld (default 5x5).** Start (0,0), goal (4,4), obstacles (1,1), (1,2), (3,2).
A state is a position `(row, col)`, converted to a table row `row*cols + col`.
Actions: up, down, left, right. The environment is deterministic.
* Moving off the grid or into an obstacle leaves the agent where it is
  (boundary reward -2, obstacle reward -5).
* Any other move: -1. Reaching the goal: +20 and the episode ends.
* An episode also stops after `max_steps` (100). `step()` returns
  `terminated` (goal reached) and `truncated` (time limit) separately.

**Q-table.** A `(rows*cols, 4)` array of zeros; `Q[s, a]` estimates the
discounted return of taking action `a` in state `s` and then acting greedily.

**Q-learning update**, after each transition `(s, a, r, s')`:
```
Q[s,a] <- Q[s,a] + alpha * ( r + gamma * max_a' Q[s',a'] - Q[s,a] )
```
At a true terminal state (goal) the `gamma * max` term is dropped. A
time-limit truncation is **not** terminal, so it still bootstraps, because the
task did not really end there.

**Epsilon-greedy.** With probability epsilon take a random action, otherwise the
action with the highest Q-value (ties go to the first action). Epsilon starts at
1.0, is multiplied by 0.995 after each episode, and never goes below 0.05.

**Training.** Per episode: reset, then repeat {choose action, step, learn} until
terminated or truncated, then decay epsilon.

**Hyperparameters (train.py, 5x5):** alpha 0.1, gamma 0.99, 5000 episodes,
max 100 steps, epsilon 1.0 / min 0.05 / decay 0.995, seed 42.
(experiments.py baseline on the 8x8 maze: 2000 episodes, 200 max steps, seeds 0-9.)

**Evaluation.** Greedy policy (no random actions), 100 episodes, same environment
and step limit as training. Metrics: success rate, average episode return
(failures included), average steps to goal (successful episodes only, with the
number of successful episodes). The environment is deterministic, so all 100
episodes of one agent are identical; run-to-run variation is measured across
training seeds. **Random baseline:** a uniformly random policy evaluated the same way.

## Results
**5x5 grid (train.py, seed 42):** success 100%, average return 13.0, 8 steps to goal
(the shortest path), route:
`(0,0) -> (1,0) -> (2,0) -> (2,1) -> (3,1) -> (4,1) -> (4,2) -> (4,3) -> (4,4)`.

**8x8 maze (experiments.py, mean over 10 seeds):** see `results/results_table.md`
and `results/comparison.png`. Headline:

| Agent | Success % | Avg return | Avg steps to goal |
|---|---|---|---|
| Q-learning (baseline) | 100.0 | 7.0 | 14.0 (optimal = 14) |
| Random actions | 18.3 | -430.5 | 137.2 |

## Dependencies
Python 3.9+, numpy, matplotlib (pytest for the tests).
