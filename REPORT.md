# Technical Report: Tabular Q-Learning in a GridWorld

## 1. Objective
Train a tabular Q-learning agent to reach a goal in a grid with obstacles,
learning only from interaction, and evaluate it greedily against a random baseline.

## 2. Implementation
* **Environment:** deterministic grid; 4 actions; obstacles and walls block
  movement (agent stays in place). Rewards: -1 per move, -2 boundary bump, -5
  obstacle bump, +20 goal (terminal). Max steps 100 (5x5) / 200 (8x8 maze).
* **Q-table:** `(rows*cols) x 4`, zero-initialised.
* **Update:** `Q(s,a) <- Q(s,a) + alpha [r + gamma max Q(s',.) - Q(s,a)]`;
  no bootstrap only on goal termination, time-limit truncation still bootstraps.
* **Exploration:** epsilon-greedy, epsilon 1.0 -> x0.995 per episode -> floor 0.05.
* **Hyperparameters:** alpha 0.1, gamma 0.99. 5x5 run: 5000 episodes, seed 42.
  Experiments (8x8 maze): 2000 episodes, seeds 0-9.
* **Evaluation:** greedy, 100 episodes per trained agent, same environment and
  step limit as training; metrics: success rate, average return, average steps
  to goal (successes only). Mean and sd are across 10 training seeds.

## 3. Method
On a harder 8x8 maze (optimal path 14 steps) the baseline was trained with 10 seeds.
Then one factor at a time was changed (alpha, gamma, epsilon decay, number of
episodes) and evaluated under the same protocol. A uniform-random policy was
evaluated under identical conditions (bonus).

## 4. Results
5x5 grid (seed 42): 100% success, return 13.0, 8 steps (optimal).

8x8 maze:

Eval: 100 greedy episodes per agent; 10 training seeds; means over seeds.

| Config | Success % (±sd) | Avg return (±sd) | Avg steps to goal | Successful eps (of 100) | Seeds at 100% |
|---|---|---|---|---|---|
| BASELINE | 100.0 (±0.0) | 7.0 (±0.0) | 14.0 | 100.0 | 10/10 |
| alpha=0.001 | 0.0 (±0.0) | -378.7 (±226.0) | n/a | 0.0 | 0/10 |
| alpha=0.01 | 100.0 (±0.0) | 7.0 (±0.0) | 14.0 | 100.0 | 10/10 |
| alpha=0.05 | 100.0 (±0.0) | 7.0 (±0.0) | 14.0 | 100.0 | 10/10 |
| alpha=0.5 | 100.0 (±0.0) | 7.0 (±0.0) | 14.0 | 100.0 | 10/10 |
| alpha=1.0 | 100.0 (±0.0) | 7.0 (±0.0) | 14.0 | 100.0 | 10/10 |
| gamma=0.1 | 100.0 (±0.0) | 7.0 (±0.0) | 14.0 | 100.0 | 10/10 |
| gamma=0.5 | 100.0 (±0.0) | 7.0 (±0.0) | 14.0 | 100.0 | 10/10 |
| gamma=0.9 | 100.0 (±0.0) | 7.0 (±0.0) | 14.0 | 100.0 | 10/10 |
| gamma=0.95 | 100.0 (±0.0) | 7.0 (±0.0) | 14.0 | 100.0 | 10/10 |
| epsilon_decay=0.95 | 100.0 (±0.0) | 7.0 (±0.0) | 14.0 | 100.0 | 10/10 |
| epsilon_decay=0.99 | 100.0 (±0.0) | 7.0 (±0.0) | 14.0 | 100.0 | 10/10 |
| epsilon_decay=0.999 | 100.0 (±0.0) | 7.0 (±0.0) | 14.0 | 100.0 | 10/10 |
| episodes=10 | 0.0 (±0.0) | -200.0 (±0.0) | n/a | 0.0 | 0/10 |
| episodes=25 | 20.0 (±40.0) | -158.6 (±82.8) | 14.0 | 20.0 | 2/10 |
| episodes=50 | 10.0 (±30.0) | -179.3 (±62.1) | 14.0 | 10.0 | 1/10 |
| episodes=100 | 100.0 (±0.0) | 7.0 (±0.0) | 14.0 | 100.0 | 10/10 |
| episodes=300 | 100.0 (±0.0) | 7.0 (±0.0) | 14.0 | 100.0 | 10/10 |
| episodes=1000 | 100.0 (±0.0) | 7.0 (±0.0) | 14.0 | 100.0 | 10/10 |
| RANDOM BASELINE | 18.3 (±4.6) | -430.5 (±9.1) | 137.2 | 18.3 | 0/10 |

Plots: `results/training_plot.png` (5x5 training reward), `results/comparison.png`
(success and route length for every configuration), `results/learned_route.png`.

## 5. Discussion
**Learning works.** On both grids the baseline reaches 100% success with an
optimal-length route (8 steps on 5x5, 14 on the maze). Random actions succeed in
only 18.3% of episodes and need 137.2 steps when they do (a biased number, since
only episodes that finish within 200 steps count), with return -430.5 because the
random walker bumps walls constantly. Learning improves both goal-reaching and
route efficiency.

**Sensitivity (one factor at a time).**
* *Episodes* mattered most: 10 episodes gave 0% success, 25 and 50 episodes
  succeeded in only 2/10 and 1/10 seeds, and 100 or more succeeded in all seeds.
  The 25-vs-50 ordering is noise at 10 seeds, not a real effect. A plausible reason
  for the early failures is that epsilon is still high, so the goal is rarely
  reached and the reward has not propagated back to the start; I did not log this.
* *Alpha:* only 0.001 failed (0% success, return -378.7): its updates are too small
  to carry the goal reward back to the start in 2000 episodes. Values from 0.01 to
  1.0 all reached the optimal route.
* *Gamma (0.1-0.95)* and *epsilon decay (0.95-0.999)* made no measurable
  difference in this setup: the maze is deterministic and 2000 episodes are plenty.

## 6. Limitations
1. **Easy, deterministic environment.** Most settings saturate at 100%, so the
   sweeps reveal only failure edges (too few episodes, tiny alpha) and cannot rank
   the good settings. Results may not transfer to stochastic or larger problems.
2. **Reward design.** Reward values were hand-chosen and not compared against
   alternatives; the wall penalties inject some task knowledge.
3. **Exploration.** Undirected epsilon-greedy relies on finding the goal by chance
   early on, which is what failed with 10-50 episodes.
4. **State-space size.** The table needs one row per state, does not generalise to
   unseen states, and a single fixed start was used.
5. **Evaluation determinism.** Greedy evaluation of a deterministic environment
   gives identical episodes, so the statistics come from the training seeds.
6. **The random baseline** was run on the 8x8 maze only, not on the 5x5 grid.

## 7. Possible improvements
* Stochastic ("slippery") moves, random starts, larger maps.
* Compare reward schemes under the same evaluation.
* Optimistic initialisation, count-based exploration, other epsilon schedules.
* Grid search over (alpha, gamma, epsilon decay) with more seeds and confidence intervals.
* SARSA / Double Q-learning, or function approximation (DQN) for larger spaces.
