# Assignment 5 — Value Iteration and Q-Learning

## Problem 1 — Value Iteration

### 1(a) Gridworld setup

I used a 4×4 grid with start at (1, 1), a wall at (1, 2), lava at (4, 3), and the goal at (4, 4). Coordinates start at the bottom left. The blue triangle marks the start, the red circle marks lava, and the green circle marks the goal.

![Value iteration grid with a wall above the start and lava below the goal](output/1a-gridworld.png)

### 1(b) Effect of the discount factor

I held delta at 0.0001 and used the same random seed for the sampled transition model in each run. The route below follows the policy's intended actions, assuming no slips.

| Gamma | Iterations | Intended behavior from the start | Final policy |
| ---: | ---: | --- | --- |
| 0.9 | 7 | Reaches the goal in six moves | [Gamma 0.9](output/1b-gamma-0.9.png) |
| 0.7 | 6 | Reaches the goal in six moves | [Gamma 0.7](output/1b-gamma-0.7.png) |
| 0.1 | 4 | Chooses left at the boundary and stays in place without a slip | [Gamma 0.1](output/1b-gamma-0.1.png) |
| 0.001 | 3 | Chooses left at the boundary and stays in place without a slip | [Gamma 0.001](output/1b-gamma-0.001.png) |
| 1.0 | 8 | Reaches the goal in six moves | [Gamma 1.0](output/1b-gamma-1.png) |

The six-move route goes right from the start, up three times, and right twice across the top row. Six moves is the minimum because the goal is three columns to the right and three rows above the start. This route also avoids the lava directly below the goal. A smaller gamma gives the delayed goal reward less weight relative to immediate step costs and the consequences of slipping. At gamma 0.1 and 0.001, the policy has no intended route to the goal from the start.

**Gamma = 1.** The run met the stopping threshold in eight iterations, before the 500-iteration cap. In this grid, the agent can reach a terminal goal, and paying the step cost makes indefinite wandering unattractive. These properties can yield finite values even with no discount. To make the run fail to converge, trap the start as in 1(d) while keeping gamma at 1. Every action would return the agent to the start with reward −0.1. Its value would fall by 0.1 per backup, so the change would stay above delta = 0.0001 through the iteration cap.

### 1(c) Effect of the stopping threshold

I held gamma at 0.95 and varied delta.

| Delta | Iterations |
| ---: | ---: |
| 1 | 1 |
| 0.1 | 4 |
| 0.01 | 6 |
| 0.001 | 7 |
| 0.0001 | 8 |

Value iteration stops when the largest absolute value change in a sweep is at most delta, or when it reaches the iteration cap. A smaller delta requires a smaller remaining change before stopping. In this grid, tightening delta from 1 to 0.0001 increased the number of sweeps from one to eight.

### 1(d) Trapped start and unreachable states

I used the same 4×4 dimensions, start (1, 1), and goal (4, 4). I placed walls at (1, 2), (2, 1), and (2, 2), with no lava. The default gamma was 0.95 and the slip probability was 0.05.

![Trapped start with three walls and a displayed value of minus two](output/1d-trapped-gridworld.png)

Several states unreachable from the start have nonzero values. For example, the cell just left of the goal is displayed at approximately 0.89. The course implementation backs up all non-wall grid states. Each value describes expected return when starting from that cell, so the wall around (1, 1) does not prevent the other cells from having paths to the goal.

For the trapped start, each intended move and each possible slip hits a wall or the grid boundary. Every action therefore returns to the same state with probability 1 and pays the step reward of −0.1. With zero initialization, its Bellman backups satisfy:

`V_0 = 0`

`V_k = -0.1 + 0.95 × V_(k-1)`

Expanding the recurrence gives `V_k = -0.1 × (1 - 0.95^k) / (1 - 0.95)`. Since 0.95 to the power k tends to zero, the value converges to `-0.1 / (1 - 0.95) = -2`. The run stopped after 136 iterations with a stored value of −1.998132. The visualizer rounds it to −2.0.

### 1(e) Runtime and complexity

I changed only the grid width and height. The default wall removes one cell from the modeled state set. The measured time includes initialization, transition sampling, and the value iteration sweeps with history recording.

| Grid | Grid cells | Modeled states | Iterations | Total time (s) |
| --- | ---: | ---: | ---: | ---: |
| 5×5 | 25 | 24 | 8 | 0.074267 |
| 10×10 | 100 | 99 | 13 | 0.294590 |
| 15×15 | 225 | 224 | 19 | 0.713999 |
| 20×20 | 400 | 399 | 29 | 1.297539 |
| 25×25 | 625 | 624 | 40 | 2.068340 |

The total runtime increased with grid size. From 5×5 to 25×25, the number of grid cells increased by a factor of 25, and the measured time increased by a factor of about 28.

In a dense Bellman backup, one sweep visits each of the |S| states and evaluates each of the |A| actions. For each state and action, it sums over |S| possible next states. With constant-time access to the prior value and transition and reward entries, the cost of one sweep is **O(|S|²|A|)**.

The measured total covers the entire run, and the number of sweeps increased from 8 to 40. The course implementation also iterates over stored successors for each state-action pair. A grid move has only a few possible successors, including slips and blocked moves. With at most K stored successors per state-action pair, the backup work for one sweep is **O(|S||A|K)**. The sparse transitions, varying sweep counts, and setup and history costs explain why the measured totals do not directly follow the dense one-sweep bound.

[Complete value iteration results](output/value-iteration-results.csv)

## Problem 2 — Q-Learning

For the cumulative-reward comparisons, I used the demo's agent mode, which compares Q-learning with a random agent over five runs of 60 episodes, with up to 200 steps per episode. The tables report the mean final cumulative reward. Higher values indicate better performance.

### 2(a) Applicability to Gym domains

Tabular value iteration needs a tractable set of states and actions and a model that supplies transition probabilities and rewards for Bellman backups. CartPole and MountainCar have continuous observation variables, so direct tabular value iteration would require a discretization or another approximation. In Atari, the pixel observation space is too large to enumerate in a practical table, and a single frame may omit information such as velocity.

Q-learning updates action values from sampled transitions using the reward and the highest estimated value of the next state. It can learn from interaction without an explicit transition or reward model, and exploration lets it collect experience under different actions. For continuous or high-dimensional observations, practical Q-learning also needs a suitable representation, such as discretized features for a small control task or a neural network and frame history for Atari.

### 2(b) Effect of epsilon

| Epsilon | Q-learning | Random baseline | Cumulative-reward graph |
| ---: | ---: | ---: | --- |
| 0.01 | −499.62 | −605.80 | [Epsilon 0.01](output/epsilon-0.01/results/gridworld_h-10_w-10/cumulative_reward.pdf) |
| 0.5 | −349.32 | −612.00 | [Epsilon 0.5](output/epsilon-0.5/results/gridworld_h-10_w-10/cumulative_reward.pdf) |
| 0.99 | −535.56 | −588.94 | [Epsilon 0.99](output/epsilon-0.99/results/gridworld_h-10_w-10/cumulative_reward.pdf) |
| 1.0 | −580.48 | −607.12 | [Epsilon 1.0](output/epsilon-1/results/gridworld_h-10_w-10/cumulative_reward.pdf) |
| 0.0 | −501.86 | −571.56 | [Epsilon 0.0](output/epsilon-0/results/gridworld_h-10_w-10/cumulative_reward.pdf) |

Of the three main settings, epsilon 0.5 gave the highest final cumulative reward. It allowed substantial exploration while still using learned action values regularly. At 0.01 the agent mostly used its current estimates, which limited directed exploration of unfamiliar routes. At 0.99 the agent selected a random action almost every step, so it rarely used what it had learned.

**Epsilon = 1.** Every action is chosen uniformly at random. Q-values can still update, but action selection ignores them. The learner and baseline use the same action-selection behavior, so their observed totals can differ due to sampling.

**Epsilon = 0.** The agent always selects a greedy action. Action ties and environmental slips can still produce variation. The agent can improve its estimates for visited actions, but it may miss better routes if it has little experience with alternatives.

### 2(c) Effect of alpha

| Alpha | Q-learning | Random baseline | Cumulative-reward graph |
| ---: | ---: | ---: | --- |
| 0.01 | −698.36 | −567.98 | [Alpha 0.01](output/alpha-0.01/results/gridworld_h-10_w-10/cumulative_reward.pdf) |
| 0.5 | −359.56 | −599.44 | [Alpha 0.5](output/alpha-0.5/results/gridworld_h-10_w-10/cumulative_reward.pdf) |
| 0.99 | −266.18 | −582.66 | [Alpha 0.99](output/alpha-0.99/results/gridworld_h-10_w-10/cumulative_reward.pdf) |

Final cumulative reward improved as alpha increased across these runs. At 0.01 each sample made only a small change to the current estimate, and the learner finished below its random baseline. At 0.5 and 0.99 the agent incorporated new feedback more quickly and finished above the corresponding baselines. Alpha 0.99 gave the best result over this training budget. A near-one learning rate also makes estimates sensitive to individual outcomes, so the ordering can depend on the environment and training budget.

### 2(d) Uniform and softmax exploration

| Scheme | Q-learning | Random baseline | Cumulative-reward graph |
| --- | ---: | ---: | --- |
| Uniform epsilon-greedy | −488.90 | −598.12 | [Uniform exploration](output/uniform/results/gridworld_h-10_w-10/cumulative_reward.pdf) |
| Softmax | −582.32 | −587.78 | [Softmax exploration](output/softmax/results/gridworld_h-10_w-10/cumulative_reward.pdf) |

Uniform epsilon-greedy usually selects the current greedy action and samples uniformly across actions on exploration steps. Softmax samples according to the estimated action values on every step. It favors higher values, but when the estimates are close, the action probabilities are also close.

The uniform learner ended 109.22 reward points ahead of its random baseline. The softmax learner ended only 5.46 points ahead of its baseline. Under the demo's settings, the uniform scheme exploited its highest estimates more consistently, while softmax continued to sample alternatives according to their estimated values.

### 2(e) Annealing

Annealing gradually reduces the exploration rate (epsilon) and the learning rate (alpha) during training. Early in training, the agent explores more often and gives new experiences more weight when updating its Q-values. Later, it more often chooses the action with the highest estimated value and makes smaller updates. This can help stabilize learning once the agent has found a useful policy.

I compared annealing on and off over 500 episodes using the same random seed and the demo's training loop with drawing disabled. With annealing off, epsilon stayed at 0.10 and alpha stayed at 0.20. The agent reached the goal in 377 episodes. With annealing on, epsilon fell to about 0.019 and alpha fell to about 0.037. The agent reached the goal in 375 episodes. The two runs had similar goal counts for this seed, even though annealing reduced exploration and the size of the Q-value updates.

### 2(f) Trapped start

I used the 4×4 grid from 1(d), with walls at (1, 2), (2, 1), and (2, 2). Every action leaves the agent at the start and yields −0.1. Both curves overlap because both agents receive the same reward on every move. Each 200-step episode adds −20 to the cumulative reward, so both agents finish 60 episodes at −1200. Q-learning can learn the cost of the available actions, but changing actions cannot change the state or reach the goal.

[Trapped-start cumulative reward](output/trapped/results/gridworld_h-4_w-4/cumulative_reward.pdf)
