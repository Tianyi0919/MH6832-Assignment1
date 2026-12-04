# MH6832 Assignment 1: Portfolio Optimization in a Binomial Market

## 1. Project Overview

This project compares three methods for portfolio selection in one finite,
time-homogeneous Markov decision process (MDP). The objective is to maximize
expected cumulative discounted utility until wealth exits the interval:

\[
v^*(x)=\max_\pi\mathbb{E}_\pi\left[
\sum_{t=0}^{\tau-1}\gamma^t U_\alpha(Y_{t+1})\mid X_0=x\right],
\qquad U_\alpha(y)=1-e^{-\alpha y}.
\]

- **Task 1: Value Iteration.** Apply synchronous Bellman optimality updates
  using the known return distribution.
- **Task 2: Policy Iteration.** Alternate policy evaluation and greedy
  improvement; use the converged value as the numerical benchmark.
- **Task 3: First-visit Monte Carlo Control.** Train one exploring-starts
  policy and two fixed-epsilon on-policy policies from sampled episodes.

All tasks share the same market, grid, portfolio menu, utility and discount
factor. The PDF report is submitted separately.

## 2. Repository Structure

```text
MH6832-Assignment1/
|-- README.md
|-- common.py
|-- task1.py
|-- task2.py
|-- task3.py
|-- run_all.py
|-- verify.py
|-- requirements.txt
|-- requirements-tested.txt
|-- .gitignore
|-- figures/
|   |-- value_iteration.pdf / .png
|   |-- policy_iteration.pdf / .png
|   `-- exploration_sensitivity.pdf / .png
`-- results/
    |-- task1.json
    |-- task2.json
    |-- task3.json
    |-- market.json
    |-- verification.json
    |-- reproducibility.json
    |-- table1.csv
    |-- table2.csv
    |-- checkpoints.csv
    `-- pilot.csv
```

| File or directory | Purpose |
|---|---|
| `common.py` | Shared market parameters, feasible portfolios, projection, rewards, known-law evaluation and return simulator. |
| `task1.py` | Value iteration, Figure 1 and numerical results. |
| `task2.py` | Policy iteration, Figure 2, Table 1 data and comparison with Task 1. |
| `task3.py` | Both MC control methods, Figure 3, Table 2 data, pilots and testing. |
| `run_all.py` | Runs Tasks 1-3 followed by verification. |
| `verify.py` | Six correctness checks of the model, algorithms and saved results. |
| `requirements.txt` | Compatible NumPy and Matplotlib dependency ranges. |
| `requirements-tested.txt` | Exact package versions used for the reported experiments. |
| `.gitignore` | Excludes environments, caches and temporary files. |
| `figures/` | Three required figures, each in PDF and PNG format. |
| `results/` | Numerical outputs, checkpoints, policies, counts, test statistics and verification records. |

JSON files are the primary numerical outputs. The CSV files are readable
snapshots of the reported tables, checkpoints and pilots; the task commands
update JSON files and figures, not these CSV snapshots. Table 1 is stored
under `table1` in `task2.json`; Table 2 is under `table2` in `task3.json`.

## 3. Environment and Setup

Use Python 3.13 with NumPy and Matplotlib. The reported environment was
Python 3.13.15, NumPy 2.5.2 and Matplotlib 3.11.1 on Windows. No external
market data, API key or GPU is required. Network access is needed only for
downloading the repository and installing dependencies.

Open a terminal in the downloaded repository directory. Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_all.py
```

macOS/Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_all.py
```

To match the tested package versions exactly, replace `requirements.txt`
with `requirements-tested.txt`. Below, `python` denotes the environment's
Python executable, such as `.\.venv\Scripts\python.exe` on Windows or
`.venv/bin/python` on macOS/Linux. LaTeX is not needed to run the experiments.

## 4. MDP Model Specification

### Stock market

There are 10 stocks with initial prices `P_i,0=1`. For `i=1,...,10`, set:

```text
up probability:  p_i   = 0.48 + 0.025*(i-1)
up return:       r_i^+ = 0.15 + 0.015*(i-1)
down return:     r_i^- = -0.12 - 0.01*(i-1)
```

Returns are independent across stocks and weeks. Up probabilities are
pairwise distinct and in (0,1); up returns are positive and down returns
are in (-1,0). Positive initial prices remain positive. Ten stocks give
1024 weekly return vectors, allowing direct enumeration for Tasks 1-2.

### Portfolios and feasibility

Actions specify fixed **dollar allocations**, not wealth fractions:

| ID | Allocation | Cost | Mean weekly gain | Variance of weekly gain |
|---|---|---:|---:|---:|
| A1 | 1 dollar in each stock | 10 | 0.667875 | 0.350383321875 |
| A2 | 2 dollars in each stock | 20 | 1.335750 | 1.401533287500 |
| A3 | 20 dollars in stock 10 | 20 | 2.779500 | 20.383629750000 |
| A4 | 40 dollars in stock 10 | 40 | 5.559000 | 81.534519000000 |
| A5 | 4 dollars in each of stocks 6-10 | 20 | 2.054500 | 3.554888450000 |

An action is feasible if its cost does not exceed current wealth. Remaining
cash earns zero interest. A1 is feasible at every grid state, and there are
205 feasible state-action pairs. This menu compares diversification,
concentration and investment scale. A2 has twice A1's expected gain and four
times its variance; both are feasible at x0, giving the required trade-off.

### Wealth grid and exits

```text
L=20, x0=40, H=65
G={20,21,...,64}
State space: G plus absorbing terminal states Low and High
alpha=0.03, gamma=0.95
```

The integer grid has 45 nonterminal states, keeping computation manageable.
The effective discounted horizon is approximately 20 weeks. Under A4, three
up weeks in stock 10 yield `40 -> 51 -> 62 -> High`, with probability
`0.705^3>0`, so the upper exit is reachable.

### Reward function and state transitions

Compute unprojected wealth `Y=x+a@Z` and reward `1-exp(-alpha*Y)` first:

```text
Y < L:       next state = Low
L <= Y < H:  next state = floor(Y)
Y >= H:      next state = High
```

The projected grid wealth is the entire next budget; residuals are discarded.
Rewards are scores, not additional cash. The exit trade's reward is included,
with zero continuation at terminal states. Values within 1e-10 of an integer
are snapped to it to avoid floating-point misclassification of exact boundaries.

An all-down week strictly decreases the integer state under any feasible
action. Thus 45 consecutive all-down weeks force exit. Such a block has
positive probability independently of past actions, giving almost-sure exit
and finite expected episode length. Simulations impose no time limit.

## 5. Algorithms and Experiment Reproduction

### 5.1 Task 1: Value Iteration

**Method.** Start at `v0=0` and apply synchronous Bellman optimality updates
using a separate next-value array. Enumerate all return outcomes for exact
expectations. Keep terminal values zero and extract the final greedy policy.

**Settings.** Stop when the maximum absolute value change is at most `1e-10`.
Ties use the first feasible menu index. No random seed is needed.

**Run Command.**

```bash
python task1.py --tolerance 1e-10
```

**Output Files.** `figures/value_iteration.pdf`, `figures/value_iteration.png`
and `results/task1.json`. Figure 1 includes sweep 0. The JSON stores the
value history at x0, final values/actions, sweep count, tolerance and residual.

### 5.2 Task 2: Policy Iteration

**Method.** Alternate exact evaluation and greedy improvement. Solve
`(I-gamma*P_pi)v=r_pi` over nonterminal states with `numpy.linalg.solve`.
Stop when the policy is unchanged.

**Settings.** Initialize A1 everywhere. Keep the current action if it is
within `1e-12` of the maximum action value. Compare VI and PI over all grid
states at accuracy `2e-9`. Round 0 is the initial policy's evaluation.
No random seed is needed.

**Run Command.**

```bash
python task2.py --tie-tolerance 1e-12
```

**Output Files.** `figures/policy_iteration.pdf`, `figures/policy_iteration.png`
and `results/task2.json`. The JSON includes Table 1, policy rounds, residuals
and the VI comparison. The command computes its own VI comparison, so it
does not require a previous Task 1 output.

### 5.3 Task 3: First-visit Monte Carlo Control

**Method.** Train one exploring-starts (ES) policy and two fixed-epsilon
on-policy policies. Each has its own zero Q estimates/counts and A1 greedy
components. Ties select the lowest feasible menu index.

ES starts uniformly over all 205 feasible state-action pairs, takes the
sampled action, then follows its current deterministic policy. Epsilon runs
start at x0 and use `pi(a|x)=(1-epsilon)*1{a=g(x)}+epsilon/|A(x)|` from the
first action. Exploration includes every feasible action, including greedy.

Keep the policy fixed within each complete episode. Compute discounted
returns backward, but update only the first occurrence of each pair in
**forward time**, using `Q += (G-Q)/count`. After all returns are updated,
improve visited states and retain policies at unvisited states.

Training samples independent Bernoulli stock returns. Cached calculations
only apply deterministic payoff/reward/projection rules; no expected-reward
or transition-kernel backups are used in training. Frozen checkpoint policies
are subsequently evaluated from x0 under the known law. ES is evaluated
greedily; both epsilon-greedy policies retain exploration.

**Settings.**

| Run | Fixed epsilon | Market seed | Reset/action seed | Training episodes |
|---|---:|---:|---:|---:|
| ES | 0 after the initial action | 683201 | 683202 | 100000 |
| On-policy | 0.05 | 683211 | 683212 | 100000 |
| On-policy | 0.25 | 683221 | 683222 | 100000 |

- Checkpoints: 100, 1000, 5000, 20000, 50000 and 100000 episodes.
- RNG: NumPy `default_rng` (PCG64), with separate market and action streams.
  The market sampler buffers 8192 independent 10-stock outcomes.
- Pilot: 2000 episodes from x0 per fixed portfolio, falling back to A1 if
  infeasible. Market seeds for A1-A5 are 3100, 3110, 3120, 3130, 3140;
  action seeds are each one higher.
- Fresh tests: 20000 complete episodes from x0 per final policy, comparing
  ES with epsilon=0.25. Market/action seeds are 990001/990002 and
  990101/990102, separate from training.
- The converged PI benchmark is computed internally; no previous Task 2
  output is needed.

**Run Command.**

```bash
python task3.py --episodes 100000 --test-episodes 20000
```

**Output Files.** `figures/exploration_sensitivity.pdf`,
`figures/exploration_sensitivity.png` and `results/task3.json`. The JSON
includes Figure 3 checkpoints, frozen policies, Q estimates, visit counts,
pilots, Table 2 data and exact exit/duration calculations.

### 5.4 Running All Tasks

```bash
python run_all.py
```

This runs `task1.py`, `task2.py`, `task3.py` and `verify.py` sequentially with
their default settings and stops if a command fails. It can take several
minutes; checkpoint messages show progress. There is no need to run the
individual tasks beforehand. Existing task outputs and figures are overwritten.

## 6. Results and Verification

### Key results

| Experiment | Reported result |
|---|---|
| Value iteration | 342 sweeps; v(x0)=15.304364805790; greedy action A5. |
| Policy iteration | Stable at round 3; v*(x0)=15.304364806886; action A5. |
| VI-PI agreement | Maximum absolute difference 1.343e-9; all greedy actions agree. |
| PI evaluation | Maximum residual below 3.56e-15. |

| MC run | Final optimality gap | Greedy action at x0: first to last checkpoint |
|---|---:|---|
| ES | 0.025484070533 | A3 to A3 |
| epsilon=0.05 | 0.885558272897 | A1 to A2 |
| epsilon=0.25 | 3.093761837856 | A4 to A1 |

These are single seeded runs. More training generally reduces estimation
error, but sampled MC control need not improve monotonically. Fixed epsilon
retains exploration in evaluation and can leave a nonzero gap. ES sampled
every feasible pair at least 441 times; epsilon=0.05 still had unvisited pairs.

Pilot mean lengths for A1-A5 were 143.755, 30.2095, 12.151, 36.6915 and
16.369 weeks; the maximum was 414. Training maxima were 644, 450 and 327
weeks for ES, epsilon=0.05 and epsilon=0.25. All episodes ran to exit.

| Final policy | Fresh episodes | Lower-exit fraction | Upper-exit fraction | Mean weeks |
|---|---:|---:|---:|---:|
| Greedy after ES | 20000 | 0.0000 | 1.0000 | 108.2793 |
| epsilon=0.25 | 20000 | 0.0002 | 0.9998 | 45.0192 |

At wealth 50 both greedy components choose A1. ES uses it deterministically;
epsilon=0.25 selects A1 with probability 0.8 and each alternative with 0.05.
Additional concentrated investments help explain faster upper exits and fewer
weeks accumulating utility. Zero observed ES lower exits does not imply
zero true risk: exact lower-exit probabilities are approximately 6.98e-6
and 1.59e-4 for these two policies.

### Correctness checks

After running Tasks 1-3:

```bash
python verify.py
```

The six checks cover:

1. Market constraints, feasible portfolios and the risk-return trade-off.
2. Independent scalar enumeration of rewards/transitions, including exits.
3. Upper reachability and decreasing states during all-down weeks.
4. VI-PI agreement, feasible actions and Bellman residuals.
5. First-visit selection, discounting and terminal reward inclusion using
   an episode with a repeated state-action pair.
6. Frozen-policy evaluations, action probabilities, equal test budgets and
   simulated means against exact values/durations using standard errors.

All six checks passed for the reported results. The command writes
`results/verification.json` and `results/market.json`.

### Reproducibility

A complete second run with the same settings and seeds produced identical
`task1.json`, `task2.json` and `task3.json`, recorded in
`results/reproducibility.json`. Section 5 commands reproduce the figures;
PDF metadata may differ across runs. JSON preserves unrounded values,
while displayed report/CSV values may be rounded.

Methods follow MH6832 lectures 3-4 and Sutton and Barto,
*Reinforcement Learning: An Introduction*, 2nd edition (2018),
Sections 4.1-4.4 and 5.3-5.4.
