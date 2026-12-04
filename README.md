# MH6832 Assignment 1: Portfolio optimization in a binomial market

This repository reproduces the three required tasks in the same finite MDP:
synchronous value iteration, policy iteration, and first-visit Monte Carlo (MC)
control with exploring starts and two fixed exploration rates.

Repository: https://github.com/Tianyi0919/MH6832-Assignment1

## Setup

No market data, API key, GPU, or network access is required to run the experiments
after installing Python dependencies. Use Python 3.13 and NumPy/Matplotlib.
The reported run used Python 3.13.15, NumPy 2.5.2, and Matplotlib 3.11.1 on Windows.

From the downloaded repository directory, on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_all.py
```

On macOS/Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_all.py
```

To match the tested package versions exactly, install `requirements-tested.txt`
instead of `requirements.txt`. Run commands from the repository root.
The full MC experiment can take several minutes; checkpoint messages show progress.
`run_all.py` runs every task, six verification checks, exports CSV tables, and
generates both LaTeX sources. TeX is not required for experiments or figures.

## Reproduce one task exactly

Replace `python` below with `.\.venv\Scripts\python.exe` (Windows) or
`.venv/bin/python` (macOS/Linux) if using the environment above.

```bash
python task1.py --tolerance 1e-10
python task2.py --tie-tolerance 1e-12
python task3.py --episodes 100000 --test-episodes 20000
```

Each task is independently runnable. Task 2 computes its own VI comparison;
Task 3 computes its own converged PI benchmark and does not require another
task's saved output. They write:

| Command | Required output | Numerical evidence |
|---|---|---|
| `task1.py` | `figures/value_iteration.pdf` and `.png` (Figure 1) | `results/task1.json` |
| `task2.py` | `figures/policy_iteration.pdf` and `.png` (Figure 2) | `results/task2.json`, including Table 1 |
| `task3.py` | `figures/exploration_sensitivity.pdf` and `.png` (Figure 3) | `results/task3.json`, including Table 2, pilots, checkpoints, action values and visit counts |

Smaller budgets are available for experimentation, but **100000/20000** are
the report's budgets. Changing a budget or tolerance overwrites that task's
outputs. To restore the reported results, rerun the exact commands above.

After running all three tasks:

```bash
python verify.py
python build_reports.py
```

This exports `results/market.json`, `verification.json`, `table1.csv`,
`table2.csv`, `checkpoints.csv`, and `pilot.csv`. JSON files retain unrounded
values; displayed report numbers are rounded.

## MDP specification

There are 10 stocks. Initial prices may all be set to 1 and thereafter follow
the specified independent multiplicative return process. For stock index
`i=1,...,10`:

```text
p_i     = 0.48 + 0.025*(i-1)
r_i^+   = 0.15 + 0.015*(i-1)
r_i^-   = -0.12 - 0.01*(i-1)
L=20, x0=40, H=65, G={20,21,...,64}
alpha=0.03, gamma=0.95
```

Weekly returns are independent across stocks and weeks. All up probabilities
are distinct and strictly between 0 and 1. Down returns lie in (-1,0), so
positive starting prices remain positive.

Allocations are **dollar amounts**, not wealth fractions:

| ID | Allocation | Cost | Mean weekly gain | Variance of weekly gain |
|---|---|---:|---:|---:|
| A1 | $1 in each of the 10 stocks | 10 | 0.667875 | 0.350383321875 |
| A2 | $2 in each stock | 20 | 1.335750 | 1.401533287500 |
| A3 | $20 in stock 10 | 20 | 2.779500 | 20.383629750000 |
| A4 | $40 in stock 10 | 40 | 5.559000 | 81.534519000000 |
| A5 | $4 in each of stocks 6 to 10 | 20 | 2.054500 | 3.554888450000 |

Only actions with cost at most current wealth are allowed; uninvested cash
earns zero interest. A1 is feasible everywhere. There are 205 feasible pairs.
A2 has both greater mean and greater variance than A1, and both are feasible
at x0. A4 can reach High along three stock-10 up weeks: 40 -> 51 -> 62 -> High.
This has probability 0.705^3 > 0.

Each transition first computes unprojected wealth `Y = x + a @ Z` and reward
`1-exp(-alpha*Y)`. It then maps `Y<L` to Low, `Y>=H` to High, otherwise to
`floor(Y)`. The projected grid wealth is the entire next budget. There is no
residual account and rewards are not added to wealth. The exit trade's reward
is included; terminal continuation values are zero. Float values within 1e-10
of an integer are snapped to that integer to prevent binary roundoff from
misclassifying mathematically exact grid boundaries.

The one-dollar grid gives 45 states and 1024 return outcomes per action, so
exact expectations are inexpensive. The parameters allow both fast and long
episodes, and gamma gives an effective discounted horizon of 20 weeks. Utility
is accumulated each week; avoiding early exit can be better than maximizing
terminal wealth or the speed of upper exit. Optimal values can decline near H.

Under any feasible action, an all-down week strictly decreases the integer
state. Consequently 45 consecutive all-down weeks force exit. Such a block
has positive probability independent of past actions. Thus episodes exit
almost surely, with finite mean length. No artificial time limit is imposed.

## Algorithms and reported results

**Task 1.** Start with a zero value array and use a separate next array for a
full synchronous sweep. Stop when the largest change is <= 1e-10. After 342
sweeps, v(x0)=15.304364805790 and the greedy action is A5. Figure 1 includes v0.

**Task 2.** Initialize A1 at every state. Evaluate with `numpy.linalg.solve`
on `(I-gamma*P_pi)v=r_pi`, excluding terminal states. Improve only when the
new action value exceeds the incumbent by more than 1e-12. The policy is
unchanged at round j=3; round 0 is the evaluated initial policy. The benchmark
is v*(x0)=15.304364806886. The VI/PI maximum absolute difference over the whole
grid is 1.343e-9 (comparison accuracy 2e-9); all action choices agree. The
largest evaluation residual is below 3.56e-15. No random seed is used for DP.

**Task 3.** Every run has independent zero-initialized action values, counts,
and A1 greedy components. The fixed tie rule picks the smallest feasible menu
index. ES draws uniformly over all 205 feasible (state,action) pairs, takes the
initial action, then follows its current deterministic policy. Epsilon runs
start at x0 and use the actual epsilon-greedy policy for every action,
including the first. Exploration is uniform over **all** feasible actions,
including the greedy action. Epsilons stay fixed at 0.05 and 0.25.

Generate a complete episode before updating anything. Compute discounted
returns backward; update a pair only at its earliest occurrence in **forward**
time. Use `Q += (G-Q)/count`. After all first-visit returns are added, improve
all visited states. Keep the previous policy at unvisited states. A state can
contribute returns for different actions in one episode. This is first-visit
state-action control, not initial-only or every-visit estimation.

The simulator samples each stock's Bernoulli outcome independently. Cached
tables perform only deterministic payoff, reward, and projection arithmetic.
Training never uses expected rewards, transition matrices, true values, or
Bellman backups. Frozen checkpoint policies are evaluated **after training**
using the known law. ES is evaluated greedily; epsilon runs retain exploration.

| Run | Market seed | Reset/action seed | Episodes | Final value gap | Greedy x0 first -> last |
|---|---:|---:|---:|---:|---|
| ES | 683201 | 683202 | 100000 | 0.025484070533 | A3 -> A3 |
| epsilon=0.05 | 683211 | 683212 | 100000 | 0.885558272897 | A1 -> A2 |
| epsilon=0.25 | 683221 | 683222 | 100000 | 3.093761837856 | A4 -> A1 |

NumPy `default_rng` uses PCG64. The return sampler fills buffers of 8192
independent 10-stock outcomes; this buffer size is part of reproduction.
Action selection/reset uses a separate RNG. The episode checkpoints are
100, 1000, 5000, 20000, 50000, 100000. Full checkpoint policies are saved.
Finite-budget MC curves are not guaranteed monotone. Fixed epsilon constrains
the deployed policy and can leave a nonzero gap even with more data. Results
are one seeded run per method, not an across-seed statistical comparison.

**Episode-length pilot.** From x0, run 2000 episodes with each fixed portfolio,
falling back to A1 when its cost is infeasible. Market seeds are 3100, 3110,
3120, 3130, 3140 for A1 to A5; action seeds are each one higher. Mean lengths
are 143.755, 30.2095, 12.151, 36.6915, 16.369 weeks. The pilot maximum was
414 weeks. Training maxima are 644, 450, 327 weeks for ES/0.05/0.25. This
supports a practical complete-episode budget without truncation.

**Table 2.** Fresh tests use 20000 episodes per selected policy, all from x0,
with independent streams from training:

| Final policy | Market/action seeds | Lower fraction | Upper fraction | Mean weeks |
|---|---|---:|---:|---:|
| Greedy after ES | 990001/990002 | 0.0000 | 1.0000 | 108.2793 |
| epsilon=0.25 | 990101/990102 | 0.0002 | 0.9998 | 45.0192 |

At wealth 50 both greedy components choose A1. ES uses A1 deterministically;
the 0.25 policy uses A1 with probability 0.8 and each alternative with 0.05.
Extra exposure to concentrated portfolios helps explain faster upper exits
and fewer weeks accumulating utility. Zero observed lower exits does not
prove zero probability: exact lower-exit probabilities are about 6.98e-6 and
1.59e-4, respectively. `task3.json` also includes independent exact exit and
duration calculations and simulation standard errors as verification evidence.

## English and Chinese reports

The English report follows the instructor's supplied template structure,
A4/10pt styling, section headings and Figure/Table requirements. The unchanged
original template is in `templates/MH6832_Report_Template.tex`. English and
Chinese bodies in `templates/report_*.tex.in` are filled from the same JSON
results by `build_reports.py`; no result needs manual retyping.

After running the tasks, generate sources and optionally compile PDFs:

```bash
python build_reports.py
python build_reports.py --compile
```

Compilation needs pdfLaTeX (English), XeLaTeX (Chinese), and the standard
`geometry`, `amsmath`, `amssymb`, `booktabs`, `graphicx`, `xcolor`, `hyperref`,
`lmodern`, `fontspec` packages. Chinese uses SimSun on Windows, or
FandolSong-Regular if SimSun is unavailable. TeX Live/TinyTeX or Overleaf can
be used; the local delivery includes already compiled two-page PDFs and an
Overleaf-ready ZIP. The public source templates omit the student number;
the privately delivered submission PDF contains the requested full details.

The report outputs are `reports/report_en.tex`, `report_zh.tex` and, when
compiled, their matching PDFs. The English PDF is the submission report;
the Chinese PDF is a companion for reading. Build from the `reports` directory
when using LaTeX directly so figure paths resolve.

## Verification and submission

`verify.py` checks market/menu constraints, an independent scalar enumeration
of returns/transitions (including exits), positive-probability upper
reachability, forced exit on all-down weeks, VI/PI agreement, an episode with
a repeated pair to test first-visit discounting and terminal reward inclusion,
and saved frozen-policy evaluations. Fresh simulation means are also checked
against exact values/durations using their sampling standard errors.

Submit the repository URL and the English PDF through NTULearn. The final
instruction supplied with the assignment specifies **7 December 2026, 00:00
Singapore time**, at the end of Sunday 6 December, with a maximum two-page
report. This supersedes the older date/page count in a lecture announcement.
No NTULearn submission is performed by these scripts.

Other students' code/work used: **None**. Computational implementation and
drafting assistance: **OpenAI Codex**. Methods: MH6832 lectures 3 and 4;
Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd ed. (2018),
Sections 4.1-4.4 and 5.3-5.4.
