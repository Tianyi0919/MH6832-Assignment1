"""Shared finite binomial portfolio MDP; no external data are needed."""
from pathlib import Path
import json
import platform
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
D = 10
L, X0, H = 20, 40, 65
GRID = np.arange(L, H, dtype=float)
ALPHA, GAMMA = 0.03, 0.95
P = 0.48 + 0.025 * np.arange(D)
UP = 0.15 + 0.015 * np.arange(D)
DOWN = -0.12 - 0.01 * np.arange(D)
# Dollar allocations. Rows are A1,...,A5, in the fixed tie-breaking order.
MENU = np.array([
    [1.] * D,
    [2.] * D,
    [0.] * 9 + [20.],
    [0.] * 9 + [40.],
    [0.] * 5 + [4.] * 5,
])
LABELS = [f"A{i+1}" for i in range(len(MENU))]
M, K = len(GRID), len(MENU)
X0_INDEX = X0 - L


def output_json(name, data):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def figure_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.bbox": "tight",
                         "pdf.fonttype": 42})
    FIGURES.mkdir(exist_ok=True)
    return plt


def save_figure(fig, name):
    fig.savefig(FIGURES / (name + ".pdf"))
    fig.savefig(FIGURES / (name + ".png"), dpi=200)


class Model:
    def __init__(self):
        self.bits = ((np.arange(2**D)[:, None] >> np.arange(D)) & 1).astype(bool)
        self.returns = np.where(self.bits, UP, DOWN)
        self.probability = np.prod(np.where(self.bits, P, 1-P), axis=1)
        self.payoffs = MENU @ self.returns.T
        self.feasible = MENU.sum(axis=1)[None, :] <= GRID[:, None]
        self.actions = [np.flatnonzero(row) for row in self.feasible]
        # Snap only roundoff near integer boundaries (not economic residuals).
        y = GRID[:, None, None] + self.payoffs[None, :, :]
        y = np.where(np.abs(y - np.rint(y)) < 1e-10, np.rint(y), y)
        self.y = y
        self.reward_outcome = -np.expm1(-ALPHA*y)
        self.next_outcome = np.where(y < L, -1, np.where(y >= H, M, np.floor(y)-L)).astype(int)
        self.reward = self.reward_outcome @ self.probability
        self.transition = np.zeros((M, K, M))
        for s in range(M):
            for a in range(K):
                ns = self.next_outcome[s, a]
                mask = (ns >= 0) & (ns < M)
                self.transition[s, a] = np.bincount(ns[mask], weights=self.probability[mask], minlength=M)
        self.lower = (self.next_outcome == -1) @ self.probability
        self.upper = (self.next_outcome == M) @ self.probability

    def action_values(self, value):
        q = self.reward + GAMMA * (self.transition @ value)
        return np.where(self.feasible, q, -np.inf)

    def policy_matrix(self, greedy, epsilon=0.):
        pi = epsilon * self.feasible / self.feasible.sum(axis=1, keepdims=True)
        pi[np.arange(M), greedy] += 1-epsilon
        return pi

    def evaluate(self, policy):
        r = np.sum(policy*self.reward, axis=1)
        p = np.einsum("sa,sat->st", policy, self.transition)
        value = np.linalg.solve(np.eye(M)-GAMMA*p, r)
        residual = np.max(np.abs(value-r-GAMMA*p@value))
        return value, float(residual)

    def exact_exit(self, policy):
        p = np.einsum("sa,sat->st", policy, self.transition)
        matrix = np.eye(M)-p
        low = np.linalg.solve(matrix, np.sum(policy*self.lower, axis=1))
        high = np.linalg.solve(matrix, np.sum(policy*self.upper, axis=1))
        weeks = np.linalg.solve(matrix, np.ones(M))
        return {"lower_fraction": float(low[X0_INDEX]), "upper_fraction": float(high[X0_INDEX]),
                "mean_weeks": float(weeks[X0_INDEX])}


class Simulator:
    """Sample independent stock returns. Learners do not access transition kernels.

    Tables cache deterministic reward/projection arithmetic, not expectations.
    Bit patterns are sampled from fresh independent Bernoulli draws, never from
    the enumerated transition matrix or probability vector.
    """
    def __init__(self, model, seed):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.reward = model.reward_outcome
        self.next_state = model.next_outcome
        self.actions = model.actions
        self.buffer = np.empty(0, dtype=int)
        self.cursor = 0

    def step(self, state, action):
        if self.cursor == len(self.buffer):
            draws = self.rng.random((8192, D)) < P
            self.buffer = draws.astype(np.int64) @ (1 << np.arange(D))
            self.cursor = 0
        outcome = self.buffer[self.cursor]
        self.cursor += 1
        return int(self.next_state[state, action, outcome]), float(self.reward[state, action, outcome])


def simulate_policy(model, greedy, epsilon, episodes, seed):
    sim = Simulator(model, seed)
    action_rng = np.random.default_rng(seed + 1)
    lengths = np.empty(episodes, dtype=int)
    returns = np.empty(episodes)
    lower = 0
    for n in range(episodes):
        s, weeks, total, discount = X0_INDEX, 0, 0., 1.
        while 0 <= s < M:
            a = int(greedy[s])
            if epsilon and action_rng.random() < epsilon:
                options = sim.actions[s]
                a = int(options[action_rng.integers(len(options))])
            s, r = sim.step(s, a)
            total += discount*r
            discount *= GAMMA
            weeks += 1
        lower += s == -1
        lengths[n], returns[n] = weeks, total
    return {"episodes": episodes, "seed": seed, "action_seed": seed+1,
            "lower_fraction": lower/episodes, "upper_fraction": 1-lower/episodes,
            "mean_weeks": float(lengths.mean()), "weeks_se": float(lengths.std(ddof=1)/np.sqrt(episodes)),
            "mean_return": float(returns.mean()), "return_se": float(returns.std(ddof=1)/np.sqrt(episodes)),
            "median_weeks": float(np.median(lengths)), "p95_weeks": float(np.quantile(lengths, .95)),
            "maximum_weeks": int(lengths.max())}


def metadata():
    mean = P*UP+(1-P)*DOWN
    variance = P*(1-P)*(UP-DOWN)**2
    return {"d": D, "L": L, "x0": X0, "H": H, "grid": GRID.tolist(),
            "alpha": ALPHA, "gamma": GAMMA, "p": P.tolist(), "up": UP.tolist(),
            "down": DOWN.tolist(), "menu": MENU.tolist(), "labels": LABELS,
            "portfolio_mean": (MENU@mean).tolist(), "portfolio_variance": ((MENU**2)@variance).tolist(),
            "python": platform.python_version(), "numpy": np.__version__}
