"""Task 3: first-visit MC exploring starts and two fixed-epsilon on-policy runs."""
import argparse
import numpy as np
from common import (Model, Simulator, M, K, X0_INDEX, GAMMA, LABELS, figure_style,
                    save_figure, output_json, simulate_policy)
from task2 import solve as policy_iteration


def train(sim, kind, epsilon, episodes, checkpoints, action_seed):
    # Each call starts its OWN q, counts, policy, and random streams.
    rng = np.random.default_rng(action_seed)
    q = np.zeros((M, K))
    count = np.zeros((M, K), dtype=np.int64)
    greedy = np.zeros(M, dtype=int)
    pairs = [(s, int(a)) for s in range(M) for a in sim.actions[s]]
    snapshots = []
    total_steps, maximum_length = 0, 0
    for episode in range(1, episodes+1):
        if kind == "ES":
            s, first_action = pairs[int(rng.integers(len(pairs)))]
        else:
            s, first_action = X0_INDEX, None
        path, rewards, first = [], [], {}
        while 0 <= s < M:
            if first_action is not None:
                a, first_action = first_action, None
            elif epsilon and rng.random() < epsilon:
                actions = sim.actions[s]
                a = int(actions[rng.integers(len(actions))])
            else:
                a = int(greedy[s])
            pair = (s, a)
            first.setdefault(pair, len(path))
            path.append(pair)
            s, r = sim.step(s, a)
            rewards.append(r)
        # The behavior policy above stays fixed until the entire episode ends.
        g = 0.
        for t in range(len(path)-1, -1, -1):
            g = rewards[t] + GAMMA*g
            s, a = path[t]
            if first[(s, a)] == t:  # FIRST in forward time, not backward time
                count[s, a] += 1
                q[s, a] += (g-q[s, a])/count[s, a]
        # Improve only after all accepted returns have updated q for this episode.
        for s in {pair[0] for pair in path}:
            actions = sim.actions[s]
            greedy[s] = actions[np.argmax(q[s, actions])]  # fixed lowest-index tie rule
        total_steps += len(path)
        maximum_length = max(maximum_length, len(path))
        if episode in checkpoints:
            snapshots.append({"episode": episode, "greedy": greedy.tolist()})
            print(f"{kind}: checkpoint {episode:,}, greedy(x0)={LABELS[greedy[X0_INDEX]]}", flush=True)
    feasible_counts = [int(count[s, a]) for s, a in pairs]
    return {"kind": kind, "epsilon": epsilon, "episodes": episodes,
            "market_seed": sim.seed,
            "action_seed": action_seed, "snapshots": snapshots,
            "greedy": greedy.tolist(), "q": q.tolist(), "counts": count.tolist(),
            "mean_training_weeks": total_steps/episodes, "maximum_training_weeks": maximum_length,
            "minimum_pair_count": min(feasible_counts), "unvisited_feasible_pairs": feasible_counts.count(0)}


def run(episodes=100000, test_episodes=20000):
    model = Model()
    benchmark = policy_iteration(model)["final_value_x0"]
    checkpoints = sorted({n for n in [100, 1000, 5000, 20000, 50000, episodes] if n <= episodes})
    if len(checkpoints) < 3:
        raise ValueError("Use at least 5000 episodes to retain three checkpoints")
    pilot = []
    for a in [0, 1, 2, 3, 4]:
        greedy = np.array([a if a in actions else 0 for actions in model.actions])
        pilot.append({"portfolio": LABELS[a], "fallback": "A1 below portfolio cost",
                      **simulate_policy(model, greedy, 0., 2000, 3100+10*a)})
    runs = []
    for kind, epsilon, market_seed, action_seed in [("ES", 0., 683201, 683202),
                                                    ("eps005", .05, 683211, 683212),
                                                    ("eps025", .25, 683221, 683222)]:
        result = train(Simulator(model, market_seed), kind, epsilon, episodes, checkpoints, action_seed)
        # Exact known-law evaluation is outside the model-free training function.
        for snap in result["snapshots"]:
            greedy = np.array(snap["greedy"])
            value, residual = model.evaluate(model.policy_matrix(greedy, epsilon))
            snap.update({"value_x0": float(value[X0_INDEX]), "gap": float(benchmark-value[X0_INDEX]),
                         "portfolio_x0": LABELS[greedy[X0_INDEX]], "evaluation_residual": residual})
        result["exact_final_exit"] = model.exact_exit(model.policy_matrix(np.array(result["greedy"]), epsilon))
        runs.append(result)
    table = []
    for index, seed in [(0, 990001), (2, 990101)]:
        r = runs[index]
        greedy = np.array(r["greedy"])
        table.append({"kind": r["kind"], "epsilon": r["epsilon"],
                      "portfolio_x0": LABELS[greedy[X0_INDEX]],
                      **simulate_policy(model, greedy, r["epsilon"], test_episodes, seed)})
    result = {"benchmark_x0": benchmark, "checkpoints": checkpoints, "runs": runs,
              "pilot": pilot, "table2": table, "tie_rule": "lowest feasible menu index",
              "es_distribution": "uniform over all feasible state-action pairs",
              "epsilon_reset": "x0=40", "test_reset": "x0=40"}
    output_json("task3.json", result)
    plt = figure_style()
    fig, ax = plt.subplots(figsize=(6.4, 2.4))
    for r, color, marker, label in zip(runs, ["#174778", "#df8f28", "#167d75"], ["o", "s", "^"],
                                      ["Exploring starts (greedy)", r"On-policy $\epsilon=0.05$", r"On-policy $\epsilon=0.25$"]):
        ax.plot([s["episode"] for s in r["snapshots"]], [s["gap"] for s in r["snapshots"]],
                marker=marker, color=color, label=label, linewidth=1.5, markersize=4)
    ax.set(xscale="log", xlabel="Training episodes n (log scale)", ylabel=r"$v^*(x_0)-v_{\pi_n}(x_0)$")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=.2)
    fig.tight_layout()
    save_figure(fig, "exploration_sensitivity")
    plt.close(fig)
    for r in runs:
        print(r["kind"], "final gap", r["snapshots"][-1]["gap"], "coverage minimum", r["minimum_pair_count"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100000)
    parser.add_argument("--test-episodes", type=int, default=20000)
    args = parser.parse_args()
    if args.episodes < 5000 or args.test_episodes < 2:
        parser.error("episodes must be >=5000 and test-episodes >=2")
    run(args.episodes, args.test_episodes)
