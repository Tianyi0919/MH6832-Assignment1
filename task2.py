"""Task 2: policy iteration with direct evaluation and incumbent-preserving ties."""
import argparse
import numpy as np
from common import Model, M, GRID, X0_INDEX, LABELS, figure_style, save_figure, output_json
from task1 import solve as value_iteration


def solve(model, tie_tolerance=1e-12):
    greedy = np.zeros(M, dtype=int)  # A1 feasible at every wealth level
    policies, values, residuals, changes = [], [], [], []
    for j in range(1000):
        value, residual = model.evaluate(model.policy_matrix(greedy))
        policies.append(greedy.tolist())
        values.append(float(value[X0_INDEX]))
        residuals.append(residual)
        q = model.action_values(value)
        candidate = q.argmax(axis=1)
        # Preserve current portfolio if it is numerically tied for the maximum.
        improve = q[np.arange(M), candidate] > q[np.arange(M), greedy] + tie_tolerance
        changes.append(int(improve.sum()))
        if not improve.any():
            break
        greedy = np.where(improve, candidate, greedy)
    else:
        raise RuntimeError("Policy iteration did not terminate")
    vi = value_iteration(model)
    q = model.action_values(value)
    vi_greedy = np.array(vi["greedy"])
    differing = np.flatnonzero(vi_greedy != greedy)
    selected = [20, 30, 40, 50, 60, 64]
    table = [{"wealth": x, "initial": LABELS[policies[0][x-20]],
              "first_improvement": LABELS[policies[min(1, j)][x-20]],
              "final": LABELS[greedy[x-20]]} for x in selected]
    return {"tie_tolerance": tie_tolerance, "evaluation_method": "numpy.linalg.solve",
            "policies": policies, "history_x0": values, "evaluation_residuals": residuals,
            "changed_states": changes, "final_round": j, "greedy": greedy.tolist(),
            "value": value.tolist(), "final_value_x0": float(value[X0_INDEX]),
            "portfolio_x0": LABELS[greedy[X0_INDEX]], "table1": table,
            "vi_max_absolute_difference": float(np.max(np.abs(value-np.array(vi["value"])))),
            "vi_differing_wealths": GRID[differing].tolist(),
            "vi_choice_losses_at_differing_states": [float(q[s, greedy[s]]-q[s, vi_greedy[s]]) for s in differing],
            "bellman_residual": float(np.max(np.abs(q.max(axis=1)-value)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tie-tolerance", type=float, default=1e-12)
    args = parser.parse_args()
    if args.tie_tolerance < 0:
        parser.error("tie tolerance must be nonnegative")
    result = solve(Model(), args.tie_tolerance)
    output_json("task2.json", result)
    plt = figure_style()
    fig, ax = plt.subplots(figsize=(6.4, 1.85))
    ax.plot(range(len(result["history_x0"])), result["history_x0"], "o-", color="#167d75")
    ax.set(xlabel="Policy round j", ylabel=r"$v_{\pi_j}(x_0)$")
    ax.set_xticks(range(len(result["history_x0"])))
    ax.grid(alpha=.2)
    fig.tight_layout()
    save_figure(fig, "policy_iteration")
    plt.close(fig)
    print(f"Task 2: final round {result['final_round']}, v(x0)={result['final_value_x0']:.12f}, {result['portfolio_x0']}")
    print(f"VI maximum absolute difference: {result['vi_max_absolute_difference']:.3g}")


if __name__ == "__main__":
    main()
