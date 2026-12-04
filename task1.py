"""Task 1: synchronous value iteration from v_0=0, Figure 1."""
import argparse
import numpy as np
from common import Model, M, X0_INDEX, LABELS, figure_style, save_figure, output_json


def solve(model, tolerance=1e-10):
    value = np.zeros(M)
    history = [float(value[X0_INDEX])]
    for sweep in range(1, 100001):
        new_value = model.action_values(value).max(axis=1)
        delta = float(np.max(np.abs(new_value-value)))
        value = new_value
        history.append(float(value[X0_INDEX]))
        if delta <= tolerance:
            break
    else:
        raise RuntimeError("Value iteration did not converge")
    greedy = model.action_values(value).argmax(axis=1)
    return {"tolerance": tolerance, "sweeps": sweep, "last_delta": delta,
            "history_x0": history, "value": value.tolist(), "greedy": greedy.tolist(),
            "final_value_x0": float(value[X0_INDEX]), "portfolio_x0": LABELS[greedy[X0_INDEX]],
            "bellman_residual": float(np.max(np.abs(model.action_values(value).max(axis=1)-value)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    args = parser.parse_args()
    if args.tolerance <= 0:
        parser.error("tolerance must be positive")
    result = solve(Model(), args.tolerance)
    output_json("task1.json", result)
    plt = figure_style()
    fig, ax = plt.subplots(figsize=(6.4, 1.85))
    ax.plot(result["history_x0"], color="#174778", linewidth=1.8)
    ax.set(xlabel="Sweep k", ylabel=r"$v_k(x_0)$")
    ax.grid(alpha=.2)
    fig.tight_layout()
    save_figure(fig, "value_iteration")
    plt.close(fig)
    print(f"Task 1: {result['sweeps']} sweeps, v(x0)={result['final_value_x0']:.12f}, {result['portfolio_x0']}")


if __name__ == "__main__":
    main()
