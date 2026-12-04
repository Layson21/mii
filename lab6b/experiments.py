from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from lab6b import MODELS, X, Y, golden_section, loss, objective, predict, train


LABELS = {"linear": "Линейная", "quadratic": "Квадратичная", "relu": "ReLU"}
METHODS = {"gd": (12,), "sgd": (1, 4, 6), "nesterov": (1, 4, 6), "adam": (1, 4, 6)}
STYLES = {1: ":", 4: "-", 6: "--", 12: "-"}
COLORS = {1: "#b35b11", 4: "#225bae", 6: "#137655", 12: "#225bae"}
PENALTIES = (0., .3)


def plot_fits(results, grid, l2, filename):
    fig, axes = plt.subplots(3, 4, figsize=(12.8, 8), sharex=True, sharey=True,
                             layout="constrained")
    for row, model in enumerate(MODELS):
        for col, (method, batches) in enumerate(METHODS.items()):
            ax = axes[row, col]
            ax.scatter(X, Y, color="#303030", s=14, zorder=3)
            for batch in batches:
                params, _ = results[l2, model, method, batch]
                ax.plot(grid, predict(model, grid, params), STYLES[batch],
                        color=COLORS[batch], label=f"батч {batch}")
            if row == 0:
                ax.set_title(method.upper())
            if col == 0:
                ax.set_ylabel(LABELS[model] + "\ny")
            if row == 2:
                ax.set_xlabel("x")
            if row == 0:
                ax.legend(fontsize=8, loc="lower right")
            ax.grid(alpha=.22)
    fig.suptitle(f"Аппроксимация обучающей выборки, λ = {l2:g}")
    fig.savefig(filename, dpi=145)
    plt.close(fig)


def plot_history(results, filename):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, layout="constrained")
    for row, l2 in enumerate(PENALTIES):
        for col, model in enumerate(MODELS):
            ax = axes[row, col]
            for method in METHODS:
                batch = 12 if method == "gd" else 4
                _, history = results[l2, model, method, batch]
                ax.semilogy(history, label=method.upper())
            if row == 0:
                ax.set_title(LABELS[model])
            if row == 1:
                ax.set_xlabel("Эпоха")
            if col == 0:
                ax.set_ylabel(f"Потери, λ = {l2:g}")
            ax.grid(alpha=.22)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Потери на всей выборке по эпохам")
    fig.savefig(filename, dpi=145)
    plt.close(fig)


def run(output):
    """Сохраняет графики и выводит результаты экспериментов."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    z, value = golden_section(objective, .35, .65)
    print(f"Минимум: z = {z:.9f}, f(z) = {value:.9f}")
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    grid = np.linspace(0, 1, 600)
    ax.plot(grid, objective(grid))
    ax.scatter(z, value, color="#bd4315", label=f"Минимум при z ≈ {z:.6f}")
    ax.set(xlabel="z", ylabel="f(z)", title="Функция из задачи 1")
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(output / "minimum.png", dpi=145)
    plt.close(fig)

    results = {}
    grid = np.linspace(X.min(), X.max(), 250)
    for l2 in PENALTIES:
        print(f"\nλ = {l2:g}")
        print("| Метод | Батч | Линейная | Квадратичная | ReLU |")
        print("|---|---:|---:|---:|---:|")
        for method, batches in METHODS.items():
            for batch in batches:
                values = []
                for model in MODELS:
                    params, history = train(model, X, Y, method, batch, l2=l2)
                    results[l2, model, method, batch] = params, history
                    sse = loss(model, X, Y, params)
                    cell = f"{sse:.5f}" if not l2 else f"{sse:.5f} / {history[-1]:.5f}"
                    values.append(cell)
                print(f"| {method.upper()} | {batch} | " + " | ".join(values) + " |")
        for model in MODELS:
            params, _ = results[l2, model, "gd", 12]
            print(model, np.round(params, 5))
        suffix = "l2" if l2 else "plain"
        plot_fits(results, grid, l2, output / f"fits_{suffix}.png")

    plot_history(results, output / "convergence.png")


if __name__ == "__main__":
    run(Path(__file__).parent / "figures")
