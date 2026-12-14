#!/usr/bin/env python3
"""
Визуализация решения: python scripts/plot.py [results_of_calculations.npz]
Пишет report/solution.png (u(x, y) в шесть моментов времени) и report/animation.gif (как в лекции, pcolormesh
по всем записанным слоям). Шкала цвета общая для всех кадров, иначе изменение уровня не видно.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

REPORT = Path(__file__).resolve().parent.parent / "report"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results_of_calculations.npz"
    results = np.load(path)
    x, y, t, u = results["x"], results["y"], results["t"], results["u"]
    xx, yy = np.meshgrid(x, y, indexing="ij")
    vmin, vmax = u.min(), u.max()

    fig, axes = plt.subplots(2, 3, figsize=(13, 8.2))
    shown = np.searchsorted(t, np.linspace(t[0], t[-1], 6))
    for ax, k in zip(axes.flat, shown):
        image = ax.pcolormesh(
            xx, yy, u[k], shading="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax
        )
        ax.set_aspect("equal")
        ax.set_title(f"t = {t[k]:.2f}", fontsize=10)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.colorbar(image, ax=axes, label="u", shrink=0.8)
    fig.suptitle(
        f"Решение задачи (10.1), N_x = {len(x) - 1}, N_y = {len(y) - 1}", fontsize=11
    )
    fig.savefig(REPORT / "solution.png", dpi=100)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    mesh = ax.pcolormesh(
        xx, yy, u[0], shading="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax
    )
    fig.colorbar(mesh, ax=ax, label="u")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    def animate(i):
        mesh.set_array(u[i].ravel())
        ax.set_title(f"t = {t[i]:.2f}")
        return (mesh,)

    animation = FuncAnimation(fig, animate, interval=100, frames=len(t))
    animation.save(REPORT / "animation.gif", writer=PillowWriter(fps=10), dpi=70)
    plt.close(fig)
    print(f"Saved to {REPORT}")


if __name__ == "__main__":
    main()
