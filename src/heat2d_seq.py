#!/usr/bin/env python3
"""
Часть 1: последовательная явная схема для задачи (10.1).
Запуск: python src/heat2d_seq.py [--N 200] [--M 4000] [--kernel lecture|loop|numpy]

В отличие от лекции хранятся только два слоя (а не все M + 1: при N = 200, M = 4000 это 1,3 ГБ) и слои
для файла результатов.
"""

import time

import numpy as np

from heat2d import (
    KERNELS,
    frame_indices,
    parser,
    print_summary,
    problem_from_args,
    save_frames,
    set_boundary,
    u_init,
)

__all__ = ["solve", "main"]


def solve(problem, kernel="loop", frames=None, timer=None):
    """Слои с номерами frames; timer — словарь, куда записывается время шагов."""
    x, y, t = problem.x, problem.y, problem.t
    step = KERNELS[kernel]
    frames = frame_indices(problem.M, 0) if frames is None else frames
    position = {m: k for k, m in enumerate(frames)}
    layers = np.empty((len(frames), len(x), len(y)), dtype=np.float64)

    u = u_init(x[:, None], y[None, :])
    set_boundary(u, x, y, t[0])
    new = u.copy()
    if 0 in position:
        layers[position[0]] = u
    compute = 0.0
    for m in range(problem.M):
        t0 = time.perf_counter()
        step(u, new, problem.h_x, problem.h_y, problem.tau, problem.eps)
        set_boundary(new, x, y, t[m + 1])
        compute += time.perf_counter() - t0
        u, new = new, u
        if m + 1 in position:
            layers[position[m + 1]] = u
    if timer is not None:
        timer["compute"] = compute
    return layers


def main():
    args = parser(
        "Явная схема для двумерной задачи, последовательная версия"
    ).parse_args()
    start = time.perf_counter()
    problem = problem_from_args(args)
    frames = frame_indices(args.M, args.frames)
    timer: dict = {}
    t0 = time.perf_counter()
    layers = solve(problem, args.kernel, frames, timer)
    loop = time.perf_counter() - t0
    total = time.perf_counter() - start
    save_frames(args.output, problem, frames, layers)
    print_summary(
        args, "sequential", 1, {"total": total, "loop": loop, **timer}, layers[-1]
    )


if __name__ == "__main__":
    main()
