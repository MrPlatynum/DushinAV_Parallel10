#!/usr/bin/env python3
"""
Проверка ЛР10: mpiexec -n <p> python scripts/check.py

Явная схема не содержит редукций, и каждое новое значение считается одной и той же формулой из одних и тех же
чисел, поэтому все версии и все ядра обязаны давать побитово одинаковые слои. Проверяется:
  * три ядра последовательной версии между собой;
  * «линейка» и «сетка» (copy и vector) с последовательной версией на всех записанных слоях, для всех ядер;
  * «сетка» с вытянутыми решётками 1 x p и p x 1 — так обмен по y проверяется и там, где по x соседей нет;
  * сетки с N_x != N_y, чтобы перепутанные x и y не прошли незамеченными.
"""

import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from heat2d import KERNELS, Problem, frame_indices  # noqa: E402
from heat2d_parallel import HALO, solve as solve_parallel  # noqa: E402
from heat2d_seq import solve as solve_seq  # noqa: E402

comm = MPI.COMM_WORLD
p = comm.Get_size()
failures = 0


def report(name, ok):
    global failures
    ok = comm.allreduce(bool(ok), op=MPI.LAND)
    failures += not ok
    if comm.Get_rank() == 0:
        print(f"{'ok  ' if ok else 'FAIL'} {name}", flush=True)


def topologies():
    yield "1d", comm.Create_cart(dims=[p], periods=[False], reorder=True)
    for dims in sorted({tuple(MPI.Compute_dims(p, 2)), (1, p), (p, 1)}):
        yield f"2d {dims[0]}x{dims[1]}", comm.Create_cart(
            dims=list(dims), periods=[False, False], reorder=True
        )


for N_x, N_y in ((4 * p + 7, 3 * p + 11), (3 * p + 9, 5 * p + 4)):
    problem = Problem(N_x=N_x, N_y=N_y, M=40, T=0.04)
    frames = frame_indices(problem.M, 7)
    reference = {k: solve_seq(problem, k, frames) for k in KERNELS}
    report(
        f"N = ({N_x}, {N_y}): ядра последовательной версии совпадают",
        all(np.array_equal(reference["loop"], reference[k]) for k in KERNELS),
    )
    for name, cart in topologies():
        for kernel in KERNELS:
            for halo in HALO:
                layers = solve_parallel(cart, problem, kernel, frames, halo)
                # Слои собираются на процессе 0 топологии, а при reorder=True это может быть не процесс 0 мира.
                ok = layers is None or np.array_equal(layers, reference[kernel])
                report(
                    f"N = ({N_x}, {N_y}): {name}, kernel = {kernel}, halo = {halo}", ok
                )
        cart.Free()

if comm.Get_rank() == 0:
    print("all checks passed" if failures == 0 else f"{failures} checks FAILED")
sys.exit(1 if failures else 0)
