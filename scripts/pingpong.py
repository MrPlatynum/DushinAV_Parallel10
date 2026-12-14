#!/usr/bin/env python3
"""
Цена одного обмена Sendrecv в зависимости от длины сообщения: mpiexec -n 2 python scripts/pingpong.py

Два процесса обмениваются L числами так же, как соседи в схеме (каждый одновременно отправляет и принимает).
По замерам подбирается модель T(L) = alpha + 8 beta L (alpha — задержка, beta — время на байт), и по ней
оценивается, с какого N деление на блоки выгоднее деления на полосы:
    полосы: 2 обмена по N чисел,        2 (alpha + 8 beta N);
    блоки:  4 обмена по N / sqrt(p) чисел, 4 (alpha + 8 beta N / sqrt(p));
блоки выгоднее при N > N* = alpha / (8 beta (1 - 2 / sqrt(p))).
Пишет report/raw/pingpong.json и report/pingpong.png.
"""

import json
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

REPORT = Path(__file__).resolve().parent.parent / "report"
LENGTHS = [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 131072]

comm = MPI.COMM_WORLD
if comm.Get_size() != 2:
    sys.exit("нужно ровно 2 процесса: mpiexec -n 2 python scripts/pingpong.py")
other = 1 - comm.Get_rank()

times = []
for L in LENGTHS:
    send, recv = np.ones(L), np.empty(L)
    repeats = max(20, min(20_000, 2_000_000 // L))
    for _ in range(10):
        comm.Sendrecv(send, dest=other, recvbuf=recv, source=other)
    best = np.inf
    for _ in range(5):
        comm.Barrier()
        t0 = MPI.Wtime()
        for _ in range(repeats):
            comm.Sendrecv(send, dest=other, recvbuf=recv, source=other)
        best = min(best, (MPI.Wtime() - t0) / repeats)
    times.append(comm.allreduce(best, op=MPI.MAX))

if comm.Get_rank() == 0:
    lengths = np.array(LENGTHS, dtype=float)
    T = np.array(times)
    # Наименьшие квадраты с весами 1 / T: относительная погрешность одинаково важна для коротких и длинных.
    A = np.column_stack([np.ones_like(lengths), 8 * lengths]) / T[:, None]
    alpha, beta = np.linalg.lstsq(A, np.ones_like(T), rcond=None)[0]
    crossover = {
        p: float(alpha / (8 * beta * (1 - 2 / np.sqrt(p)))) for p in (9, 16, 64, 100)
    }
    for length, t in zip(LENGTHS, times):
        print(f"L = {length:7d}: {t * 1e6:9.2f} us")
    print(
        f"alpha = {alpha * 1e6:.2f} us, beta = {beta * 1e9:.3f} ns/byte ({1 / beta / 1e9:.2f} GB/s)"
    )
    print("N* = " + ", ".join(f"{v:.0f} (p = {p})" for p, v in crossover.items()))
    REPORT.joinpath("raw").mkdir(parents=True, exist_ok=True)
    with open(REPORT / "raw" / "pingpong.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "L": LENGTHS,
                "time_s": times,
                "alpha": alpha,
                "beta": beta,
                "crossover": crossover,
            },
            f,
            indent=2,
        )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.loglog(lengths, T * 1e6, "o", label="замер")
    grid = np.logspace(0, np.log10(lengths[-1]), 100)
    ax.loglog(
        grid, (alpha + 8 * beta * grid) * 1e6, "k-", lw=1, label="alpha + 8 beta L"
    )
    for N, style in ((200, ":"), (1000, "--")):
        ax.axvline(N + 1, color="tab:blue", ls=style, lw=1, label=f"строка при N = {N}")
        ax.axvline(
            N / 4 + 2,
            color="tab:red",
            ls=style,
            lw=1,
            label=f"сторона блока 4 x 4 при N = {N}",
        )
    ax.set_xlabel("длина сообщения L, чисел")
    ax.set_ylabel("время одного Sendrecv, мкс")
    ax.set_title(
        f"alpha = {alpha * 1e6:.1f} мкс, 1 / beta = {1 / beta / 1e9:.1f} ГБ/с",
        fontsize=10,
    )
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(REPORT / "pingpong.png", dpi=110)
    plt.close(fig)
