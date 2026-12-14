#!/usr/bin/env python3
"""
Замеры ЛР10; сырые результаты — report/raw/<эксперимент>.json, графики и таблицы строит analyze.py.

python scripts/benchmark.py            # все эксперименты (около 25 минут)
python scripts/benchmark.py main       # N = 200, M = 4000, цикл над списками; все три версии (около 13 минут)
python scripts/benchmark.py numpy      # то же с векторизованным шагом, у «сетки» оба способа обмена по y
python scripts/benchmark.py size       # векторизованный шаг, N = 1000, M = 300 (около 3 минут)
python scripts/benchmark.py lecture    # последовательная версия с кодом лекции, N = 200, M = 4000 (около 6 минут)

Переменные окружения: MPIEXEC — путь к mpiexec, LAB10_PROCS — список чисел процессов
(по умолчанию 2,4,6,8,9,12,16).
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "report" / "raw"
PROCS = [int(v) for v in os.environ.get("LAB10_PROCS", "2,4,6,8,9,12,16").split(",")]


def run(p, script, *args):
    if p == 0:
        cmd = [sys.executable, str(ROOT / "src" / script)]
    else:
        mpiexec = os.environ.get("MPIEXEC") or shutil.which("mpiexec")
        if mpiexec is None:
            sys.exit(
                "mpiexec не найден: добавьте MPI в PATH или задайте переменную MPIEXEC"
            )
        cmd = [mpiexec, "-n", str(p), sys.executable, str(ROOT / "src" / script)]
    cmd += [str(a) for a in args] + ["--json", "--no-save"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def sweep(name, common, halos=("copy",), sentinel=False):
    """
    Последовательная версия, затем «линейка» и «сетка» (с каждым способом обмена по y) на каждом числе процессов,
    по одному запуску; результаты сохраняются после каждого запуска. sentinel — ещё один запуск последовательной
    версии в конце, чтобы заметить дрейф скорости машины.
    """
    points = [(0, "heat2d_seq.py", [])]
    for p in PROCS:
        points.append((p, "heat2d_1d.py", []))
        points += [(p, "heat2d_2d.py", ["--halo", h]) for h in halos]
    if sentinel:
        points.append((0, "heat2d_seq.py", []))
    rows = []
    for k, (p, script, extra) in enumerate(points):
        row = run(p, script, *common, *extra)
        row["sentinel"] = sentinel and k == len(points) - 1
        rows.append(row)
        print(
            f"{name:8s} {row['version']:10s} p={row['p']:<2d} dims={str(row.get('dims', '')):8s} "
            f"total {row['total']:8.2f} s, loop {row['loop']:8.2f} s",
            flush=True,
        )
        save(name, rows)
    return rows


def save(name, rows):
    RAW.mkdir(parents=True, exist_ok=True)
    with open(RAW / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


def main_series():
    sweep("main", ["--kernel", "loop"], sentinel=True)


def numpy_series():
    sweep("numpy", ["--kernel", "numpy"], halos=("copy", "vector"))


def size():
    # h = 0,004: явная схема устойчива при tau <= h^2 / (4 eps) = 1,26e-4, здесь tau = 1e-4.
    sweep(
        "size",
        ["--N", 1000, "--M", 300, "--T", 0.03, "--kernel", "numpy", "--frames", 0],
        halos=("copy", "vector"),
    )


def lecture():
    row = run(0, "heat2d_seq.py", "--kernel", "lecture")
    print(f"lecture  sequential total {row['total']:8.2f} s", flush=True)
    save("lecture", [row])


EXPERIMENTS = {
    "main": main_series,
    "numpy": numpy_series,
    "size": size,
    "lecture": lecture,
}


def main():
    for name in sys.argv[1:] or EXPERIMENTS:
        EXPERIMENTS[name]()
    print(f"Saved to {RAW}")


if __name__ == "__main__":
    main()
