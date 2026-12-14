#!/usr/bin/env python3
"""
Часть 3: параллельная явная схема с двумерным делением области на топологии «сетка».

Решётка процессов p_x x p_y выбирается MPI.Compute_dims: для p = 4, 9, 16 она квадратная, как в лекции,
для остальных p — ближайшая к квадратной (6 = 3 x 2, 8 = 4 x 2, 12 = 4 x 3). Каждый процесс получает
прямоугольный блок узлов и на каждом шаге обменивается с соседями по x строками (непрерывны в памяти)
и по y столбцами (не непрерывны: --halo copy — через временные массивы, как в лекции, --halo vector — через
производный тип MPI.Create_vector).

Запуск: mpiexec -n 4 python src/heat2d_2d.py [--N 200] [--M 4000] [--kernel loop] [--halo copy|vector]
"""

from mpi4py import MPI

from heat2d_parallel import main


def grid_topology(comm):
    dims = MPI.Compute_dims(comm.Get_size(), 2)
    return comm.Create_cart(dims=dims, periods=[False, False], reorder=True)


if __name__ == "__main__":
    main(grid_topology, "2d")
