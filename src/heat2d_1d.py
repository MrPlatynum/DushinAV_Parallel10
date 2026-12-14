#!/usr/bin/env python3
"""
Часть 2: параллельная явная схема с одномерным делением области (по x) на топологии «линейка».

Каждый процесс получает полосу узлов по x целиком по y; соседям на каждом шаге уходит по строке из N_y + 1
чисел — она непрерывна в памяти, копировать не нужно.

Запуск: mpiexec -n 4 python src/heat2d_1d.py [--N 200] [--M 4000] [--kernel lecture|loop|numpy]
"""

from heat2d_parallel import main


def linear_topology(comm):
    return comm.Create_cart(dims=[comm.Get_size()], periods=[False], reorder=True)


if __name__ == "__main__":
    main(linear_topology, "1d")
