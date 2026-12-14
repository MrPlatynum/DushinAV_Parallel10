#!/usr/bin/env python3
"""
Параллельная явная схема на декартовой топологии: общая часть частей 2 и 3.

Топология создаётся в heat2d_1d.py («линейка», делится только x) или heat2d_2d.py («сетка», делятся x и y).
Узлы каждого направления делятся между процессами как в лекции. Процесс хранит два слоя своего блока вместе
с соседними узлами («расширенный» блок) и сам заполняет начальный слой: u_init вычисляется в каждом узле
независимо, рассылать его не нужно. После шага соседи обмениваются граничными строками и столбцами через
Sendrecv; отсутствующий сосед — MPI.PROC_NULL (его даёт Shift), и половина обмена с ним пустая.
Слои для файла собираются на процессе 0 топологии через Gatherv в конце.
"""

import numpy as np
from mpi4py import MPI

from heat2d import (
    KERNELS,
    block_sizes,
    frame_indices,
    parser,
    print_summary,
    problem_from_args,
    save_frames,
    set_boundary,
    u_init,
)

__all__ = ["HALO", "solve", "main"]

HALO = ("copy", "vector")


def _bounds(coord, dims, total):
    """Свои узлы [lo, hi) и расширенный отрезок [lo_aux, hi_aux) процесса с координатой coord."""
    rcounts, displs = block_sizes(total, dims)
    lo, hi = int(displs[coord]), int(displs[coord] + rcounts[coord])
    return lo, hi, max(lo - 1, 0), min(hi + 1, total)


class _Halo:
    """Обмен соседними узлами расширенного блока u формы (n_x, n_y) по x и, если y делится, по y."""

    def __init__(self, comm_cart, shape, mode):
        self.comm, self.mode = comm_cart, mode
        self.left, self.right = comm_cart.Shift(direction=0, disp=1)
        self.down = self.up = MPI.PROC_NULL
        if comm_cart.Get_dim() == 2:
            self.down, self.up = comm_cart.Shift(direction=1, disp=1)
        n_x, n_y = shape
        self.n_y = n_y
        if mode == "vector":
            # Столбец u[:, j] — n_x чисел с шагом n_y; тип описывает его без копирования.
            self.column = MPI.DOUBLE.Create_vector(n_x, 1, n_y).Commit()
        else:
            self.send, self.recv = np.empty(n_x), np.empty(n_x)
        exists = [
            r != MPI.PROC_NULL for r in (self.left, self.right, self.down, self.up)
        ]
        self.sent = 8 * (n_y * (exists[0] + exists[1]) + n_x * (exists[2] + exists[3]))

    def exchange_x(self, u):
        # Строки u[i] непрерывны в памяти: последняя своя — правому соседу, в левую соседнюю — от левого.
        self.comm.Sendrecv(
            u[-2], dest=self.right, sendtag=0, recvbuf=u[0], source=self.left, recvtag=0
        )
        self.comm.Sendrecv(
            u[1], dest=self.left, sendtag=1, recvbuf=u[-1], source=self.right, recvtag=1
        )

    def exchange_y(self, u):
        if self.down == self.up == MPI.PROC_NULL:
            return
        if self.mode == "vector":
            flat, col, n_y = u.reshape(-1), self.column, self.n_y
            self.comm.Sendrecv([flat[n_y - 2:], 1, col], dest=self.up, sendtag=2,
                               recvbuf=[flat, 1, col], source=self.down, recvtag=2)  # fmt: skip
            self.comm.Sendrecv([flat[1:], 1, col], dest=self.down, sendtag=3,
                               recvbuf=[flat[n_y - 1:], 1, col], source=self.up, recvtag=3)  # fmt: skip
            return
        # Как в лекции: столбец копируется во временный массив, принятый — из временного массива в столбец.
        self.send[:] = u[:, -2]
        self.comm.Sendrecv(
            self.send,
            dest=self.up,
            sendtag=2,
            recvbuf=self.recv,
            source=self.down,
            recvtag=2,
        )
        if self.down != MPI.PROC_NULL:
            u[:, 0] = self.recv
        self.send[:] = u[:, 1]
        self.comm.Sendrecv(
            self.send,
            dest=self.down,
            sendtag=3,
            recvbuf=self.recv,
            source=self.up,
            recvtag=3,
        )
        if self.up != MPI.PROC_NULL:
            u[:, -1] = self.recv

    def free(self):
        if self.mode == "vector":
            self.column.Free()


def solve(comm_cart, problem, kernel="loop", frames=None, halo="copy", timer=None):
    """
    Слои с номерами frames (только на процессе 0 топологии); timer — словарь времени фаз этого процесса
    и объёма пересылок за шаг. comm_cart — топология с одним (делится x) или двумя (x и y) измерениями.
    """
    rank, dims = comm_cart.Get_rank(), comm_cart.Get_topo()[0]
    coords = comm_cart.Get_coords(rank)
    dims_xy = (dims[0], dims[1] if len(dims) == 2 else 1)
    coords_xy = (coords[0], coords[1] if len(coords) == 2 else 0)
    x, y, t = problem.x, problem.y, problem.t
    step = KERNELS[kernel]
    frames = frame_indices(problem.M, 0) if frames is None else frames
    position = {m: k for k, m in enumerate(frames)}

    ix, iy = _bounds(coords_xy[0], dims_xy[0], len(x)), _bounds(
        coords_xy[1], dims_xy[1], len(y)
    )
    x_aux, y_aux = x[ix[2]:ix[3]], y[iy[2]:iy[3]]  # fmt: skip
    own = (slice(ix[0] - ix[2], ix[1] - ix[2]), slice(iy[0] - iy[2], iy[1] - iy[2]))
    sides = {
        "left": coords_xy[0] == 0,
        "right": coords_xy[0] == dims_xy[0] - 1,
        "bottom": coords_xy[1] == 0,
        "top": coords_xy[1] == dims_xy[1] - 1,
    }

    u = u_init(x_aux[:, None], y_aux[None, :])
    set_boundary(u, x_aux, y_aux, t[0], **sides)
    new = u.copy()
    exchange = _Halo(comm_cart, u.shape, halo)
    kept = np.empty((len(frames), ix[1] - ix[0], iy[1] - iy[0]), dtype=np.float64)
    if 0 in position:
        kept[position[0]] = u[own]
    phases = {"compute": 0.0, "halo_x": 0.0, "halo_y": 0.0}
    comm_cart.Barrier()
    for m in range(problem.M):
        t0 = MPI.Wtime()
        step(u, new, problem.h_x, problem.h_y, problem.tau, problem.eps)
        set_boundary(new, x_aux, y_aux, t[m + 1], **sides)
        t1 = MPI.Wtime()
        exchange.exchange_x(new)
        t2 = MPI.Wtime()
        exchange.exchange_y(new)
        t3 = MPI.Wtime()
        phases["compute"] += t1 - t0
        phases["halo_x"] += t2 - t1
        phases["halo_y"] += t3 - t2
        u, new = new, u
        if m + 1 in position:
            kept[position[m + 1]] = u[own]
    exchange.free()

    layers = _gather(comm_cart, kept, dims_xy, len(x), len(y))
    if timer is not None:
        timer.update(phases)
        timer["sent_bytes_per_step"] = exchange.sent
    return layers


def _gather(comm_cart, kept, dims_xy, n_x, n_y):
    """Блоки всех процессов на процессе 0: Gatherv непрерывных блоков, затем раскладка по координатам."""
    rank, size = comm_cart.Get_rank(), comm_cart.Get_size()
    blocks = []
    for r in range(size):
        coords = comm_cart.Get_coords(r)
        cx, cy = coords[0], coords[1] if len(coords) == 2 else 0
        bx, by = _bounds(cx, dims_xy[0], n_x), _bounds(cy, dims_xy[1], n_y)
        blocks.append((bx[0], bx[1], by[0], by[1]))
    counts = np.array([(b[1] - b[0]) * (b[3] - b[2]) for b in blocks])
    displs = np.concatenate(([0], np.cumsum(counts)[:-1]))
    n_frames = kept.shape[0]
    buf = np.empty(n_frames * counts.sum()) if rank == 0 else None
    # Блок процесса со всеми кадрами — один непрерывный кусок, поэтому Gatherv один на все кадры.
    comm_cart.Gatherv(
        kept.reshape(-1),
        [buf, counts * n_frames, displs * n_frames, MPI.DOUBLE],
        root=0,
    )
    if rank != 0:
        return None
    layers = np.empty((n_frames, n_x, n_y))
    for (x0, x1, y0, y1), d, c in zip(blocks, displs * n_frames, counts):
        layers[:, x0:x1, y0:y1] = buf[d:d + c * n_frames].reshape(n_frames, x1 - x0, y1 - y0)  # fmt: skip
    return layers


def main(make_cart, version):
    """make_cart(comm) возвращает топологию; version — имя версии в выводе."""
    p = parser("Явная схема для двумерной задачи, параллельная версия")
    p.add_argument(
        "--halo",
        choices=HALO,
        default="copy",
        help="обмен столбцами по y: copy — через временные массивы, как в лекции; vector — производный тип MPI",
    )
    args = p.parse_args()
    if args.no_save:
        # Файл пишет процесс 0 топологии; при reorder=True это не обязательно процесс 0 COMM_WORLD.
        args.output = ""
    comm = MPI.COMM_WORLD
    start = MPI.Wtime()
    problem = problem_from_args(args)
    frames = frame_indices(args.M, args.frames)
    comm_cart = make_cart(comm)
    timer: dict = {}
    comm.Barrier()
    t0 = MPI.Wtime()
    layers = solve(comm_cart, problem, args.kernel, frames, args.halo, timer)
    loop = comm.allreduce(MPI.Wtime() - t0, op=MPI.MAX)
    sent = timer.pop("sent_bytes_per_step")
    sent_max, sent_total = comm.allreduce(sent, op=MPI.MAX), comm.allreduce(
        sent, op=MPI.SUM
    )
    phases = {k: comm.allreduce(v, op=MPI.MAX) for k, v in timer.items()}
    dims = list(comm_cart.Get_topo()[0])
    comm_cart.Free()
    if layers is not None:
        total = MPI.Wtime() - start
        save_frames(args.output, problem, frames, layers)
        if args.halo == "vector":
            version += "_vector"
        extra = {
            "dims": dims,
            "halo": args.halo,
            "sent_max": sent_max,
            "sent_total": sent_total,
        }
        print_summary(
            args,
            version,
            comm.Get_size(),
            {"total": total, "loop": loop, **phases},
            layers[-1],
            extra,
        )
