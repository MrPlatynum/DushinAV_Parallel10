#!/usr/bin/env python3
"""Графики и таблицы ЛР10 из report/raw/*.json: python scripts/analyze.py"""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
RAW = REPORT / "raw"
VERSIONS = {
    "1d": ("«линейка», деление по x", "tab:blue", "o-"),
    "2d": ("«сетка», столбцы через копию", "tab:red", "s-"),
    "2d_vector": ("«сетка», столбцы через MPI.Create_vector", "tab:green", "^--"),
}


def load(name):
    path = RAW / f"{name}.json"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_results(rows):
    """Явная схема даёт побитово одинаковый результат во всех версиях: сравниваются хэши последнего слоя."""
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["N"], r["M"]), set()).add(r["hash"])
    for (N, M), hashes in sorted(groups.items()):
        status = "OK" if len(hashes) == 1 else "MISMATCH"
        print(f"{status}: N = {N}, M = {M}: {len(hashes)} distinct results")
        if status != "OK":
            raise SystemExit("results differ between versions")


def sequential(rows):
    seq = [r for r in rows if r["version"] == "sequential"]
    main = [r for r in seq if not r.get("sentinel")]
    sentinel = [r for r in seq if r.get("sentinel")]
    if sentinel:
        drift = sentinel[0]["loop"] / main[0]["loop"] - 1
        print(
            f"  sequential {main[0]['loop']:.2f} s, sentinel {sentinel[0]['loop']:.2f} s ({drift:+.1%})"
        )
    return main[0]


def table(name, rows):
    seq = sequential(rows)
    out = []
    for r in rows:
        if r.get("sentinel"):
            continue
        halo = r.get("halo_x", 0.0) + r.get("halo_y", 0.0)
        out.append(
            {
                "version": r["version"],
                "p": r["p"],
                "dims": "x".join(map(str, r.get("dims", [1]))),
                "loop_s": round(r["loop"], 3),
                "compute_s": round(r["compute"], 3),
                "halo_s": round(halo, 3),
                "speedup": round(seq["loop"] / r["loop"], 3),
                "efficiency": round(seq["loop"] / r["loop"] / r["p"], 3),
                "sent_per_step": r.get("sent_max", 0) // 8,
            }
        )
    with open(REPORT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    for row in out:
        print("  " + ", ".join(f"{k} {v}" for k, v in row.items()))
    return seq, out


def series(out, version):
    pts = sorted((r for r in out if r["version"] == version), key=lambda r: r["p"])
    return pts


def plot_scaling(name, title, seq, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for version, (label, color, style) in VERSIONS.items():
        pts = series(out, version)
        if not pts:
            continue
        p = [r["p"] for r in pts]
        axes[0].plot(p, [r["loop_s"] for r in pts], style, color=color, label=label)
        axes[1].plot(p, [r["speedup"] for r in pts], style, color=color, label=label)
        axes[2].plot(p, [r["efficiency"] for r in pts], style, color=color, label=label)
    procs = sorted({r["p"] for r in out})
    axes[0].axhline(seq["loop"], color="k", ls=":", lw=1, label="последовательная")
    axes[1].plot([1] + procs, [1] + procs, "k:", lw=1, label="линейное")
    axes[2].axhline(1.0, color="k", ls=":", lw=1)
    for ax in axes:
        ax.axvline(6, color="gray", ls="--", lw=0.8)
        ax.axvline(12, color="gray", ls="-.", lw=0.8)
        ax.set_xlabel("число процессов p")
        ax.set_xticks([1] + procs)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("время цикла по времени, с")
    axes[0].set_yscale("log")
    axes[1].set_ylabel("ускорение S = T_1 / T_p")
    axes[2].set_ylabel("эффективность E = S / p")
    axes[2].set_ylim(0, 1.1)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{title}; штрих — 6 ядер, штрихпунктир — 12 потоков", fontsize=10)
    fig.tight_layout()
    fig.savefig(REPORT / f"{name}.png", dpi=110)
    plt.close(fig)


def plot_phases(rows, title):
    """Счёт и обмены на шаг (максимум по процессам), мс."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, version in zip(axes, ("1d", "2d")):
        pts = sorted((r for r in rows if r["version"] == version), key=lambda r: r["p"])
        p = np.arange(len(pts))
        M = pts[0]["M"]
        compute = np.array([r["compute"] for r in pts]) * 1e3 / M
        hx = np.array([r["halo_x"] for r in pts]) * 1e3 / M
        hy = np.array([r["halo_y"] for r in pts]) * 1e3 / M
        ax.bar(p, compute, color="tab:gray", label="счёт")
        ax.bar(p, hx, bottom=compute, color="tab:orange", label="обмен по x")
        ax.bar(p, hy, bottom=compute + hx, color="tab:purple", label="обмен по y")
        ax.set_xticks(p, [f"{r['p']}\n{'x'.join(map(str, r['dims']))}" for r in pts])
        ax.set_xlabel("p и решётка процессов")
        ax.set_title(VERSIONS[version][0], fontsize=10)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("время на шаг, мс (максимум по процессам)")
    axes[0].legend(fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(REPORT / "phases.png", dpi=110)
    plt.close(fig)


def plot_volume(rows):
    """Отправлено и принято одним процессом за шаг (максимум по процессам), чисел; оценки лекции 4N и 8N / sqrt(p)."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    N = rows[0]["N"]
    for version in ("1d", "2d"):
        pts = sorted((r for r in rows if r["version"] == version), key=lambda r: r["p"])
        label, color, style = VERSIONS[version]
        ax.plot(
            [r["p"] for r in pts],
            [2 * r["sent_max"] / 8 for r in pts],
            style,
            color=color,
            label=label,
        )
    p = np.linspace(2, 16, 100)
    ax.plot(p, 4 * N + 0 * p, "k:", lw=1, label="4N (лекция, деление по x)")
    ax.plot(p, 8 * N / np.sqrt(p), "k--", lw=1, label="8N / sqrt(p) (лекция, сетка)")
    ax.set_xlabel("число процессов p")
    ax.set_ylabel("чисел за шаг на процесс")
    ax.set_title(f"Объём пересылок (N = {N})", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORT / "volume.png", dpi=110)
    plt.close(fig)


def main():
    titles = {
        "main": "N = 200, M = 4000, цикл над списками Python",
        "numpy": "N = 200, M = 4000, векторизованный шаг",
        "size": "N = 1000, M = 300, векторизованный шаг",
    }
    for name, title in titles.items():
        rows = load(name)
        if not rows:
            continue
        print(name)
        check_results(rows + load("lecture") if name == "main" else rows)
        seq, out = table(name, rows)
        plot_scaling(name, title, seq, out)
        if name == "main":
            plot_phases([r for r in rows if not r.get("sentinel")], title)
            plot_volume([r for r in rows if r["version"] != "sequential"])
    for r in load("lecture"):
        print(f"lecture kernel, sequential: {r['loop']:.2f} s")
    print(f"Saved to {REPORT}")


if __name__ == "__main__":
    main()
