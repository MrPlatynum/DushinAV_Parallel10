# Лабораторная работа № 10

## Параллелизация двумерного уравнения теплопроводности

| Студент | Группа | Дисциплина |
|---|---|---|
| Душин Александр Владимирович | ПИН-м-о-26-1 | Параллельные вычисления |

Явная схема для задачи (10.1) лекции 10: последовательная версия, параллельная с делением области по $x$
на топологии «линейка» и параллельная с делением по $x$ и $y$ на топологии «сетка». Обмен соседними узлами —
`Sendrecv`, столбцы по $y$ — через временные массивы, как в лекции, или через производный тип
`MPI.Create_vector`. Отчёт: [report.md](report.md).

## Установка

Windows (MPI ставится в виртуальное окружение пакетом Intel MPI `impi-rt` из `requirements-dev.txt`):

```bat
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt
set PATH=%CD%\.venv\Library\bin;%CD%\.venv\Scripts;%PATH%
```

В PowerShell последняя строка выглядит так:

```powershell
$env:PATH = "$PWD\.venv\Library\bin;$PWD\.venv\Scripts;$env:PATH"
```

Linux / WSL2:

```bash
sudo apt install openmpi-bin libopenmpi-dev
python3 -m pip install -r requirements.txt -r requirements-dev.txt
```

## Запуск

Команды выполняются из каталога `lab10/`. Параметры по умолчанию — из задания: $N_x = N_y = 200$, $M = 4000$,
$T = 4$.

```bash
python src/heat2d_seq.py --kernel numpy                    # часть 1, несколько секунд
python scripts/plot.py                                     # report/solution.png и report/animation.gif
mpiexec -n 4 python src/heat2d_1d.py                       # часть 2, «линейка»
mpiexec -n 4 python src/heat2d_2d.py                       # часть 3, «сетка» 2 x 2
mpiexec -n 4 python src/heat2d_2d.py --halo vector         # часть 3, столбцы через производный тип MPI
```

Общие параметры программ:

| Параметр | Что задаёт |
|---|---|
| `--N`, `--M`, `--T` | число интервалов по $x$ и по $y$, число шагов по времени, конечный момент |
| `--kernel lecture\|loop\|numpy` | шаг схемы: код лекции (индексация массива numpy в цикле, около 6 минут), тот же цикл над списками Python (по умолчанию, около 2 минут) или векторизованный (несколько секунд) |
| `--frames` | сколько слоёв записать в файл (по умолчанию 50) |
| `--output`, `--no-save` | файл результатов (`results_of_calculations.npz`: `x`, `y`, `t`, `u`) или без записи |
| `--json` | одна строка JSON для `benchmark.py` |

У «сетки» ещё `--halo copy|vector` — как пересылаются столбцы по $y$. Решётка процессов выбирается
`MPI.Compute_dims`: при $p = 4, 9, 16$ она квадратная, как в лекции, при остальных $p$ — ближайшая
к квадратной. Программы печатают общее время, время цикла по времени и время его фаз (максимум по процессам).

| Файл | Что внутри |
|---|---|
| `src/heat2d.py` | задача, три ядра шага, граничные условия, разбиение узлов, аргументы |
| `src/heat2d_seq.py` | часть 1 |
| `src/heat2d_parallel.py` | общая часть параллельных версий: блок процесса, обмены, сбор слоёв |
| `src/heat2d_1d.py` | часть 2, топология «линейка» |
| `src/heat2d_2d.py` | часть 3, топология «сетка» |

### Проверка

```bash
mpiexec -n 1 python scripts/check.py
mpiexec -n 4 python scripts/check.py
mpiexec -n 7 python scripts/check.py
```

`check.py` проверяет, что три ядра последовательной версии и обе параллельные версии (с обоими способами
обмена по $y$ и с решётками $p_x \times p_y$, $1 \times p$, $p \times 1$) дают побитово одинаковые слои.

## Замеры

```bash
python scripts/benchmark.py
python scripts/analyze.py
```

`benchmark.py` (около 25 минут) запускает программы на 2, 4, 6, 8, 9, 12, 16 процессах и пишет сырые результаты
в `report/raw/*.json`; отдельные эксперименты — `main`, `numpy`, `size`, `lecture` (описание — в начале файла).
`mpiexec -n 2 python scripts/pingpong.py` (несколько секунд) измеряет цену одного `Sendrecv` в зависимости от
длины сообщения и пишет `report/pingpong.png`. `analyze.py` проверяет, что все версии дали одно решение, и строит графики `report/*.png` и таблицы
`report/*.csv`. Если `mpiexec` нет в `PATH`, путь к нему задаётся переменной `MPIEXEC`, список процессов —
переменной `LAB10_PROCS`.

## Проверки кода

```bash
flake8 src/ scripts/ --max-line-length=120 && black --check src/ scripts/ && mypy src/ scripts/ --ignore-missing-imports
```
