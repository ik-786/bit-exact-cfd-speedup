# bit-exact-cfd-speedup

[![CI](https://github.com/ik-786/bit-exact-cfd-speedup/actions/workflows/ci.yml/badge.svg)](https://github.com/ik-786/bit-exact-cfd-speedup/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11-blue) ![format](https://img.shields.io/badge/format-Terminal--Bench%20%2F%20Harbor-lightgrey) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

An agent benchmark task in the [Terminal-Bench](https://www.tbench.ai/) / Harbor format, from fluid
dynamics: make a pure-Python Navier-Stokes solver at least 4.5 times faster without changing one bit
of its output.

The agent gets `flow.py`, a 2D incompressible flow solver for a channel with obstacles: staggered MAC
grid, a central/donor-cell blend for the convective terms, Chorin's projection and an SOR pressure
solver, as in Griebel, Dornseifer and Neunhoeffer's *Numerical Simulation in Fluid Dynamics*. Its
results files (the u, v and p fields and a per-step log of dt, SOR iterations and residual) are the
reference for downstream work, so the faster version has to write them byte for byte. It is graded on
8 hidden cases for exactness and on one of them, against the original on the same machine, for speed.

## Why it is hard

Speed and exactness pull in opposite directions, and the obvious move for each breaks the other.

- **SOR is Gauss-Seidel.** Each cell is updated from its west and south neighbours of the current sweep
  and its east and north neighbours of the previous one. Vectorising the sweep the usual way (all cells
  at once, or red-black colouring) is a different iteration: the pressure, the iteration counts and
  everything after them change. Leaving it as a Python loop keeps it exact but too slow, since SOR is
  by far the largest part of the run time.
- **The way through is a wavefront.** Cells on one anti-diagonal i + j = d depend only on diagonals
  d - 1 and d + 1, so a sweep can go diagonal by diagonal, each as one vector operation, and compute
  every cell from exactly the same inputs as the original. On the flattened array each diagonal is a
  strided slice. This is the step agents usually miss.
- **`x ** 2` is not `x * x`.** CPython's `**` calls libm's `pow`, which is not always the correctly
  rounded product that numpy computes for a square: on random inputs about 1 in 1200 squares differ in
  the last bit. The convective terms use `** 2`, and one flipped bit there changes the whole run.
- **The residual is a sum.** Floating-point addition is not associative. `np.sum` adds pairwise and
  `math.fsum` adds exactly; both differ from the original's left-to-right loop, the SOR stopping test
  then fires on a different iteration, and the run diverges.
- **Every expression keeps its shape.** `(a - 2b + c)` and `(a + c - 2b)` round differently, and so do
  `x / dx**2` and `x * (1 / dx**2)`.

## How it is graded

![How the task is graded](docs/grading.svg)

[`tests/test_outputs.py`](tests/test_outputs.py) runs `/app/flow.py` on each hidden case through
[`tests/sandbox.py`](tests/sandbox.py), which refuses subprocesses, `ctypes` and network connections
and checks afterwards that every compiled module imported came from the standard library or numpy (so
no C extension, numba or compiled copy of the solver). Each results file must equal the original
solver's byte for byte. Then the original ([`tests/reference_flow.py`](tests/reference_flow.py), a copy
the agent cannot touch) and the candidate run back to back on the timing case; the candidate must be
at least 4.5 times faster and still identical. Measuring both on the same machine makes the threshold
independent of how fast the grading machine is.

The reference results in [`tests/cases`](tests/cases) are produced by running the original solver
([`dev/make_cases.py`](dev/make_cases.py)); CI reproduces them on every push.

## Hidden cases

| case | grid | what it exercises |
|---|---|---|
| `square_box_block` | 100 x 100 | a long block in a square box; SOR does almost all the work; also the timing case |
| `channel_two_blocks` | 120 x 30 | two staggered blocks, gamma 0.5 |
| `buoyant_channel` | 80 x 40 | body forces in x and y, low Reynolds number |
| `central_differences` | 90 x 24 | gamma 0, pure central differences |
| `sor_never_converges` | 70 x 28 | eps 1e-7 with 40 iterations: SOR stops on its limit every step |
| `thin_channel_wall_step` | 96 x 8 | an 8-cell channel with a step on the wall, diagonals of one to eight cells |
| `block_near_outflow` | 64 x 32 | a block two cells from the outflow, gamma 1 (donor cell) |
| `empty_channel` | 60 x 20 | no obstacle, Poiseuille flow, SOR converging in one iteration |

## Validation

`python scripts/run_local.py --all` runs the verifier on the reference solution, on the original
program and on 8 wrong solutions, each the reference with one edit
([`validation/wrong_solvers.py`](validation/wrong_solvers.py)).

| program | exact on hidden cases | speed-up on the timing case | reward |
|---|---|---|---|
| reference solution (wavefront SOR) | 8 of 8 | about 6.7x | 1 |
| original program, unchanged | 8 of 8 | 1x | 0 |
| `optimised_pure_python`: everything vectorised, SOR an optimised Python loop | 8 of 8 | about 3.1x | 0 |
| `numpy_square`: `a * a` instead of `a ** 2` | 0 of 8 | | 0 |
| `pairwise_residual_sum`: `np.sum` for the residual | 0 of 8 | | 0 |
| `fsum_residual`: `math.fsum` for the residual | 0 of 8 | | 0 |
| `reordered_laplacian`: `(a + c - 2b)` for `(a - 2b + c)` | 0 of 8 | | 0 |
| `reciprocal_multiply`: `* (1 / dx**2)` for `/ dx**2` in SOR | 2 of 8 | | 0 |
| `jacobi_sweep`: SOR vectorised over all cells at once | 0 of 8 | | 0 |
| `red_black_sweep`: red-black ordering | 0 of 8 | | 0 |

Speed-ups are on Python 3.11 with numpy 2.1.3 on one CPU; the deck-by-deck exactness table is
printed by `python scripts/run_local.py --matrix`.

## Layout

```text
instruction.md               the task statement the agent sees
task.toml                    metadata and time limits
environment/Dockerfile       python:3.11-slim with numpy and pytest
environment/app/             flow.py (the original), README.md, an example case with its results
solution/flow.py             reference solution: fast and bit-exact
solution/solve.sh            installs it as /app/flow.py
tests/test.sh                runs the verifier, writes /logs/verifier/reward.txt (1 = pass)
tests/test_outputs.py        exactness on every case, speed on the timing case
tests/sandbox.py             runs the solver without subprocesses, ctypes or foreign native code
tests/reference_flow.py      copy of the original, for the reference results and the timing run
tests/cases/                 hidden cases and their reference results
validation/wrong_solvers.py  the wrong solutions, as exact edits of the reference
dev/make_cases.py            builds the cases and their reference results
scripts/run_local.py         runs the task without Docker
```

## Running it

With Docker:

```bash
docker build -t task-env environment
# reference solution, expect 1
docker run --rm -v "$PWD/tests:/tests" -v "$PWD/solution:/solution" task-env \
  bash -c "bash /solution/solve.sh && bash /tests/test.sh; cat /logs/verifier/reward.txt"
# the original program, expect 0 (exact but too slow)
docker run --rm -v "$PWD/tests:/tests" task-env bash -c "bash /tests/test.sh; cat /logs/verifier/reward.txt"
```

Without Docker (Python 3.11, numpy and pytest), from the repository root:

```bash
python scripts/run_local.py --oracle
python scripts/run_local.py --solution my_flow.py
python scripts/run_local.py --all
python scripts/run_local.py --matrix
```

## Notes

- The hidden cases and the reference solution are public in this repository, so the task suits
  demonstration and agent development, not contamination-free evaluation. For a private benchmark, keep
  `tests/cases/`, `solution/` and `validation/` out of any public copy.
- `x ** 2` goes through the C library's `pow`. The reference results were made with glibc on x86-64,
  as in the task image; on a platform with a different `pow` the original itself would write different
  files.
- The speed threshold sits between the reference solution (about 6.7x) and the best exact solution
  that keeps SOR in Python (about 3.1x), so an exact solver passes only with a vectorised sweep.

## Related

- [fortran-fatigue-port](https://github.com/ik-786/fortran-fatigue-port): port a 1990s Fortran fatigue
  program to Python, matching its certified reports character for character.
- [water-network-sim-repair](https://github.com/ik-786/water-network-sim-repair): repair a water
  network simulator with 11 defects that each show in only one hydraulic regime.
- [terminal-bench-engineering-tasks](https://github.com/ik-786/terminal-bench-engineering-tasks): power
  flow, truss and multi-revolution Lambert tasks.
- [reward-hacking-detector](https://github.com/ik-786/reward-hacking-detector): flags agents that pass
  tests without solving the task.

## License

MIT
