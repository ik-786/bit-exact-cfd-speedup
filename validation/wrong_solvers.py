"""Plausible but wrong fast solvers, each one edit away from the reference solution.

Each entry is what an optimisation that misses one property of the original
would produce. scripts/run_local.py builds every variant from
solution/flow.py and requires it to score 0.
"""

from __future__ import annotations

from dataclasses import dataclass

SWEEP = """            for old, pw, pe, ps, pn, rc, m, full, wd, a, b in sweep_plan:"""
SWEEP_END = """                    np.copyto(old, b, where=m)
"""


@dataclass(frozen=True)
class WrongSolver:
    name: str
    fixed: str
    broken: str
    what: str


WRONG_SOLVERS = [
    WrongSolver("numpy_square",
                "    return np.array([x ** 2 for x in flat], dtype=np.float64).reshape(a.shape)",
                "    return a * a",
                "squares with numpy (x*x) where the original calls pow through x ** 2"),
    WrongSolver("pairwise_residual_sum",
                "ssq = float(np.cumsum(rr * rr)[-1]) if rr.size else 0.0",
                "ssq = float(np.sum(rr * rr))",
                "sums the squared residuals with numpy's pairwise sum"),
    WrongSolver("fsum_residual",
                "ssq = float(np.cumsum(rr * rr)[-1]) if rr.size else 0.0",
                "ssq = math.fsum((rr * rr).tolist())",
                "sums the squared residuals exactly (math.fsum) instead of in the original's order"),
    WrongSolver("reciprocal_multiply",
                "                np.divide(a, dx2, out=a)",
                "                np.multiply(a, 1.0 / dx2, out=a)",
                "multiplies by a precomputed 1/dx^2 instead of dividing by dx^2"),
    WrongSolver("reordered_laplacian",
                "        lap = (ue - 2.0 * uc + uw) / dx2 + (un - 2.0 * uc + us) / dy2",
                "        lap = (ue + uw - 2.0 * uc) / dx2 + (un + us - 2.0 * uc) / dy2",
                "reorders the terms of the u Laplacian"),
    WrongSolver("jacobi_sweep",
                "@@SWEEP@@",
                """            pc = p[Ii, Jf].copy()
            new = one_m_omega * pc + wdiag[Ii, Jf] * ((p[2:imax + 2, Jf] + p[0:imax, Jf]) / dx2
                                                     + (p[Ii, 2:jmax + 2] + p[Ii, 0:jmax]) / dy2 - rhs[Ii, Jf])
            p[Ii, Jf] = np.where(fluid[Ii, Jf], new, pc)
""",
                "vectorises SOR as one Jacobi-style update of all cells"),
    WrongSolver("red_black_sweep",
                "@@SWEEP@@",
                """            for colour in (0, 1):
                pc = p[Ii, Jf].copy()
                new = one_m_omega * pc + wdiag[Ii, Jf] * ((p[2:imax + 2, Jf] + p[0:imax, Jf]) / dx2
                                                         + (p[Ii, 2:jmax + 2] + p[Ii, 0:jmax]) / dy2 - rhs[Ii, Jf])
                ii, jj = np.meshgrid(np.arange(1, imax + 1), np.arange(1, jmax + 1), indexing="ij")
                p[Ii, Jf] = np.where(fluid[Ii, Jf] & ((ii + jj) % 2 == colour), new, pc)
""",
                "uses red-black ordering, a different iteration from lexicographic SOR"),
    WrongSolver("optimised_pure_python",
                "@@SWEEP@@",
                """            pl = pf.tolist()
            rl = rf.tolist()
            for k in sor_cells:
                pl[k] = one_m_omega * pl[k] + wl[k] * ((pl[k + NJ] + pl[k - NJ]) / dx2
                                                     + (pl[k + 1] + pl[k - 1]) / dy2 - rl[k])
            pf[:] = pl
""",
                "exact, but keeps SOR as a (well optimised) Python loop: too slow"),
]


def apply(source: str, solvers) -> str:
    start = source.index(SWEEP)
    end = source.index(SWEEP_END, start) + len(SWEEP_END)
    for s in solvers:
        if s.fixed == "@@SWEEP@@":
            source = source[:start] + s.broken + source[end:]
            if s.name == "optimised_pure_python":
                source = source.replace(
                    "    one_m_omega = 1.0 - omega\n",
                    "    one_m_omega = 1.0 - omega\n    wl = wdiag.ravel().tolist()\n"
                    "    sor_cells = [i * NJ + j for j in range(1, jmax + 1) for i in range(1, imax + 1)"
                    " if fluid[i, j]]\n", 1)
            continue
        n = source.count(s.fixed)
        if n != 1:
            raise ValueError(f"{s.name}: expected exactly one match, found {n}")
        source = source.replace(s.fixed, s.broken)
    return source
