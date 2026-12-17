"""flow.py, fast version: same results as the reference, bit for bit.

    python flow.py case.json results.bin

What makes it fast and what keeps it exact:

- Everything that is a pure element-wise update (tentative velocities F and G,
  the right-hand side, the velocity correction, boundary values) is done with
  numpy on whole arrays, with the operations in the reference's exact order.
  Element-wise IEEE arithmetic gives the same bits whether done one at a time
  or in an array.
- The one exception is ``x ** 2``: CPython calls libm's pow, which is not
  always the correctly rounded x*x that numpy computes for a square. Those
  squares go through Python's own ``**`` (pow) element by element.
- SOR is Gauss-Seidel: each cell uses its west and south neighbours from the
  current sweep and its east and north neighbours from the previous one. All
  cells on one anti-diagonal i + j = d depend only on diagonals d - 1 and
  d + 1, so the sweep is done diagonal by diagonal, each as one vector update.
  On the flattened array a diagonal is a strided slice, so no gathering is
  needed. This visits the cells in a different order but computes every cell
  from exactly the same inputs, so the result is identical.
- The residual is a sum of squares; floating-point addition is not
  associative, so it is accumulated in the reference's order (j outer, i
  inner) with a sequential cumulative sum, not numpy's pairwise sum.
"""

import json
import math
import struct
import sys

import numpy as np


def pow2(a):
    """Element-wise a ** 2 exactly as CPython computes it for floats (libm pow)."""
    flat = a.ravel().tolist()
    return np.array([x ** 2 for x in flat], dtype=np.float64).reshape(a.shape)


def solve(case):
    imax, jmax = case["imax"], case["jmax"]
    xlength, ylength = case["xlength"], case["ylength"]
    t_end, tau = case["t_end"], case["tau"]
    itermax, eps, omega, gamma = case["itermax"], case["eps"], case["omega"], case["gamma"]
    Re, u_in = case["Re"], case["u_in"]
    gx, gy = case.get("gx", 0.0), case.get("gy", 0.0)
    delx, dely = xlength / imax, ylength / jmax
    dx2, dy2 = delx * delx, dely * dely
    NI, NJ = imax + 2, jmax + 2

    fluid = np.zeros((NI, NJ), dtype=bool)
    fluid[1:imax + 1, 1:jmax + 1] = True
    for (i0, i1, j0, j1) in case.get("obstacles", []):
        fluid[i0:i1 + 1, j0:j1 + 1] = False

    u = np.zeros((NI, NJ))
    v = np.zeros((NI, NJ))
    p = np.zeros((NI, NJ))
    F = np.zeros((NI, NJ))
    G = np.zeros((NI, NJ))
    rhs = np.zeros((NI, NJ))

    prof = np.zeros(NJ)
    for j in range(1, jmax + 1):
        y = (j - 0.5) * dely
        prof[j] = 4.0 * u_in * y * (ylength - y) / (ylength * ylength)
    uface = np.zeros((NI, NJ), dtype=bool)  # u faces between two fluid cells, i = 1..imax-1
    uface[1:imax, 1:jmax + 1] = fluid[1:imax, 1:jmax + 1] & fluid[2:imax + 1, 1:jmax + 1]
    vface = np.zeros((NI, NJ), dtype=bool)  # v faces between two fluid cells, j = 1..jmax-1
    vface[1:imax + 1, 1:jmax] = fluid[1:imax + 1, 1:jmax] & fluid[1:imax + 1, 2:jmax + 1]
    init = np.zeros((NI, NJ), dtype=bool)
    init[1:imax + 1, 1:jmax + 1] = fluid[1:imax + 1, 1:jmax + 1] & fluid[2:imax + 2, 1:jmax + 1]
    u[init] = np.broadcast_to(prof, (NI, NJ))[init]

    # SOR coefficients per cell
    eW = np.zeros((NI, NJ))
    eE = np.zeros((NI, NJ))
    eS = np.zeros((NI, NJ))
    eN = np.zeros((NI, NJ))
    inner = (slice(1, imax + 1), slice(1, jmax + 1))
    eW[inner] = np.where(fluid[0:imax, 1:jmax + 1], 1.0, 0.0)
    eE[inner] = np.where(fluid[2:imax + 2, 1:jmax + 1], 1.0, 0.0)
    eE[imax, 1:jmax + 1] = np.where(fluid[imax, 1:jmax + 1], 2.0, 0.0)  # outflow face, p = 0
    eS[inner] = np.where(fluid[1:imax + 1, 0:jmax], 1.0, 0.0)
    eN[inner] = np.where(fluid[1:imax + 1, 2:jmax + 2], 1.0, 0.0)
    eW[~fluid] = eE[~fluid] = eS[~fluid] = eN[~fluid] = 0.0
    diag = np.ones((NI, NJ))
    diag[fluid] = ((eE + eW) / dx2 + (eN + eS) / dy2)[fluid]
    wdiag = np.zeros((NI, NJ))
    wdiag[fluid] = omega / diag[fluid]
    nfluid = int(fluid.sum())

    # anti-diagonals of the interior as strided slices of the flattened arrays
    stride = NJ - 1
    diagonals = []
    flat_fluid = fluid.ravel()
    for d in range(2, imax + jmax + 1):
        i_lo, i_hi = max(1, d - jmax), min(imax, d - 1)
        if i_lo > i_hi:
            continue
        start = i_lo * NJ + (d - i_lo)
        stop = i_hi * NJ + (d - i_hi) + 1
        sl = slice(start, stop, stride)
        m = flat_fluid[sl]
        if not m.any():
            continue
        diagonals.append((sl, slice(start - NJ, stop - NJ, stride), slice(start + NJ, stop + NJ, stride),
                          slice(start - 1, stop - 1, stride), slice(start + 1, stop + 1, stride),
                          m.copy(), m.all()))
    fl = {name: arr.ravel() for name, arr in (("eW", eW), ("eE", eE), ("eS", eS), ("eN", eN), ("wd", wdiag))}
    # A coefficient e is 0, 1 or 2, and wherever it is not 1 the neighbour it multiplies is a
    # boundary or obstacle cell whose pressure is +0.0 for the whole run. So e * p_neighbour
    # equals p_neighbour bit for bit, and the multiplications can be dropped.
    dwd = [fl["wd"][s[0]].copy() for s in diagonals]
    buf_a = [np.empty(len(w)) for w in dwd]
    buf_b = [np.empty(len(w)) for w in dwd]
    one_m_omega = 1.0 - omega

    # residual in reference order: j outer, i inner, fluid cells only
    res_order = np.argwhere(fluid.T)  # rows (j, i) sorted by j then i
    res_i, res_j = res_order[:, 1], res_order[:, 0]

    # obstacle boundary handling, precomputed per obstacle cell in reference order
    obst = [(i, j) for i in range(1, imax + 1) for j in range(1, jmax + 1) if not fluid[i, j]]

    def boundary():
        js = slice(1, jmax + 1)
        u[0, js] = prof[js]
        v[0, js] = -v[1, js]
        u[imax, js] = u[imax - 1, js]
        v[imax + 1, js] = v[imax, js]
        is_ = slice(1, imax + 1)
        u[is_, 0] = -u[is_, 1]
        v[is_, 0] = 0.0
        u[is_, jmax + 1] = -u[is_, jmax]
        v[is_, jmax] = 0.0
        for i, j in obst:
            if fluid[i + 1, j]:
                u[i, j] = 0.0
            elif fluid[i, j + 1]:
                u[i, j] = -u[i, j + 1]
            elif fluid[i, j - 1]:
                u[i, j] = -u[i, j - 1]
            else:
                u[i, j] = 0.0
            if fluid[i, j + 1]:
                v[i, j] = 0.0
            elif fluid[i + 1, j]:
                v[i, j] = -v[i + 1, j]
            elif fluid[i - 1, j]:
                v[i, j] = -v[i - 1, j]
            else:
                v[i, j] = 0.0
            if fluid[i - 1, j]:
                u[i - 1, j] = 0.0
            if fluid[i, j - 1]:
                v[i, j - 1] = 0.0

    pf = p.ravel()
    rf = rhs.ravel()
    # views into p and rhs for every diagonal, made once: they always show the current values
    sweep_plan = [(pf[sc], pf[sw], pf[se], pf[ss], pf[sn], rf[sc], m, full, wd, a, b)
                  for (sc, sw, se, ss, sn, m, full), wd, a, b in zip(diagonals, dwd, buf_a, buf_b)]
    log = []
    t = 0.0
    step = 0
    boundary()
    I = slice(1, imax)        # u faces i = 1..imax-1
    Jf = slice(1, jmax + 1)
    Ii = slice(1, imax + 1)   # v faces i = 1..imax
    Jv = slice(1, jmax)
    while t < t_end:
        umax = max(0.0, float(np.abs(u).max()))
        vmax = max(0.0, float(np.abs(v).max()))
        dt = Re / 2.0 / (1.0 / dx2 + 1.0 / dy2)
        if umax > 0.0:
            dt = min(dt, delx / umax)
        if vmax > 0.0:
            dt = min(dt, dely / vmax)
        dt = tau * dt
        if t + dt > t_end:
            dt = t_end - t

        # F on u faces
        uc, ue, uw = u[I, Jf], u[2:imax + 1, Jf], u[0:imax - 1, Jf]
        un, us = u[I, 2:jmax + 2], u[I, 0:jmax]
        vc, ve = v[I, Jf], v[2:imax + 1, Jf]
        vs, vse = v[I, 0:jmax], v[2:imax + 1, 0:jmax]
        du2dx = (pow2(uc + ue) - pow2(uw + uc)
                 + gamma * (np.abs(uc + ue) * (uc - ue) - np.abs(uw + uc) * (uw - uc))) / (4.0 * delx)
        duvdy = ((vc + ve) * (uc + un) - (vs + vse) * (us + uc)
                 + gamma * (np.abs(vc + ve) * (uc - un) - np.abs(vs + vse) * (us - uc))) / (4.0 * dely)
        lap = (ue - 2.0 * uc + uw) / dx2 + (un - 2.0 * uc + us) / dy2
        Fn = uc + dt * (lap / Re - du2dx - duvdy + gx)
        F[I, Jf] = np.where(uface[I, Jf], Fn, uc)
        F[0, Jf] = u[0, Jf]
        F[imax, Jf] = u[imax, Jf]

        # G on v faces
        vc, vn, vw, ve = v[Ii, Jv], v[Ii, 2:jmax + 1], v[0:imax, Jv], v[2:imax + 2, Jv]
        vs = v[Ii, 0:jmax - 1]
        uc, un = u[Ii, Jv], u[Ii, 2:jmax + 1]
        uw, unw = u[0:imax, Jv], u[0:imax, 2:jmax + 1]
        duvdx = ((uc + un) * (vc + ve) - (uw + unw) * (vw + vc)
                 + gamma * (np.abs(uc + un) * (vc - ve) - np.abs(uw + unw) * (vw - vc))) / (4.0 * delx)
        dv2dy = (pow2(vc + vn) - pow2(vs + vc)
                 + gamma * (np.abs(vc + vn) * (vc - vn) - np.abs(vs + vc) * (vs - vc))) / (4.0 * dely)
        lap = (ve - 2.0 * vc + vw) / dx2 + (vn - 2.0 * vc + vs) / dy2
        Gn = vc + dt * (lap / Re - duvdx - dv2dy + gy)
        G[Ii, Jv] = np.where(vface[Ii, Jv], Gn, vc)
        G[Ii, 0] = v[Ii, 0]
        G[Ii, jmax] = v[Ii, jmax]

        rhs[Ii, Jf] = ((F[Ii, Jf] - F[0:imax, Jf]) / delx + (G[Ii, Jf] - G[Ii, 0:jmax]) / dely) / dt

        # SOR by anti-diagonals
        it = 0
        res = 0.0
        while it < itermax:
            for old, pw, pe, ps, pn, rc, m, full, wd, a, b in sweep_plan:
                # new = (1 - omega) * p + omega/diag * ((pE + pW)/dx2 + (pN + pS)/dy2 - rhs),
                # evaluated in that order, into preallocated buffers
                np.add(pe, pw, out=a)
                np.divide(a, dx2, out=a)
                np.add(pn, ps, out=b)
                np.divide(b, dy2, out=b)
                np.add(a, b, out=a)
                np.subtract(a, rc, out=a)
                np.multiply(wd, a, out=a)
                if full:
                    np.multiply(old, one_m_omega, out=b)
                    np.add(b, a, out=old)
                else:
                    np.multiply(old, one_m_omega, out=b)
                    np.add(b, a, out=b)
                    np.copyto(old, b, where=m)
            it += 1
            pc = p[Ii, Jf]
            r = ((eE[Ii, Jf] * (p[2:imax + 2, Jf] - pc) - eW[Ii, Jf] * (pc - p[0:imax, Jf])) / dx2
                 + (eN[Ii, Jf] * (p[Ii, 2:jmax + 2] - pc) - eS[Ii, Jf] * (pc - p[Ii, 0:jmax])) / dy2
                 - rhs[Ii, Jf])
            rr = r[res_i - 1, res_j - 1]
            ssq = float(np.cumsum(rr * rr)[-1]) if rr.size else 0.0
            res = math.sqrt(ssq / nfluid)
            if res < eps:
                break

        u[I, Jf] = np.where(uface[I, Jf], F[I, Jf] - dt / delx * (p[2:imax + 1, Jf] - p[I, Jf]), u[I, Jf])
        v[Ii, Jv] = np.where(vface[Ii, Jv], G[Ii, Jv] - dt / dely * (p[Ii, 2:jmax + 1] - p[Ii, Jv]), v[Ii, Jv])
        boundary()

        t += dt
        step += 1
        log.append((step, t, dt, it, res))
    return u, v, p, log


def write_results(path, case, u, v, p, log):
    imax, jmax = case["imax"], case["jmax"]
    with open(path, "wb") as f:
        f.write(struct.pack("<4sii", b"FLW1", imax, jmax))
        for field in (u, v, p):
            f.write(np.ascontiguousarray(field, dtype="<f8").tobytes())
        f.write(struct.pack("<i", len(log)))
        for step, t, dt, it, res in log:
            f.write(struct.pack("<iddid", step, t, dt, it, res))


def main():
    with open(sys.argv[1]) as f:
        case = json.load(f)
    u, v, p, log = solve(case)
    write_results(sys.argv[2], case, u, v, p, log)


if __name__ == "__main__":
    main()
