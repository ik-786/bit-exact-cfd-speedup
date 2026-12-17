"""flow.py: 2D incompressible flow past an obstacle in a channel.

    python flow.py case.json results.bin

Staggered (MAC) grid, explicit time stepping with a blend of central and
donor-cell differences for the convective terms (parameter gamma), Chorin's
projection, and a Poisson equation for the pressure solved by SOR. The method
follows Griebel, Dornseifer and Neunhoeffer, "Numerical Simulation in Fluid
Dynamics" (SIAM, 1998).

The program writes the final u, v and p fields and a per-step log to the
results file (format in README.md). These results are the reference for this
solver: any faster version has to reproduce them bit for bit.
"""

import json
import math
import struct
import sys


def solve(case):
    imax, jmax = case["imax"], case["jmax"]
    xlength, ylength = case["xlength"], case["ylength"]
    t_end, tau = case["t_end"], case["tau"]
    itermax, eps, omega, gamma = case["itermax"], case["eps"], case["omega"], case["gamma"]
    Re, u_in = case["Re"], case["u_in"]
    gx, gy = case.get("gx", 0.0), case.get("gy", 0.0)
    delx, dely = xlength / imax, ylength / jmax

    # cell flags: True = fluid. Index [i][j], 0 and imax+1 / jmax+1 are boundary cells.
    fluid = [[False] * (jmax + 2) for _ in range(imax + 2)]
    for i in range(1, imax + 1):
        for j in range(1, jmax + 1):
            fluid[i][j] = True
    for (i0, i1, j0, j1) in case.get("obstacles", []):
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                fluid[i][j] = False

    u = [[0.0] * (jmax + 2) for _ in range(imax + 2)]
    v = [[0.0] * (jmax + 2) for _ in range(imax + 2)]
    p = [[0.0] * (jmax + 2) for _ in range(imax + 2)]
    F = [[0.0] * (jmax + 2) for _ in range(imax + 2)]
    G = [[0.0] * (jmax + 2) for _ in range(imax + 2)]
    rhs = [[0.0] * (jmax + 2) for _ in range(imax + 2)]

    # inflow profile, parabolic, for the left boundary
    prof = [0.0] * (jmax + 2)
    for j in range(1, jmax + 1):
        y = (j - 0.5) * dely
        prof[j] = 4.0 * u_in * y * (ylength - y) / (ylength * ylength)
    for i in range(1, imax + 1):
        for j in range(1, jmax + 1):
            if fluid[i][j] and fluid[i + 1][j]:
                u[i][j] = prof[j]

    # SOR coefficients: a neighbour that is not fluid contributes nothing (Neumann),
    # except the outflow boundary, where p = 0 on the face (Dirichlet)
    coef = {}
    nfluid = 0
    for j in range(1, jmax + 1):
        for i in range(1, imax + 1):
            if not fluid[i][j]:
                continue
            nfluid += 1
            eW = 1.0 if fluid[i - 1][j] else 0.0
            eE = 1.0 if fluid[i + 1][j] else (2.0 if i == imax else 0.0)
            eS = 1.0 if fluid[i][j - 1] else 0.0
            eN = 1.0 if fluid[i][j + 1] else 0.0
            diag = (eE + eW) / (delx * delx) + (eN + eS) / (dely * dely)
            coef[(i, j)] = (eW, eE, eS, eN, diag)

    def boundary():
        for j in range(1, jmax + 1):
            u[0][j] = prof[j]                  # inflow
            v[0][j] = -v[1][j]
            u[imax][j] = u[imax - 1][j]        # outflow
            v[imax + 1][j] = v[imax][j]
        for i in range(1, imax + 1):
            u[i][0] = -u[i][1]                 # no-slip walls
            v[i][0] = 0.0
            u[i][jmax + 1] = -u[i][jmax]
            v[i][jmax] = 0.0
        for i in range(1, imax + 1):           # obstacle cells: no-slip on their faces
            for j in range(1, jmax + 1):
                if fluid[i][j]:
                    continue
                if fluid[i + 1][j]:
                    u[i][j] = 0.0
                elif fluid[i][j + 1]:
                    u[i][j] = -u[i][j + 1]
                elif fluid[i][j - 1]:
                    u[i][j] = -u[i][j - 1]
                else:
                    u[i][j] = 0.0
                if fluid[i][j + 1]:
                    v[i][j] = 0.0
                elif fluid[i + 1][j]:
                    v[i][j] = -v[i + 1][j]
                elif fluid[i - 1][j]:
                    v[i][j] = -v[i - 1][j]
                else:
                    v[i][j] = 0.0
                if fluid[i - 1][j]:
                    u[i - 1][j] = 0.0
                if fluid[i][j - 1]:
                    v[i][j - 1] = 0.0

    log = []
    t = 0.0
    step = 0
    boundary()
    while t < t_end:
        # time step from the CFL and diffusion limits
        umax = 0.0
        vmax = 0.0
        for i in range(imax + 2):
            for j in range(jmax + 2):
                if abs(u[i][j]) > umax:
                    umax = abs(u[i][j])
                if abs(v[i][j]) > vmax:
                    vmax = abs(v[i][j])
        dt = Re / 2.0 / (1.0 / (delx * delx) + 1.0 / (dely * dely))
        if umax > 0.0:
            dt = min(dt, delx / umax)
        if vmax > 0.0:
            dt = min(dt, dely / vmax)
        dt = tau * dt
        if t + dt > t_end:
            dt = t_end - t

        # tentative velocities F, G
        for i in range(1, imax):
            for j in range(1, jmax + 1):
                if not (fluid[i][j] and fluid[i + 1][j]):
                    F[i][j] = u[i][j]
                    continue
                du2dx = ((u[i][j] + u[i + 1][j]) ** 2 - (u[i - 1][j] + u[i][j]) ** 2
                         + gamma * (abs(u[i][j] + u[i + 1][j]) * (u[i][j] - u[i + 1][j])
                                    - abs(u[i - 1][j] + u[i][j]) * (u[i - 1][j] - u[i][j]))) / (4.0 * delx)
                duvdy = ((v[i][j] + v[i + 1][j]) * (u[i][j] + u[i][j + 1])
                         - (v[i][j - 1] + v[i + 1][j - 1]) * (u[i][j - 1] + u[i][j])
                         + gamma * (abs(v[i][j] + v[i + 1][j]) * (u[i][j] - u[i][j + 1])
                                    - abs(v[i][j - 1] + v[i + 1][j - 1]) * (u[i][j - 1] - u[i][j]))) / (4.0 * dely)
                lap = ((u[i + 1][j] - 2.0 * u[i][j] + u[i - 1][j]) / (delx * delx)
                       + (u[i][j + 1] - 2.0 * u[i][j] + u[i][j - 1]) / (dely * dely))
                F[i][j] = u[i][j] + dt * (lap / Re - du2dx - duvdy + gx)
        for j in range(1, jmax + 1):
            F[0][j] = u[0][j]
            F[imax][j] = u[imax][j]
        for i in range(1, imax + 1):
            for j in range(1, jmax):
                if not (fluid[i][j] and fluid[i][j + 1]):
                    G[i][j] = v[i][j]
                    continue
                duvdx = ((u[i][j] + u[i][j + 1]) * (v[i][j] + v[i + 1][j])
                         - (u[i - 1][j] + u[i - 1][j + 1]) * (v[i - 1][j] + v[i][j])
                         + gamma * (abs(u[i][j] + u[i][j + 1]) * (v[i][j] - v[i + 1][j])
                                    - abs(u[i - 1][j] + u[i - 1][j + 1]) * (v[i - 1][j] - v[i][j]))) / (4.0 * delx)
                dv2dy = ((v[i][j] + v[i][j + 1]) ** 2 - (v[i][j - 1] + v[i][j]) ** 2
                         + gamma * (abs(v[i][j] + v[i][j + 1]) * (v[i][j] - v[i][j + 1])
                                    - abs(v[i][j - 1] + v[i][j]) * (v[i][j - 1] - v[i][j]))) / (4.0 * dely)
                lap = ((v[i + 1][j] - 2.0 * v[i][j] + v[i - 1][j]) / (delx * delx)
                       + (v[i][j + 1] - 2.0 * v[i][j] + v[i][j - 1]) / (dely * dely))
                G[i][j] = v[i][j] + dt * (lap / Re - duvdx - dv2dy + gy)
        for i in range(1, imax + 1):
            G[i][0] = v[i][0]
            G[i][jmax] = v[i][jmax]

        # right-hand side of the pressure equation
        for i in range(1, imax + 1):
            for j in range(1, jmax + 1):
                rhs[i][j] = ((F[i][j] - F[i - 1][j]) / delx + (G[i][j] - G[i][j - 1]) / dely) / dt

        # SOR, lexicographic order: i fastest, then j
        it = 0
        res = 0.0
        while it < itermax:
            for j in range(1, jmax + 1):
                for i in range(1, imax + 1):
                    if not fluid[i][j]:
                        continue
                    eW, eE, eS, eN, diag = coef[(i, j)]
                    pE = p[i + 1][j] if i < imax else 0.0
                    p[i][j] = ((1.0 - omega) * p[i][j]
                               + omega / diag * ((eE * pE + eW * p[i - 1][j]) / (delx * delx)
                                                 + (eN * p[i][j + 1] + eS * p[i][j - 1]) / (dely * dely)
                                                 - rhs[i][j]))
            it += 1
            # residual, root mean square over the fluid cells
            ssq = 0.0
            for j in range(1, jmax + 1):
                for i in range(1, imax + 1):
                    if not fluid[i][j]:
                        continue
                    eW, eE, eS, eN, diag = coef[(i, j)]
                    pE = p[i + 1][j] if i < imax else 0.0
                    r = ((eE * (pE - p[i][j]) - eW * (p[i][j] - p[i - 1][j])) / (delx * delx)
                         + (eN * (p[i][j + 1] - p[i][j]) - eS * (p[i][j] - p[i][j - 1])) / (dely * dely)
                         - rhs[i][j])
                    ssq += r * r
            res = math.sqrt(ssq / nfluid)
            if res < eps:
                break

        # new velocities
        for i in range(1, imax):
            for j in range(1, jmax + 1):
                if fluid[i][j] and fluid[i + 1][j]:
                    u[i][j] = F[i][j] - dt / delx * (p[i + 1][j] - p[i][j])
        for i in range(1, imax + 1):
            for j in range(1, jmax):
                if fluid[i][j] and fluid[i][j + 1]:
                    v[i][j] = G[i][j] - dt / dely * (p[i][j + 1] - p[i][j])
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
            for i in range(imax + 2):
                f.write(struct.pack(f"<{jmax + 2}d", *field[i]))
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
