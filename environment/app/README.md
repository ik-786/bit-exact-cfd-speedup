# flow.py

2D incompressible flow in a channel with rectangular obstacles (MAC grid, projection method, SOR
pressure solver), after Griebel, Dornseifer and Neunhoeffer, *Numerical Simulation in Fluid Dynamics*.

```
python flow.py case.json results.bin
```

## Case file

| key | meaning |
|---|---|
| `imax`, `jmax` | interior cells in x and y |
| `xlength`, `ylength` | domain size |
| `t_end` | end time |
| `tau` | safety factor on the time step |
| `itermax`, `eps`, `omega` | SOR: iteration limit, residual tolerance, relaxation factor |
| `gamma` | upwind weight in the convective terms (0 = central, 1 = donor cell) |
| `Re` | Reynolds number |
| `u_in` | peak of the parabolic inflow profile |
| `gx`, `gy` | body force (optional, default 0) |
| `obstacles` | list of `[i0, i1, j0, j1]` cell ranges, inclusive, that are solid |

## Results file (little-endian)

| bytes | content |
|---|---|
| 4 | `FLW1` |
| 4 + 4 | `imax`, `jmax` (int32) |
| 8 (imax+2)(jmax+2), three times | `u`, `v`, `p` (float64), index `[i][j]` with `j` fastest, boundary cells included |
| 4 | number of time steps n (int32) |
| 32 n | per step: step (int32), t, dt (float64), SOR iterations (int32), final residual (float64) |
