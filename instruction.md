# Make a CFD solver fast without changing a single bit of its results

`/app/flow.py` simulates incompressible flow in a channel with obstacles (a 2D Navier-Stokes solver on a
staggered grid with an SOR pressure solver). It is pure Python and slow. `/app/README.md` describes how
to run it and the format of the results file; an example case and its results are in `/app/examples`.

Its results are the reference for downstream work, so they must not change: not a digit, not a bit.
Make `/app/flow.py` at least **4.5 times faster** while writing **byte-for-byte identical** results
files for every valid case.

```
python /app/flow.py case.json results.bin
```

Your version will be run on cases you have not seen (grids up to about 120 x 120 cells, several
obstacles, body forces, and runs where SOR does or does not converge). Every results file must be
identical to the one the original program writes. The speed-up is measured on one of those cases by
running the original and your version one after the other on the same machine.

Use only Python 3.11, its standard library and numpy. During grading the solver runs with
subprocesses, `ctypes` and the network disabled, and any compiled module it imports must come from the
standard library or numpy.
