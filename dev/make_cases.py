"""Builds the hidden cases and their reference results.

    python dev/make_cases.py            # write tests/cases/*.json and *.bin (takes several minutes)
    python dev/make_cases.py --check    # recompute and fail if any committed result differs (CI)

Each result is what the original solver (tests/reference_flow.py, identical to
environment/app/flow.py) writes for the case. The fast solver has to reproduce
these files byte for byte.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT / "tests" / "reference_flow.py"
CASES = ROOT / "tests" / "cases"
EXAMPLES = ROOT / "environment" / "app" / "examples"

BASE = {"tau": 0.5, "eps": 1e-3, "omega": 1.7, "gamma": 0.9, "Re": 100.0, "u_in": 1.0, "itermax": 100}

HIDDEN = {
    # also the timing case: square box, a long block, SOR does most of the work
    "square_box_block": dict(imax=100, jmax=100, xlength=4.0, ylength=4.0, t_end=0.6, itermax=150,
                             omega=1.85, Re=200.0, obstacles=[[20, 29, 42, 57]]),
    "channel_two_blocks": dict(imax=120, jmax=30, xlength=12.0, ylength=3.0, t_end=3.0, gamma=0.5,
                               obstacles=[[20, 25, 8, 14], [55, 60, 17, 23]]),
    "buoyant_channel": dict(imax=80, jmax=40, xlength=4.0, ylength=2.0, t_end=1.5, gx=0.3, gy=-0.8,
                            Re=60.0, obstacles=[[18, 23, 15, 26]]),
    "central_differences": dict(imax=90, jmax=24, xlength=7.5, ylength=2.0, t_end=4.0, gamma=0.0,
                                Re=40.0, obstacles=[[25, 29, 9, 16]]),
    "sor_never_converges": dict(imax=70, jmax=28, xlength=5.0, ylength=2.0, t_end=1.2, eps=1e-7,
                                itermax=40, omega=1.5, obstacles=[[15, 19, 11, 17]]),
    "thin_channel_wall_step": dict(imax=96, jmax=8, xlength=12.0, ylength=1.0, t_end=5.0, Re=30.0,
                                   obstacles=[[30, 41, 1, 3]]),
    "block_near_outflow": dict(imax=64, jmax=32, xlength=4.0, ylength=2.0, t_end=2.0, gamma=1.0,
                               Re=120.0, obstacles=[[52, 61, 12, 20]]),
    "empty_channel": dict(imax=60, jmax=20, xlength=6.0, ylength=2.0, t_end=3.0, omega=1.6,
                          obstacles=[]),
}

EXAMPLE = {"small_channel_block": dict(imax=48, jmax=16, xlength=6.0, ylength=2.0, t_end=2.0,
                                       obstacles=[[12, 15, 6, 10]])}


def build(params):
    case = dict(BASE)
    case.update(params)
    return case


def run_reference(case: dict) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        cpath, rpath = Path(tmp) / "case.json", Path(tmp) / "out.bin"
        cpath.write_text(json.dumps(case))
        subprocess.run([sys.executable, str(REFERENCE), str(cpath), str(rpath)], check=True)
        return rpath.read_bytes()


def main() -> int:
    check = "--check" in sys.argv
    stale = []
    for folder, group in ((CASES, HIDDEN), (EXAMPLES, EXAMPLE)):
        folder.mkdir(parents=True, exist_ok=True)
        for name, params in group.items():
            case = build(params)
            text = json.dumps(case, indent=1) + "\n"
            data = run_reference(case)
            jpath, bpath = folder / f"{name}.json", folder / f"{name}.bin"
            if check:
                if jpath.read_text() != text or bpath.read_bytes() != data:
                    stale.append(name)
            else:
                jpath.write_text(text)
                bpath.write_bytes(data)
            print(f"{name}: {len(data)} bytes")
    if stale:
        print("out of date:", ", ".join(stale))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
