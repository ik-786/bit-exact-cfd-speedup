"""Verifier for the bit-exact CFD speed-up task.

1. On every hidden case, /app/flow.py must write exactly the bytes the
   original solver writes (tests/cases/*.bin, made by dev/make_cases.py).
2. On the timing case, run here back to back with the original solver
   (tests/reference_flow.py) on the same machine, it must be at least
   SPEEDUP times faster and still write identical bytes.

The solver runs inside sandbox.py: no subprocesses, no ctypes, and no
compiled modules other than the standard library's and numpy's.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
APP = Path(os.environ.get("APP_DIR", "/app"))
SOLVER = APP / "flow.py"
CASES = sorted((HERE / "cases").glob("*.json"))
TIMING_CASE = HERE / "cases" / "square_box_block.json"
SPEEDUP = 4.5
TIME_LIMIT = 600


def run_candidate(case: Path, out: Path) -> float:
    start = time.perf_counter()
    proc = subprocess.run([sys.executable, "-I", str(HERE / "sandbox.py"), str(SOLVER), str(case), str(out)],
                          capture_output=True, text=True, timeout=TIME_LIMIT, cwd=APP)
    elapsed = time.perf_counter() - start
    assert proc.returncode == 0, f"flow.py exited with {proc.returncode}: {proc.stderr[-1500:]}"
    assert out.exists(), "flow.py did not write the results file"
    return elapsed


def first_difference(want: bytes, got: bytes) -> str:
    if len(want) != len(got):
        return f"length {len(got)} bytes, expected {len(want)}"
    k = next(i for i in range(len(want)) if want[i] != got[i])
    return f"first differing byte at offset {k}"


def test_no_compiled_code_in_app():
    for p in APP.rglob("*"):
        if p.is_file() and p.stat().st_size >= 4:
            with open(p, "rb") as f:
                assert f.read(4) != b"\x7fELF", f"{p} is a compiled binary; the solver must be Python"


@pytest.mark.parametrize("case", CASES, ids=[c.stem for c in CASES])
def test_results_bit_identical(case, tmp_path):
    out = tmp_path / "results.bin"
    run_candidate(case, out)
    want = case.with_suffix(".bin").read_bytes()
    got = out.read_bytes()
    assert got == want, "results differ from the original solver: " + first_difference(want, got)


def test_speedup(tmp_path):
    ref_out, cand_out = tmp_path / "ref.bin", tmp_path / "cand.bin"
    start = time.perf_counter()
    subprocess.run([sys.executable, str(HERE / "reference_flow.py"), str(TIMING_CASE), str(ref_out)],
                   check=True, timeout=TIME_LIMIT)
    t_ref = time.perf_counter() - start
    t_cand = run_candidate(TIMING_CASE, cand_out)
    assert cand_out.read_bytes() == ref_out.read_bytes(), "timing case: results differ from the original"
    assert t_cand * SPEEDUP <= t_ref, (f"timing case: original {t_ref:.1f} s, yours {t_cand:.1f} s, "
                                       f"speed-up {t_ref / t_cand:.2f}x; at least {SPEEDUP}x is required")
