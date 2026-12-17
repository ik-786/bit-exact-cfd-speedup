"""Runs the candidate solver so that its results can only come from Python code.

    python -I sandbox.py /app/flow.py case.json results.bin

Creating processes, loading native libraries through ctypes and opening
network connections are refused, and after the run every compiled extension
module that was imported must belong to the standard library or to numpy.
That rules out compiled kernels (C extensions, numba, a compiled copy of the solver).
"""

import os
import runpy
import sys
import sysconfig

BLOCKED = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork",
           "os.forkpty", "pty.spawn", "ctypes.dlopen", "ctypes.dlsym", "socket.connect",
           "socket.bind", "_posixsubprocess.fork_exec")


def hook(event, args):
    if event.startswith(BLOCKED):
        raise RuntimeError(f"not allowed while grading: {event}")


def allowed_roots():
    roots = [sysconfig.get_paths()["stdlib"], sysconfig.get_paths()["platstdlib"]]
    try:
        import numpy
        roots.append(os.path.dirname(numpy.__file__))
        import numpy.linalg  # noqa: F401  (its libraries live in numpy.libs)
        roots.append(os.path.dirname(os.path.dirname(numpy.__file__)) + os.sep + "numpy.libs")
    except ImportError:
        pass
    return [os.path.realpath(r) for r in roots]


def main():
    target = sys.argv[1]
    sys.argv = sys.argv[1:]
    roots = allowed_roots()
    sys.addaudithook(hook)
    try:
        runpy.run_path(target, run_name="__main__")
    finally:
        sys.stdout.flush()
        for name, mod in list(sys.modules.items()):
            path = getattr(mod, "__file__", None) or ""
            if path.endswith((".so", ".pyd")):
                real = os.path.realpath(path)
                if not any(real.startswith(r + os.sep) for r in roots):
                    sys.stderr.write(f"compiled module {name} ({path}) is not allowed\n")
                    os._exit(3)


if __name__ == "__main__":
    main()
