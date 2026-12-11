"""Process-level runtime settings for headless (Colab subprocess) execution. Stdlib only; safe to call repeatedly.

Phase 06 failure: the Colab kernel exports MPLBACKEND=module://matplotlib_inline.backend_inline. A training subprocess in
the project venv inherits it, the venv has no `matplotlib_inline`, and `import matplotlib` itself raises
"Key backend: ... is not a valid value for backend" -- so matplotlib.use("Agg") placed after the import never runs.
Also: stdout of a child process is a pipe, so Python block-buffers it and progress appears only in large bursts."""
from __future__ import annotations

import os
import sys

HEADLESS_BACKEND = "Agg"


def configure_headless_matplotlib() -> str | None:
    """Force the Agg backend BEFORE matplotlib is imported (overrides any inherited MPLBACKEND). If matplotlib is already
    imported in this process, switch it to Agg. Returns the inherited value that was overridden (for the log)."""
    inherited = os.environ.get("MPLBACKEND")
    os.environ["MPLBACKEND"] = HEADLESS_BACKEND
    if "matplotlib" in sys.modules:
        import matplotlib
        matplotlib.use(HEADLESS_BACKEND, force=True)
    return inherited if inherited not in (None, HEADLESS_BACKEND) else None


def line_buffered_stdio() -> None:
    """Flush stdout/stderr at every newline even when they are pipes (independent of PYTHONUNBUFFERED)."""
    os.environ.setdefault("PYTHONUNBUFFERED", "1")     # inherited by grandchildren
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)
        except (AttributeError, ValueError):            # replaced/closed streams (e.g. pytest capture)
            pass


def child_env(extra: dict | None = None) -> dict:
    """Environment for subprocesses started by the notebook / helpers: unbuffered, headless, no hub kernels."""
    env = dict(os.environ)
    env.update({"PYTHONUNBUFFERED": "1", "MPLBACKEND": HEADLESS_BACKEND, "USE_HUB_KERNELS": "NO"})
    env.update(extra or {})
    return env
