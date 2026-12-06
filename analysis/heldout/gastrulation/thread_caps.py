"""Thread capping before heavy imports for the gastrulation scripts (wraps _lib.core.limit_threads; also sets the
numba cache folder under scratch_dir)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402


def set_threads(n: int = 6):
    os.environ.setdefault("NUMBA_CACHE_DIR", str(P.scratch("numba_cache")))
    from _lib.core import limit_threads

    limit_threads(n)
