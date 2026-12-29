"""Variable projection of a batch of edges onto movable knot grids."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _load():
    lib = ct.CDLL(str(Path(__file__).resolve().with_name("_grids.so")))
    fn = lib.snulut_optimize
    arr = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
    fn.argtypes = [arr, ct.c_int, ct.c_int, arr]
    fn.restype = None
    return fn


def optimize(F, m):
    """F[e] has 129 equally spaced values on [-1,1]. Return E x m free knots.

    The left/right endpoints remain fixed. This is a local continuous solve,
    followed by coordinate encoding and reprojection in the caller.
    """
    if not isinstance(m, (int, np.integer)) or not 3 <= m <= 24:
        raise ValueError("Expected 3..24 knots")
    F = np.require(F, dtype=np.float64, requirements=["C", "A"])
    if F.ndim != 2 or F.shape[1] != 129 or not np.isfinite(F).all():
        raise ValueError("Expected an E x 129 finite matrix")
    X = np.empty((len(F), m))
    _load()(F, len(F), int(m), X)
    return X
