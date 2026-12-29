"""Exact multiple-choice knapsack. Compile in this directory with
g++ -O3 -march=native -std=c++17 -fPIC -shared knapsack.cpp -o _knapsack.so
"""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _load():
    lib = ct.CDLL(str(Path(__file__).resolve().with_name("_knapsack.so")))
    fn = lib.snulut_knapsack

    def arr(dtype, ndim):
        return np.ctypeslib.ndpointer(dtype=dtype, ndim=ndim, flags=("C_CONTIGUOUS", "ALIGNED"))

    fn.argtypes = [ct.c_int] * 3 + [
        arr(np.float64, 2),
        arr(np.int32, 1),
        arr(np.int64, 1),
        arr(np.int32, 2),
    ]
    fn.restype = ct.c_int
    return fn


def allocate(loss, costs, budgets):
    """Return original column indices, shape (len(budgets), n_edges).

    Each budget is an inclusive cap on the sum of per-edge costs in bytes.
    A +inf entry in the loss array disables an option for that edge.
    The DP optimizes additive estimated loss, not the measured network NRMSE.
    """
    loss = np.require(loss, dtype=np.float64, requirements=["A", "C"])
    costs, budgets = np.asarray(costs), np.atleast_1d(budgets)
    if (
        loss.ndim != 2
        or not loss.size
        or loss.shape[1] > 65536
        or np.any(np.isnan(loss))
        or np.any(loss < 0)
    ):
        raise ValueError("Expected nonnegative loss matrix with 1..65536 columns")
    if (
        costs.shape != (loss.shape[1],)
        or not np.issubdtype(costs.dtype, np.integer)
        or np.min(costs) < 1
        or np.max(costs) > np.iinfo(np.int32).max
    ):
        raise ValueError("Expected a positive integer cost per candidate")
    if (
        budgets.ndim != 1
        or not budgets.size
        or not np.issubdtype(budgets.dtype, np.integer)
        or np.min(budgets) < 0
        or np.max(budgets) > np.iinfo(np.int64).max
    ):
        raise ValueError("Expected nonempty vector of integer byte budgets")
    costs = np.require(costs, dtype=np.int32, requirements=["A", "C"])
    budgets = np.require(budgets, dtype=np.int64, requirements=["A", "C"])
    out = np.empty((len(budgets), len(loss)), np.int32)
    status = _load()(*loss.shape, len(budgets), loss, costs, budgets, out)
    if status == 1:
        raise ValueError("Infeasible assignment or insufficient budget")
    if status in (2, 3):
        raise MemoryError("Knapsack state space too large")
    if status:
        raise RuntimeError("Knapsack trace invariant failed")
    return out
