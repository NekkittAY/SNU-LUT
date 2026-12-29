"""Small independent exhaustive check. Run make check."""

from itertools import product

import numpy as np

from snulut.knapsack import allocate


def test_knapsack():
    rng = np.random.default_rng(81531)
    for rep in range(125):
        e, c = rng.integers(1, 6, size=2)
        loss = rng.integers(0, 20, size=(e, c)).astype(float)
        loss[rng.random(loss.shape) < 0.2] = np.inf
        loss[:, 0] = rng.random(e)
        if rep % 2:
            loss[:, 0] = 50
        costs = rng.integers(1, 11, c) * rng.integers(1, 4)
        ids = np.asarray(list(product(range(c), repeat=e)))
        values = loss[np.arange(e), ids].sum(1)
        sizes = costs[ids].sum(1)
        cheapest = sizes[np.isfinite(values)].min()
        for budgets in [
            np.arange(cheapest, max(sizes) + 5),
            rng.integers(cheapest, max(sizes) + 1, 3),
            [max(sizes) + 123, cheapest],
        ]:
            chosen = allocate(loss, costs, budgets)
            assert chosen.shape == (len(budgets), e)
            assert np.all(costs[chosen].sum(1) <= budgets)
            np.testing.assert_allclose(
                loss[np.arange(e), chosen].sum(1),
                [values[sizes <= b].min() for b in budgets],
                rtol=1e-14,
            )
        try:
            allocate(loss, costs, [cheapest - 1])
        except ValueError:
            pass
        else:
            raise AssertionError("Expected infeasibility")
    wide = np.arange(513, 0, -1)[None, :]
    np.testing.assert_array_equal(
        allocate(wide, np.arange(1, 514), [1, 30, 512, 513])[:, 0], [0, 29, 511, 512]
    )
    np.testing.assert_array_equal(allocate(np.ones((4, 3)), [21, 15, 15], [100])[0], [1] * 4)


if __name__ == "__main__":
    test_knapsack()
    print("Exact allocation verified by exhaustive enumeration")
