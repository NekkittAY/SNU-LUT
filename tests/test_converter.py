"""End-to-end checks for the public API."""

import numpy as np

from demo import example
from snulut import Converter, forward, pack_weights, predict, select


def test_converter():
    model, cal, val, test = example()
    c = Converter(model, cal)
    assert c.manual(1) == pack_weights(model, "FP32")
    np.testing.assert_array_equal(predict(c.manual(1), test), forward(model, test))
    for a in [0, 2 / 33, 7 / 33, 21 / 33, 1]:
        blob = c.manual(a)
        assert c.low <= len(blob) <= c.cap(a)
        assert np.isfinite(predict(blob, test)).all()
    front, blobs = c.frontier(val)
    assert select(front, 0) == front[0][0]
    assert select(front, 1) == front[-1][0]
    assert all(x[1] < y[1] and x[2] > y[2] for x, y in zip(front, front[1:]))
    chosen, alpha = c.automatic(val)
    assert alpha == select(front, 0.5) and chosen == blobs[alpha]
    for bad in (cal[:0], cal[:, :1], np.full_like(cal, np.nan)):
        with np.testing.assert_raises(ValueError):
            Converter(model, bad)
        with np.testing.assert_raises(ValueError):
            c.automatic(bad)
    with np.testing.assert_raises(ValueError):
        c.manual(1.1)
    with np.testing.assert_raises(ValueError):
        select(front, -0.1)


if __name__ == "__main__":
    test_converter()
    print("SNU-LUT: FP32 parity, byte budgets, Pareto selection and input checks OK")
