"""Run after building snulut/_grids.so. No task labels or benchmark fitting."""

import numpy as np

from snulut.grids import optimize


def mse(f, x):
    samples = np.linspace(-1, 1, 129)
    P = np.stack([np.interp(samples, x, col) for col in np.eye(len(x))], axis=1)
    y = np.linalg.lstsq(P, f, rcond=None)[0]
    return np.mean((P @ y - f) ** 2)


def test_grids():
    rng = np.random.default_rng(349)
    t = np.linspace(-1, 1, 129)
    edges = [
        0 * t,
        t + 3.0,
        t**2,
        1.0e-6 * np.cos(10 * t),
        1.0e5 * np.cos(4 * t) + 1.0e6 * t,
        np.maximum(0, t - 0.65),
        np.sin(t * 7),
        np.exp(-100 * (t - 0.5) ** 2),
    ]
    edges += list(rng.normal(size=(8, 129)))
    F = np.asarray(edges)
    for m in (3, 4, 5, 8, 10, 16, 24):
        xs = optimize(F, m)
        assert np.isfinite(xs).all()
        assert (xs[:, 0] == -1).all() and (xs[:, -1] == 1).all()
        uniform = np.linspace(-1, 1, m)
        assert np.allclose(xs[:2], uniform)
        assert np.min(np.diff(xs, axis=1)) >= 2 / 64 - 1.0e-12
        for quant in [np.round((xs + 1) * 127.5), np.round((xs + 1) * 32767.5), xs.astype("f2")]:
            assert np.min(np.diff(quant, axis=1)) > 0
        e0 = np.array([mse(f, uniform) for f in edges])
        e1 = np.array([mse(f, x) for f, x in zip(edges, xs)])
        assert np.all(e1 <= e0 * (1 + 1e-8) + 1e-24)
        assert e1[7] < e0[7] * 0.98
        print(m, "knots: median guard SSE ratio", np.median(e1[2:] / e0[2:]))
    print("grid tests passed")


if __name__ == "__main__":
    test_grids()
