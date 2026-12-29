"""Cross-check mixed SNU-LUT solvers against dense, explicitly assembled problems."""

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import block_diag

from snulut.converter import GID, LENGTH, catalogue, joint_fit, sensitivities, tag
from snulut.core import Layer, edge_values, forward_layer


def layer(rng, d, h):
    def draw(*shape):
        return rng.normal(0, 0.27, shape).astype("f4")

    return Layer(draw(d, h, 9), draw(d, h), draw(h), 6)


def hats(grid, samples):
    return np.column_stack([np.interp(samples, grid, row) for row in np.eye(len(grid))])


def test_fit():
    rng = np.random.default_rng(59)
    d, h = 4, 3
    L = layer(rng, d, h)
    tags = np.array(
        [
            [tag(0, 5), 0, 0],
            [tag(1, 8, 4), tag(2, 12), 0],
            [0, tag(3, 10, 6), 0],
            [tag(3, 4), tag(0, 3), 0],
        ],
        "u1",
    )
    x = rng.uniform(-1.3, 1.3, (41, d)).astype("f4")
    x[:2] = np.array([[-1.0], [1.0]])
    sens = (np.ones((h, len(x))),) * 2
    grids, prior, score = catalogue(L, x, sens)
    np.testing.assert_array_equal(score[0], score[1])
    np.testing.assert_array_equal(score[:, :, 0], 0.0)
    pick = np.arange(d * h), GID[tags.ravel()]
    X = grids[pick].reshape(d, h, 24)
    T0 = prior[pick].reshape(d, h, 24)
    ref = np.linspace(-1, 1, 129)
    truth = edge_values(L, np.repeat(ref[:, None], d, axis=1)).astype(float)
    y = forward_layer(L, x + 0.035)  # student and teacher inputs intentionally differ
    fp = edge_values(L, x).astype(float)
    lam = 0.37
    for n in (7, 20, 41):  # dual, mixed, primal
        T = T0.copy()
        joint_fit(L, x[:n], y[:n], np.ascontiguousarray(x[:n].T, dtype=float), tags, T, X, lam)
        np.testing.assert_array_equal(T[tags == 0], T0[tags == 0])
        for j in (0, 1):
            idx = np.flatnonzero(tags[:, j])
            coords = [X[i, j, : LENGTH[tags[i, j]]] for i in idx]
            P = block_diag(*(hats(g, ref) for g in coords))
            F = truth[:, idx, j].T.ravel()
            A = np.column_stack([hats(g, x[:n, i]) for g, i in zip(coords, idx)])
            Y = y[:n, j] - fp[:n, tags[:, j] == 0, j].sum(axis=1)
            mask = np.arange(24) < LENGTH[tags[:, j], None]
            np.testing.assert_allclose(
                T0[:, j][mask], np.linalg.lstsq(P, F, rcond=None)[0], rtol=1e-10, atol=2e-12
            )
            # Fit an explicit free intercept, without using the converter's centering.
            w = np.sqrt(n * lam / len(ref))
            B = np.vstack([np.c_[A, np.ones(n)], np.c_[P * w, np.zeros(len(P))]])
            exact = np.linalg.lstsq(B, np.r_[Y, F * w], rcond=None)[0]
            np.testing.assert_allclose(T[:, j][mask], exact[:-1], rtol=1e-10, atol=2e-12)


def test_jacobian():
    rng = np.random.default_rng(73)
    model = [layer(rng, 4, 5), layer(rng, 5, 3), layer(rng, 3, 2)]
    inputs = [rng.uniform(-1.6, 1.6, (17, L.base.shape[0])).astype("f4") for L in model]
    inputs[2] = forward_layer(model[1], inputs[1])
    sens = sensitivities(model, inputs)
    full, top = sens[0]
    # The final identity Jacobian has a degenerate largest singular value.
    for score in sens[-1]:
        np.testing.assert_allclose(score, 1.0)

    def suffix(x):
        for L in model[1:]:
            u = np.clip(x, -1, 1)
            basis = BSpline(np.linspace(-2, 2, 13), np.eye(9), 3)(u)
            x = np.einsum("nir,ijr->nj", basis, L.weight) + u @ L.base + L.bias
        return x

    x = inputs[1].astype(float)
    step = 1e-5
    J = np.stack([(suffix(x + v) - suffix(x - v)) / (2 * step) for v in step * np.eye(5)], axis=2)
    np.testing.assert_allclose(full.T, (J**2).sum(1), rtol=5e-5, atol=2e-7)
    eig, Q = np.linalg.eigh(J.transpose(0, 2, 1) @ J)
    np.testing.assert_allclose(top.T, eig[:, -1, None] * Q[:, :, -1] ** 2, rtol=5e-5, atol=2e-7)


if __name__ == "__main__":
    test_fit()
    test_jacobian()
    print("SNU-LUT: dense projection, mixed primal/dual fit and finite-difference Jacobian OK")
