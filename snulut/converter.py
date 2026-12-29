"""SNU-LUT: calibrated mixed-format converter for cubic KANs (g=6)."""

import ctypes as ct
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve

from . import codec
from .core import Layer, edge_values, forward, forward_layer, spline_features
from .grids import optimize
from .knapsack import allocate
from .weights import pack_weights, read_weights

LENS = [3, 4, 5, 6, 8, 10, 12, 16, 20, 24]
TAGS = np.arange(201, dtype=int)
GRID = np.where(TAGS == 0, -1, (TAGS - 1) // 50)
BITS = np.where(TAGS == 0, 0, (TAGS - 1) // 10 % 5 + 4)
LENGTH = np.where(TAGS == 0, 0, np.array(LENS)[(TAGS - 1) % 10])
GID = np.maximum(0, GRID * 10 + (TAGS - 1) % 10)
COORDB = np.where(GRID > 0, (LENGTH - 2) * np.where(GRID == 1, 1, 2), 0)
VALUEB = (LENGTH * BITS + 7) // 8
COST = np.where(TAGS == 0, 41, 5 + COORDB + VALUEB)


def tag(kind, m, bits=8):
    return 1 + 50 * kind + (bits - 4) * 10 + LENS.index(m)


_lib = ct.CDLL(str(Path(__file__).with_name("_candidates.so").resolve()))


def pointer(dtype):
    return np.ctypeslib.ndpointer(dtype=dtype, flags=("C_CONTIGUOUS", "ALIGNED"))


I, D = ct.c_int, pointer(np.float64)
_lib.catalogue.argtypes = [I, I, I] + [D] * 8
_lib.design.argtypes = [I, I, I, D, pointer(np.int32), D, D, D, I]
_lib.rounded.argtypes = [
    I,
    I,
    I,
    D,
    pointer(np.uint8),
    D,
    D,
    I,
    pointer(np.float32),
    pointer(np.int8),
]
for f in [_lib.catalogue, _lib.design, _lib.rounded]:
    f.restype = None


def arr(x):
    return np.ascontiguousarray(x, dtype="d")


def _batch(x, width, name):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not len(x) or x.shape[1] != width or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a nonempty finite array of shape (n, {width})")
    return x


def _snapshot(model):
    """Check all dimensions and freeze a private FP32 copy before calling native code."""
    layers = []
    for i, layer in enumerate(model):
        if layer.grid != 6:
            raise ValueError("SNU-LUT supports six spline intervals per layer")
        w, a, b = [
            np.array(x, dtype=np.float32, order="C", copy=True)
            for x in (layer.weight, layer.base, layer.bias)
        ]
        if a.ndim != 2 or not 1 <= min(a.shape) <= max(a.shape) <= 65535:
            raise ValueError(f"Invalid base matrix at layer {i}")
        d, h = a.shape
        if w.shape != (d, h, 9) or b.shape != (h,) or (i and d != len(layers[-1].bias)):
            raise ValueError(f"Incompatible weight, bias or input dimensions at layer {i}")
        if not all(np.isfinite(v).all() for v in (w, a, b)):
            raise ValueError(f"Non-finite coefficients at layer {i}")
        layers.append(Layer(w, a, b, 6))
    if not 1 <= len(layers) <= 65535:
        raise ValueError("Expected 1 to 65535 layers")
    return layers


def predict(blob, x):
    """Evaluate the packed SNU-LUT or coefficient model on a batch of inputs."""
    if blob[:4] == b"AJL2":
        return codec.predict(blob, x)
    layers = read_weights(blob)
    return forward(layers, _batch(x, layers[0].base.shape[0], "x"))


def sensitivities(model, inputs):
    # Jacobian of the whole teacher output w.r.t. each layer output.
    n = len(inputs[0])
    k = model[-1].base.shape[1]
    J = np.broadcast_to(np.eye(k), (n, k, k))
    out = []
    for idx in reversed(range(len(model))):
        _, s, vt = np.linalg.svd(J, full_matrices=False)
        contrib = (s[:, :, None] * vt) ** 2
        full = contrib.sum(1)
        np.testing.assert_allclose(full, (J * J).sum(1), rtol=1e-8, atol=1e-12)
        top = s >= s[:, :1] * (1.0 - 1e-10)
        out.append((arr(full.T), arr((contrib * top[:, :, None]).sum(1).T)))
        if idx:
            l = model[idx]
            _, _, active, db = spline_features(inputs[idx], l.grid, True)
            jac = (
                np.einsum("nir,ijr->nji", db.astype("d"), l.weight) + active[:, None, :] * l.base.T
            )
            J = J @ jac
    return out[::-1]


def catalogue(layer, x, sens):
    d, h = layer.base.shape
    E = d * h
    z = np.broadcast_to(np.linspace(-1, 1, 129)[:, None], (129, d))
    F = arr(edge_values(layer, z).reshape(129, -1).T)
    X = np.zeros((E, 40, 24))
    for k, m in enumerate(LENS):
        X[:, k, :m] = np.linspace(-1.0, 1.0, m)
        loc = optimize(F, m)
        for g, q in ((1, 255), (2, 65535)):
            X[:, 10 * g + k, :m] = (2 * np.rint((loc + 1) * q / 2) / q - 1).astype("f4")
        X[:, 30 + k, :m] = loc.astype("f2")
        assert np.all(np.diff(X[:, k::10, :m], axis=2) > 0)
    T = np.zeros_like(X)
    scores = np.zeros((3, E, 201))
    truth = arr(edge_values(layer, x).reshape(len(x), -1).T)
    _lib.catalogue(d, h, len(x), F, X, arr(x.T), truth, *sens, T, scores)
    assert np.isfinite(scores).all() and np.isfinite(T).all()
    return X, T, scores


def joint_fit(layer, student, target, u, tags, T, X, lam):
    # Each output has its own heterogeneous design. Retained splines are fixed.
    d, h = tags.shape
    n = len(student)
    y = target.astype(float)
    if np.any(tags == 0):
        y -= (edge_values(layer, student) * (tags == 0)[None, :, :]).sum(axis=1, dtype=float)
    for j in range(h):
        m = np.ascontiguousarray(LENGTH[tags[:, j]], np.int32)
        K = int(m.sum())
        if not K:
            continue
        mask = np.arange(24) < m[:, None]
        dual = n <= K
        A = np.zeros((n, K))
        B = np.zeros((n if dual else K, K))
        _lib.design(d, n, K, u, m, arr(X[:, j]), A, B, int(dual))
        A -= A.mean(0)
        t0 = T[:, j][mask]
        residual = y[:, j] - y[:, j].mean() - A @ t0
        if dual:
            B -= B.mean(0)
            gram = A @ B.T
            gram.flat[:: n + 1] += n * lam
            update = B.T @ solve(gram, residual, assume_a="pos", check_finite=False)
        else:
            gram = A.T @ A + (n * lam) * B
            update = solve(gram, A.T @ residual, assume_a="pos", check_finite=False)
        T[:, j][mask] = t0 + update


def reconstruct(layer, cat, student, target, tags, lam, joint, tune):
    Xall, Tall = cat
    d, h = layer.base.shape
    ix = np.arange(d * h)
    gids = GID[tags.ravel()]
    X = Xall[ix, gids].reshape(d, h, 24)
    T = Tall[ix, gids].reshape(d, h, 24)
    u = arr(student.T)
    if joint:
        joint_fit(layer, student, target, u, tags, T, X, lam)
    scales = np.zeros((d, h), "f4")
    codes = np.zeros((d, h, 24), "i1")
    _lib.rounded(d, h, len(student), u, tags, T, X, int(tune), scales, codes)

    def part(b):
        return codec.encode_layer(layer, tags, scales, codes, X, b)

    zero = part(np.zeros(h, "f4"))
    pre = codec.predict(codec.pack([zero]), student)
    bias = (target.astype("d") - pre).mean(axis=0).astype("f4")
    return part(bias), pre + bias


class Converter:
    """Prepare a calibration-only catalogue once, then allocate one or many budgets."""

    def __init__(self, model, cal):
        t = perf_counter()
        model = self.model = _snapshot(model)
        self.cal = _batch(cal, model[0].base.shape[0], "cal").copy()
        self.legacy = pack_weights(model, "FP32")
        self.E = sum(l.base.size for l in model)
        self.overhead = 8 + sum(6 + 4 * len(l.bias) for l in model)
        self.low = self.overhead + self.E * int(COST.min())
        self.high = len(self.legacy)
        assert self.high - self.overhead == 40 * self.E
        x = self.cal
        inputs = []
        self.targets = []
        for layer in model:
            inputs.append(x)
            x = forward_layer(layer, x)
            self.targets.append(x)
        sens = sensitivities(model, inputs)
        self.svd_ms = (perf_counter() - t) * 1e3
        self.cats = []
        scores = []
        for layer, x, s in zip(model, inputs, sens):
            X, T, D0 = catalogue(layer, x, s)
            self.cats.append((X, T))
            scores.append(D0)
        self.scores = np.concatenate(scores, axis=1)
        self.prepare_ms = (perf_counter() - t) * 1e3

    def cap(self, alpha):
        """Return the file size limit in bytes, including headers and biases."""
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0,1]")
        return self.low + int(np.floor(alpha * (self.high - self.low) + 1e-8))

    def choose(self, caps, variant="full"):
        flags = {
            "no_grid": GRID <= 0,
            "no_fp": TAGS > 0,
            "int8": (BITS == 8) | (TAGS == 0),
            "only_u8coords": GRID <= 1,
            "only_uniform_int8": (BITS == 8) & (GRID == 0),
        }
        if variant not in (*flags, "full", "no_svd", "rank1"):
            raise ValueError(variant)
        mask = flags.get(variant, np.ones(201, bool))
        allowed = TAGS[mask]
        which = {"no_svd": 1, "rank1": 2}.get(variant, 0)
        picks = allocate(self.scores[which][:, mask], COST[mask], np.asarray(caps) - self.overhead)
        return allowed[picks].astype(np.uint8)

    def convert(self, tags, lam=3.0, joint=True, tune=True):
        if lam <= 0:
            raise ValueError("Positive regularization required")
        tags = np.ascontiguousarray(tags, dtype=np.uint8)
        assert tags.shape == (self.E,) and tags.max() <= 200
        start = 0
        student = self.cal
        parts = []
        for l, cat, target in zip(self.model, self.cats, self.targets):
            sz = l.base.size
            selected = tags[start : start + sz].reshape(l.base.shape)
            part, student = reconstruct(l, cat, student, target, selected, lam, joint, tune)
            parts.append(part)
            start += sz
        blob = codec.pack(parts)
        assert len(blob) == self.overhead + int(COST[tags].sum())
        return blob

    def frontier(self, xval):
        """Return nondominated (alpha, bytes, validation NRMSE), and their packed models."""
        xval = _batch(xval, self.model[0].base.shape[0], "xval")
        ref = forward(self.model, xval).astype(float)
        den = max(1e-12, np.linalg.norm(ref))
        alphas = [i / 100 for i in range(0, 100, 5)] + [2 / 33, 7 / 33, 21 / 33]
        tags = self.choose([self.cap(a) for a in alphas])
        blobs = {a: self.convert(t) for a, t in zip(alphas, tags)}
        blobs[1.0] = self.legacy
        records = [
            (a, len(b), np.linalg.norm(predict(b, xval) - ref) / den) for a, b in blobs.items()
        ]
        front = pareto(records)
        return front, {a: blobs[a] for a, _, _ in front}

    def automatic(self, xval, beta=0.5):
        """Validation-only selection. Return serialized model and selected alpha."""
        front, blobs = self.frontier(xval)
        a = select(front, beta)
        return blobs[a], a

    def manual(self, alpha):
        """Return the packed model at the requested cap, or the FP32 model at alpha=1."""
        if alpha == 1:
            return self.legacy
        cap = self.cap(alpha)
        return self.convert(self.choose([cap])[0])


def pareto(records):
    # Each record is (name, packed bytes count, validation NRMSE).
    frontier = []
    for rec in sorted(records, key=lambda q: (q[1], q[2], q[0])):
        if not frontier or rec[2] < frontier[-1][2]:
            frontier.append(rec)
    return frontier


def select(frontier, beta=0.5):
    if not 0 <= beta <= 1:
        raise ValueError("beta must be in [0,1]")
    a = np.array([r[1:] for r in frontier], float)
    v = (a - a.min(0)) / np.where(np.ptp(a, 0) > 0, np.ptp(a, 0), 1.0)
    cost = (1 - beta) * v[:, 0] ** 2 + beta * v[:, 1] ** 2
    return frontier[np.argmin(cost)][0]
