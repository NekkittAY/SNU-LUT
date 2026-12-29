"""Independent Python wire writer + NumPy reference for every SNU-LUT edge tag."""

import struct

import numpy as np

from snulut.codec import encode_layer, pack, predict
from snulut.core import Layer, edge_values, forward

LENS = (3, 4, 5, 6, 8, 10, 12, 16, 20, 24)


def example(tags, seed):
    rng = np.random.default_rng(seed)
    d, h = tags.shape
    w = rng.normal(0, 0.1, (d, h, 9)).astype("f4")
    a = rng.normal(0, 0.1, (d, h)).astype("f4")
    b = rng.normal(0, 0.1, h).astype("f4")
    layer = Layer(w, a, b, 6)
    scales = rng.uniform(0.002, 0.009, tags.shape).astype("f4")
    codes = np.zeros((d, h, 24), "i1")
    x = np.zeros((d, h, 24), "f4")
    expected = bytearray(struct.pack("<HHH", d, h, 6) + b.astype("<f4").tobytes())
    for i, j in np.ndindex(tags.shape):
        tag = int(tags[i, j])
        expected.append(tag)
        if not tag:
            expected.extend(struct.pack("<10f", *w[i, j], a[i, j]))
            continue
        t, enc = divmod(tag - 1, 50)
        bit, idx = divmod(enc, 10)
        bit += 4
        m = LENS[idx]
        expected.extend(struct.pack("<f", scales[i, j]))
        x[i, j, :m] = np.linspace(-1, 1, m)
        if t in (1, 2):
            limit = (1 << (8 * t)) - 1
            qx = np.sort(rng.choice(limit - 1, m - 2, replace=False)) + 1
            x[i, j, 1 : m - 1] = 2.0 * qx / limit - 1.0
            expected.extend(qx.astype("<u" + str(t)).tobytes())
        elif t == 3:
            raw = (np.linspace(-1, 1, m)[1:-1] + rng.uniform(-0.01, 0.01, m - 2)).astype("<f2")
            x[i, j, 1 : m - 1] = raw
            expected.extend(raw.tobytes())
        q = codes[i, j, :m]
        lim = 1 << (bit - 1)
        q[:] = rng.integers(-lim, lim, m)
        q[0], q[-1] = -lim, lim - 1
        word = sum((int(v) % (1 << bit)) << (bit * k) for k, v in enumerate(q))
        expected.extend(word.to_bytes((m * bit + 7) // 8, "little"))
    args = (layer, tags, scales, codes, x, b)
    actual = encode_layer(*args)
    assert bytes(expected) == actual
    return args, actual


def ref(args, z):
    layer, tags, scales, codes, x, bias = args
    z = np.clip(z, -1, 1)
    y = edge_values(layer, z)
    for i, j in np.ndindex(tags.shape):
        tag = int(tags[i, j])
        if tag:
            m = LENS[(tag - 1) % 10]
            y[:, i, j] = scales[i, j] * np.interp(z[:, i], x[i, j, :m], codes[i, j, :m])
    return y.sum(axis=1) + bias


def reject(f, *args):
    try:
        f(*args)
    except ValueError:
        return
    raise AssertionError("Malformed data accepted")


def test_codec():
    args, one = example(np.arange(201, dtype="u1").reshape(67, 3), 23)
    args2, two = example(np.array([[200, 116], [67, 23], [0, 157]], "u1"), 910)
    blob = pack([one, two])
    assert blob == b"AJL2\x02\x00\x02\x00" + one + two
    rng = np.random.default_rng(59)
    x = rng.uniform(-1.5, 1.5, (101, 67)).astype("f4")
    x[:5] = np.array([-2, -1, 0, 1, 2])[:, None]
    x[5:77] = args[-2].reshape(67, -1).T
    y = ref(args, x)
    np.testing.assert_allclose(predict(pack([one]), x), y, atol=2e-5, rtol=3e-6)
    np.testing.assert_allclose(predict(blob, x), ref(args2, y), atol=2e-5, rtol=3e-6)
    assert predict(blob, x[:0]).shape == (0, 2)
    a, one = example(np.zeros((67, 8), "u1"), 48)
    b, two = example(np.zeros((8, 3), "u1"), 142)
    np.testing.assert_allclose(
        predict(pack([one, two]), x), forward([a[0], b[0]], x), rtol=3e-6, atol=3e-6
    )
    single, one = example(np.array([[1]], "u1"), 3)
    small = pack([one])
    for n in range(len(small)):
        reject(predict, small[:n], x[:, :1])
    reject(predict, blob + b"0", x)
    reject(predict, small[:-1] + bytes([small[-1] | 128]), x[:, :1])
    reject(predict, small, x)
    reject(predict, b"XX" + blob[2:], x)
    reject(predict, pack([one, one, two]), x[:, :1])
    invalid = bytearray(small)
    invalid[18] = 201
    reject(predict, invalid, x[:, :1])
    single[3][0, 0, 0] = 8
    reject(encode_layer, *single)
    coords = example(np.array([[52]], "u1"), 3)[0]
    coords[-2][0, 0, 2] = coords[-2][0, 0, 1]
    reject(encode_layer, *coords)


if __name__ == "__main__":
    test_codec()
    print("SNU-LUT: all 201 tags, byte parity, interpolation, FP32 paths and invalid streams OK")
