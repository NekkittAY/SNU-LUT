"""Little-endian SNU-LUT wire codec and FP32 evaluation from a serialized model.

Build with g++ -O3 -std=c++17 -fPIC -shared codec.cpp -o _codec.so.
Tag 0 keeps the spline. For any table the tag is
1 + 10*(5*grid_type + bits-4) + length_index.
Grid types 0,1,2,3 = uniform, UINT8, UINT16, FP16. Only the M-2
interior positions are stored. Codes use little-endian bit order and
two's complement. The final partial byte of each edge is zero-padded.
"""

import ctypes as ct
import struct
from pathlib import Path

import numpy as np

LENGTHS = (3, 4, 5, 6, 8, 10, 12, 16, 20, 24)
_lib = ct.CDLL(str(Path(__file__).with_name("_codec.so")))
_ptr, _int, _sz = ct.c_void_p, ct.c_int, ct.c_size_t
_lib.snulut_encode.argtypes = [_int, _int] + [_ptr] * 8 + [_sz]
_lib.snulut_encode.restype = ct.c_longlong
_lib.snulut_eval.argtypes = [ct.c_char_p, _sz, _int, _sz, _ptr, _int, _ptr]
_lib.snulut_eval.restype = _int

_ERRORS = {
    -1: "invalid layer shape or output buffer",
    -2: "non-finite FP32 data",
    -3: "unsupported tag",
    -4: "invalid scale",
    -5: "invalid knot order or endpoints",
    -6: "interior coordinate was not snapped to the requested precision",
    -7: "code exceeds its signed width",
    -10: "bad header or version",
    -11: "truncated payload",
    -12: "inconsistent network dimensions or grid",
    -13: "nonzero record padding",
    -14: "allocation failure or size overflow",
    -15: "unexpected trailing bytes",
}


def _check(rc):
    if rc < 0:
        raise ValueError("SNU-LUT: " + _ERRORS.get(rc, "codec failure"))
    return rc


def _array(a, dtype, shape):
    a = np.asarray(a)
    if a.shape != shape:
        raise ValueError(f"Expected {shape}, got {a.shape}")
    if dtype in (np.uint8, np.int8) and a.dtype != dtype:
        info = np.iinfo(dtype)
        if a.dtype.kind not in "iu" or np.min(a) < info.min or np.max(a) > info.max:
            raise ValueError("Unexpected integer array dtype or range")
    return np.ascontiguousarray(a, dtype=dtype)


def encode_layer(layer, tags, scales, codes, coords, bias):
    """Emit layer header, biases and one heterogeneous record per edge."""
    d, h = layer.base.shape
    if not (1 <= d <= 65535 and 1 <= h <= 65535 and layer.grid == 6):
        raise ValueError("SNU-LUT requires uint16 layer dimensions and six spline intervals")
    edge = (d, h)
    padded = (d, h, 24)
    args = [
        _array(tags, np.uint8, edge),
        _array(scales, np.float32, edge),
        _array(codes, np.int8, padded),
        _array(coords, np.float32, padded),
        _array(bias, np.float32, (h,)),
        _array(layer.weight, np.float32, (d, h, 9)),
        _array(layer.base, np.float32, edge),
    ]
    buf = np.empty(6 + h * 4 + d * h * 73, np.uint8)
    size = _check(
        _lib.snulut_encode(d, h, *(a.ctypes.data for a in args), buf.ctypes.data, buf.size)
    )
    return buf[:size].tobytes()


def pack(parts):
    """Combine the layer records in forward order. predict validates the complete stream."""
    parts = tuple(parts)
    if not 1 <= len(parts) <= 65535:
        raise ValueError("Invalid layer count")
    return struct.pack("<4sHH", b"AJL2", 2, len(parts)) + b"".join(parts)


def predict(blob, x):
    """Check all records and evaluate only the stored parameters."""
    if not isinstance(blob, bytes):
        blob = bytes(blob)
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim != 2 or not 1 <= x.shape[1] <= 65535 or not np.isfinite(x).all():
        raise ValueError("Expected finite 2D input")
    n, d = x.shape
    h = _check(_lib.snulut_eval(blob, len(blob), d, 0, None, 0, None))
    y = np.empty((n, h), dtype=np.float32)
    if n:
        _check(_lib.snulut_eval(blob, len(blob), d, n, x.ctypes.data, h, y.ctypes.data))
    return y
