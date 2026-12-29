"""Self-contained weight formats and post-training quantizers for cubic-spline KANs."""

import struct

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from .core import Layer, forward_layer, spline_features

_WEIGHT_HEADER = struct.Struct("<4sBBH")
_WEIGHT_DIMS = struct.Struct("<HHH")
_WEIGHT_KIND = {
    "FP32": 0,
    "FP16": 5,
    "RTN-W8": 1,
    "RTN-W4": 2,
    "GPTQ-W4": 2,
    "GPTQ-W8": 1,
    "RTN-W4+BC": 2,
    "GPTQ-edge-W4": 2,
}
_WEIGHT_CALIBRATED = {"GPTQ-W4", "GPTQ-W8", "RTN-W4+BC", "GPTQ-edge-W4"}


def _weight_bytes(array, dtype):
    return np.ascontiguousarray(array, dtype=dtype).tobytes()


def _weight_nibbles(codes):
    unsigned = codes.ravel().astype(np.uint8) & 15
    if unsigned.size % 2:
        unsigned = np.append(unsigned, np.uint8(0))
    return (unsigned[::2] | (unsigned[1::2] << 4)).tobytes()


def _weight_unpack_nibbles(payload, count):
    nibbles = np.empty(2 * payload.size, dtype=np.uint8)
    nibbles[::2] = payload & 15
    nibbles[1::2] = payload >> 4
    return (nibbles[:count].astype(np.int8) ^ 8) - 8


def _weight_scales(values, qmax):
    peak = np.max(np.abs(values), axis=-1)
    return np.where(peak > 0, peak / np.float32(qmax), np.float32(1)).astype(np.float32)


def _weight_features(layer, x):
    clipped, basis = spline_features(x, layer.grid)
    return np.concatenate((basis, clipped[..., None]), axis=-1)


def _weight_inverse_cholesky(gram):
    """Return upper U with U.T @ U = inv(gram), using reversed Cholesky."""
    # If gram = R R.T for upper R, then U = inv(R). No explicit Gram inverse.
    reverse_lower = cholesky(gram[::-1, ::-1], lower=True, check_finite=False)
    upper = reverse_lower[::-1, ::-1]
    return solve_triangular(upper, np.eye(len(gram)), lower=False, check_finite=False)


def _weight_gptq_rows(values, scales, features, qmax, block_size=64):
    """Quantize output rows in natural column order with diagonal damping of 1%."""
    x = np.asarray(features, np.float64)
    gram = (x.T @ x) / len(x)
    damp = 0.01 * max(float(gram.diagonal().mean()), 1e-12)
    gram.flat[:: len(gram) + 1] += damp
    upper = _weight_inverse_cholesky(gram)
    work = np.array(values, dtype=np.float64, order="C", copy=True)
    scales = np.asarray(scales, np.float64)
    n_outputs, n_columns = work.shape
    codes = np.empty(work.shape, dtype=np.int8)
    for start in range(0, n_columns, block_size):
        end = min(start + block_size, n_columns)
        errors = np.empty((n_outputs, end - start), np.float64)
        for j in range(start, end):
            step = scales[:, j]
            quantized = np.clip(np.rint(work[:, j] / step), -qmax, qmax).astype(np.int8)
            codes[:, j] = quantized
            err = (work[:, j] - quantized * step) / upper[j, j]
            errors[:, j - start] = err
            work[:, j + 1 : end] -= err[:, None] * upper[j, j + 1 : end]
        # A single matrix multiplication propagates this entire block's errors.
        if end < n_columns:
            work[:, end:] -= errors @ upper[start:end, end:]
    return codes


def _weight_gptq_codes(values, scales, features, qmax, edge_only):
    din, dout, n_features = values.shape
    if edge_only:
        codes = np.empty(values.shape, np.int8)
        for i in range(din):
            steps = np.broadcast_to(scales[i, :, None], (dout, n_features))
            codes[i] = _weight_gptq_rows(values[i], steps, features[:, i, :], qmax)
        return codes
    # Adjacent columns are all features of input i, ordered [splines..., identity].
    all_features = features.reshape(len(features), din * n_features)
    rows = values.transpose(1, 0, 2).reshape(dout, din * n_features)
    steps = np.repeat(scales.T, n_features, axis=1)
    codes = _weight_gptq_rows(rows, steps, all_features, qmax)
    return codes.reshape(dout, din, n_features).transpose(1, 0, 2)


def _weight_layer(values, bias, grid):
    return Layer(
        weight=np.ascontiguousarray(values[..., :-1]),
        base=np.ascontiguousarray(values[..., -1]),
        bias=bias,
        grid=grid,
    )


def pack_weights(model, mode, xcal=None):
    """Encode a model as FP32/16 or symmetric packed integer weights.

    Full GPTQ uses one Hessian across every input coordinate in each layer.
    GPTQ and RTN-W4+BC correct each output bias against the FP32 teacher on
    original calibration examples, while feeding the student its own prefix.
    The historical edge-block GPTQ uses FP32-prefix features and local bias
    correction. Scales and biases are FP32 for every integer representation.
    """
    if mode not in _WEIGHT_KIND:
        raise ValueError(f"Unknown weight mode {mode!r}")
    if not len(model):
        raise ValueError("A model must have at least one layer")
    calibrated = mode in _WEIGHT_CALIBRATED
    if calibrated:
        if xcal is None:
            raise ValueError(f"{mode} requires calibration inputs")
        x_reference = np.asarray(xcal, np.float32)
        if x_reference.ndim != 2 or not x_reference.size or not np.isfinite(x_reference).all():
            raise ValueError("Calibration inputs must be a nonempty finite 2-D array")
        x_student = x_reference

    kind = _WEIGHT_KIND[mode]
    parts = [_WEIGHT_HEADER.pack(b"SKAN", 1, kind, len(model))]
    for layer in model:
        din, dout = layer.base.shape
        parts.append(_WEIGHT_DIMS.pack(din, dout, layer.grid))
        if mode in ("FP32", "FP16"):
            dtype = "<f4" if mode == "FP32" else "<f2"
            parts.extend(
                (
                    _weight_bytes(layer.bias, "<f4"),
                    _weight_bytes(layer.base, dtype),
                    _weight_bytes(layer.weight, dtype),
                )
            )
            continue

        values = np.concatenate((layer.weight, layer.base[..., None]), axis=-1)
        qmax = 127 if kind == 1 else 7
        scales = _weight_scales(values, qmax)
        edge_only = mode == "GPTQ-edge-W4"
        if mode.startswith("GPTQ"):
            inputs = x_reference if edge_only else x_student
            features = _weight_features(layer, inputs)
            codes = _weight_gptq_codes(values, scales, features, qmax, edge_only)
        else:
            codes = np.clip(np.rint(values / scales[..., None]), -qmax, qmax).astype(np.int8)
        bias = layer.bias
        if calibrated:
            inputs = x_reference if edge_only else x_student
            target = forward_layer(layer, x_reference)
            rebuilt = _weight_layer(codes.astype(np.float32) * scales[..., None], bias, layer.grid)
            if edge_only:
                # Historical edge ablation: fit local projected residual on FP32 inputs.
                mu = features.mean(axis=0, dtype=np.float64)
                diff = values.astype(np.float64) - codes.astype(np.float32) * scales[..., None]
                correction = np.einsum("if,iof->o", mu, diff)
            else:
                provisional = forward_layer(rebuilt, inputs)
                correction = np.mean(target.astype(np.float64) - provisional, axis=0)
            bias = (layer.bias + correction).astype(np.float32)
            rebuilt.bias = bias
            if not edge_only:
                x_student = forward_layer(rebuilt, inputs)
            x_reference = target
        packed = _weight_bytes(codes, "i1") if kind == 1 else _weight_nibbles(codes)
        parts.extend((_weight_bytes(bias, "<f4"), _weight_bytes(scales, "<f4"), packed))
    return b"".join(parts)


def read_weights(blob):
    """Read an entire weight artifact, unpacking and dequantizing once on load."""
    data = memoryview(blob)
    offset = 0

    def read(nbytes):
        nonlocal offset
        if nbytes > len(data) - offset:
            raise ValueError("Truncated weight model")
        part = data[offset : offset + nbytes]
        offset += nbytes
        return part

    def array(dtype, shape):
        count = int(np.prod(shape))
        return np.frombuffer(read(count * np.dtype(dtype).itemsize), dtype=dtype).reshape(shape)

    magic, version, kind, depth = _WEIGHT_HEADER.unpack(read(_WEIGHT_HEADER.size))
    if magic != b"SKAN" or version != 1 or kind not in (0, 1, 2, 5) or depth == 0:
        raise ValueError("Unsupported weight model")
    layers = []
    for _ in range(depth):
        din, dout, grid = _WEIGHT_DIMS.unpack(read(_WEIGHT_DIMS.size))
        if min(din, dout, grid) < 1:
            raise ValueError("Invalid weight layer dimensions")
        bias = array("<f4", (dout,))
        n_basis = grid + 3
        if kind in (0, 5):
            dtype = "<f4" if kind == 0 else "<f2"
            base = array(dtype, (din, dout)).astype(np.float32, copy=False)
            weight = array(dtype, (din, dout, n_basis)).astype(np.float32, copy=False)
            layer = Layer(weight=weight, base=base, bias=bias, grid=grid)
        else:
            scales = array("<f4", (din, dout))
            shape = (din, dout, n_basis + 1)
            count = din * dout * (n_basis + 1)
            if kind == 1:
                codes = array("i1", shape)
            else:
                packed = array("u1", ((count + 1) // 2,))
                codes = _weight_unpack_nibbles(packed, count).reshape(shape)
            layer = _weight_layer(codes.astype(np.float32) * scales[..., None], bias, grid)
        layers.append(layer)
    if offset != len(data):
        raise ValueError("Trailing bytes in weight model")
    return layers
