"""Reference KAN with a linear term and cubic B-splines on each edge."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Layer:
    weight: np.ndarray  # (input, output, cubic spline coefficient)
    base: np.ndarray  # (input, output)
    bias: np.ndarray  # (output,)
    grid: int  # uniform intervals between -1 and 1


def spline_features(x, grid, derivative=False):
    """Uniform cardinal cubic splines with extended boundary knots and clamped inputs."""
    x = np.asarray(x, dtype=np.float32)
    clipped = np.clip(x, -1.0, 1.0)
    u = (clipped + 1.0) * (grid / 2.0)
    cell = np.minimum(u.astype(np.int32), grid - 1)
    t = u - cell.astype(np.float32)
    s = 1.0 - t
    basis = np.zeros((*x.shape, grid + 3), dtype=np.float32)
    positions = cell[..., None] + np.arange(4, dtype=np.int32)
    four = (
        np.stack((s**3, 3 * t**3 - 6 * t**2 + 4, -3 * t**3 + 3 * t**2 + 3 * t + 1, t**3), axis=-1)
        / 6
    )
    np.put_along_axis(basis, positions, four, axis=-1)
    if not derivative:
        return clipped, basis
    active = (x > -1) & (x < 1)
    four_d = np.stack(
        (-s * s / 2, 1.5 * t * t - 2 * t, -1.5 * t * t + t + 0.5, 0.5 * t * t), axis=-1
    )
    dbasis = np.zeros_like(basis)
    np.put_along_axis(dbasis, positions, four_d * (grid / 2) * active[..., None], axis=-1)
    return clipped, basis, active, dbasis


def edge_values(layer, x):
    """All scalar edge functions evaluated on a batch; shape (batch, input, output)."""
    clipped, basis = spline_features(x, layer.grid)
    return np.einsum("bik,iok->bio", basis, layer.weight) + clipped[..., None] * layer.base


def _apply_features(layer, clipped, basis):
    kernel = layer.weight.transpose(0, 2, 1).reshape(-1, layer.bias.size)
    return basis.reshape(len(basis), -1) @ kernel + clipped @ layer.base + layer.bias


def forward_layer(layer, x):
    return _apply_features(layer, *spline_features(x, layer.grid))


def forward(layers, x):
    for layer in layers:
        x = forward_layer(layer, x)
    return x
