"""Fit a small spline readout, quantize the network and measure output error."""

import argparse
from pathlib import Path

import numpy as np

from snulut import Converter, Layer, forward, predict
from snulut.core import spline_features


def example():
    """Create a two-layer KAN with a fixed hidden layer and a fitted output layer."""
    rng = np.random.default_rng(42)
    x = rng.uniform(-1, 1, (1024, 2)).astype(np.float32)
    train, cal, val, test = np.split(x, [512, 640, 768])

    h = 6
    hidden = Layer(
        weight=rng.normal(0, 0.18, (2, h, 9)).astype(np.float32),
        base=rng.normal(0, 0.5, (2, h)).astype(np.float32),
        bias=np.zeros(h, dtype=np.float32),
        grid=6,
    )
    # Ridge fit on the training rows only. Conversion needs no target labels.
    y = np.sin(np.pi * train[:, 0]) + 0.5 * train[:, 0] * train[:, 1]
    clipped, basis = spline_features(forward([hidden], train), grid=6)
    design = np.column_stack((basis.reshape(len(train), -1), clipped, np.ones(len(train))))
    penalty = 1e-2 * np.eye(design.shape[1])
    coef = np.linalg.solve(design.T @ design + penalty, design.T @ y).astype(np.float32)
    readout = Layer(coef[: 9 * h].reshape(h, 1, 9), coef[9 * h : -1, None], coef[-1:], 6)
    return [hidden, readout], cal, val, test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", default=7 / 33, type=float, help="Manual budget in [0, 1]")
    parser.add_argument("--beta", default=0.5, type=float, help="Validation preference in [0, 1]")
    parser.add_argument("--save", type=Path, help="Save the automatically selected model")
    args = parser.parse_args()
    if not (0 <= args.alpha <= 1 and 0 <= args.beta <= 1):
        parser.error("alpha and beta must be in [0, 1]")

    model, cal, val, test = example()
    converter = Converter(model, cal)
    manual = converter.manual(args.alpha)
    auto, alpha = converter.automatic(val, beta=args.beta)
    ref = forward(model, test).astype(float)
    print(f"{'Model':<12} {'Alpha':>8} {'Bytes':>8} {'Output NRMSE':>15}")
    for name, a, blob in [
        ("FP32", 1.0, converter.manual(1.0)),
        ("Manual", args.alpha, manual),
        ("Automatic", alpha, auto),
    ]:
        out = predict(blob, test)
        error = np.linalg.norm(out - ref) / np.linalg.norm(ref)
        print(f"{name:<12} {a:8.4f} {len(blob):8d} {error:15.4%}")
    if args.save:
        args.save.write_bytes(auto)
        print(f"Saved {args.save}")


if __name__ == "__main__":
    main()
