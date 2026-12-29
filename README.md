# SNU-LUT

**Sensitivity-weighted nonuniform lookup tables for post-training quantization of Kolmogorov–Arnold networks.**

Convert a trained cubic-spline KAN to a packed model under a file-size budget.
Each edge can use a uniform table, a nonuniform table, or its original FP32 spline.
The converter needs unlabeled calibration inputs. Automatic budget selection also
uses a separate set of validation inputs.

## Quick start

Run from the repository root on Linux with Python 3.10+, GNU Make and a C++17
compiler with `_Float16` support. Tested with Python 3.12, g++ 14, NumPy 2.3.5
and SciPy 1.17.0.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make demo
make check
```

`make demo` builds four native libraries and runs a self-contained regression example.
It fits a spline readout on synthetic training data, then uses separate calibration,
validation and test rows. The output shows file sizes in bytes and test NRMSE relative
to the FP32 network. No external data or checkpoints are required.

To change the budgets and save the automatically selected model, run

```bash
python demo.py --alpha 0.30 --beta 0.70 --save model.snulut
```

## Python API

Run `make` before importing the package from the repository root.

```python
from pathlib import Path
from demo import example
from snulut import Converter, predict

model, x_cal, x_val, x_test = example()
converter = Converter(model, x_cal)

manual = converter.manual(alpha=7 / 33)
assert len(manual) <= converter.cap(7 / 33)

packed, alpha = converter.automatic(x_val, beta=0.5)
path = Path("model.snulut")
path.write_bytes(packed)
outputs = predict(path.read_bytes(), x_test)
print(alpha, len(packed), outputs.shape)
```

### Use your own weights

Pass a list of `snulut.Layer` objects in forward order. For a layer with
`d` inputs and `h` outputs, use the following array layout.

| Field | Shape or value | Meaning |
| --- | --- | --- |
| `weight` | `(d, h, 9)` | Cubic B-spline coefficients |
| `base` | `(d, h)` | Linear coefficients |
| `bias` | `(h,)` | Output biases |
| `grid` | `6` | Uniform spline intervals on [−1, 1] |

Each layer clips its inputs to [−1, 1], evaluates the linear and spline terms,
sums the incoming edge responses and adds the bias. The spline basis uses
extended boundary knots. The implementation is specific to this architecture.
Check that `snulut.forward(model, x)` reproduces your source model before conversion.

Use finite arrays of shape `(samples, input_features)` with the same preprocessing
as training. Keep test inputs separate until evaluation. Pass the same converter
to multiple budget queries to reuse its candidate tables.

### Size and fidelity

- **Manual** — `alpha` ranges from 0 to 1. For `alpha < 1` the cap is
  `H + 7E + floor(33E * alpha)` bytes, where `E` is the edge count and `H`
  covers headers and biases. Values of `2/33`, `7/33` and `21/33` allow 9, 14
  and 28 bytes per edge on average. At 1 the converter returns the FP32 model.
- **Automatic** — `beta` ranges from 0 for minimum size to 1 for minimum validation
  error. The default 0.5 gives equal weight to normalized squared size and error
  on the Pareto frontier. Use `converter.frontier(x_val)` to inspect the candidates.
- **Measurement** — `len(packed)` counts serialized bytes. Peak memory during
  conversion and working memory at inference depend on the implementation.

## Implementation

1. Fit linear interpolants at uniform and optimized knots. Round interior coordinates
   to UINT8, UINT16 or FP16, then refit the heights.
2. Score 200 table formats per edge with 4–8 bits per value, plus the retained spline.
   Weight each squared residual by the squared norm of the corresponding output
   Jacobian column, computed through the singular value decomposition.
3. Solve a multiple-choice knapsack problem across all layers. The solution minimizes
   the additive calibration estimate under the byte limit.
4. Reconstruct each layer jointly, round the table values, correct the biases and
   serialize the selected representations. Interpolation and accumulation use FP32.

The exact allocator can require substantial memory on large networks.
`snulut/weights.py` also implements FP16, round-to-nearest and GPTQ coefficient
baselines. The tests cover all 201 formats, free knots, allocation, Jacobians,
joint reconstruction and end-to-end budget selection.

Use `make clean` to remove native libraries and rebuild locally after switching machines.

