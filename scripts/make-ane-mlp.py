"""Generate the deterministic FP16 x[64,256] -> y[64,128] comparison fixture."""
from pathlib import Path
import argparse
import coremltools as ct
from coremltools.converters.mil.mil import Builder as mb, types
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
variant = parser.add_mutually_exclusive_group()
variant.add_argument("--sparse", action="store_true")
variant.add_argument("--wide", action="store_true")
args = parser.parse_args()
rng = np.random.default_rng(73)

@mb.program(input_specs=[mb.TensorSpec(shape=(64, 256), dtype=types.fp16)],
            opset_version=ct.target.iOS18)
def mlp(x):
    def layer(value, rows, cols):
        weights = rng.integers(-4, 5, (rows, cols)).astype(np.float16) / np.float16(128)
        if args.sparse:
            for row in weights:
                row[rng.choice(cols, cols - 8, replace=False)] = 0
        bias = rng.integers(-4, 5, rows).astype(np.float16) / np.float16(128)
        return mb.linear(x=value, weight=weights, bias=bias)
    if args.wide:
        for width, depth in [(512, 256), (512, 512), (256, 512), (256, 256), (128, 256)]:
            x = mb.relu(x=layer(x, width, depth))
        return x
    return layer(mb.relu(x=layer(x, 256, 256)), 128, 256)

model = ct.convert(mlp, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18,
                   outputs=[ct.TensorType(name="y", dtype=np.float16)], skip_model_load=True)
name = "sparse" if args.sparse else "wide" if args.wide else "fixture"
model.save(str(args.output / f"{name}.mlpackage"))
