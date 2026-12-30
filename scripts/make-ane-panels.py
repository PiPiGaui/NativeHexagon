"""Deterministic Core ML graphs with aligned, ragged and wide projections."""
from pathlib import Path
import argparse
import coremltools as ct
from coremltools.converters.mil.mil import Builder as mb, types
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
parser.add_argument("--activation", action="store_true")
args = parser.parse_args()
rng = np.random.default_rng(307)

def generate(name, m, k, width, n):
    @mb.program(input_specs=[mb.TensorSpec(shape=(m, k), dtype=types.fp16)],
                opset_version=ct.target.iOS18)
    def net(x):
        def fc(v, dst, src):
            w = rng.integers(-4, 5, (dst, src)).astype(np.float16)
            w /= np.float16(256 if src >= 1024 else 128)
            b = rng.integers(-4, 5, dst).astype(np.float16) / np.float16(128)
            return mb.linear(x=v, weight=w, bias=b)
        hidden = fc(x, width, k)
        if name == "gelu":
            hidden = mb.gelu(x=hidden, mode="TANH_APPROXIMATION")
        elif name == "silu":
            hidden = mb.silu(x=hidden)
        else:
            hidden = mb.relu(x=hidden)
        return fc(hidden, n, width)
    model = ct.convert(net, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18,
                       outputs=[ct.TensorType(name="y", dtype=np.float16)], skip_model_load=True)
    model.save(str(args.out / (name + ".mlpackage")))

if args.activation:
    for op in ("gelu", "silu"):
        generate(op, 32, 128, 1537, 96)
else:
    for shape in [(1, 127, 257, 65), (7, 129, 1024, 97), (16, 128, 2048, 128),
                  (32, 128, 4096, 128), (64, 192, 1024, 192)]:
        generate("panel%d" % shape[0], *shape)
