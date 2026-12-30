"""Independent reference for the two-Linear FP16 fixtures from make-ane-panels."""
import argparse
import re
import struct
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("model", type=Path)
p.add_argument("output", type=Path)
p.add_argument("--rounds", type=int, default=2)
args = p.parse_args()
text = (args.model / "model.mil").read_text()
m, k = map(int, re.search(r"func main<[^>]+>\(tensor<fp16, \[(\d+), (\d+)\]>", text).groups())
data = (args.model / "weights/weight.bin").read_bytes()
constants = []
for shape, start in re.findall(r"val = tensor<fp16, \[([0-9, ]+)\]>\(BLOBFILE\(.*?offset = uint64\((\d+)\)", text):
    dims = tuple(map(int, shape.split(",")))
    length, offset = struct.unpack_from("<QQ", data, int(start) + 8)
    if length != np.prod(dims) * 2:
        raise ValueError("invalid FP16 blob size")
    constants.append(np.frombuffer(data, "<f2", length // 2, offset).reshape(dims).astype(np.float64))
w0, b0, w1, b1 = constants
if text.count(" = linear(") != 2:
    raise ValueError("expected a two-layer panel fixture")
with args.output.open("wb") as f:
    for r in range(args.rounds):
        x = ((np.arange(m*k)*7+r*5) % 73 - 36).reshape(m,k) * 0.03125 * (1-r%6/16)
        x = x.astype(np.float16).astype(np.float64)
        z = (x @ w0.T + b0).astype(np.float16).astype(np.float64)
        if " = relu(" in text:
            hidden = np.maximum(z, 0)
        elif " = gelu(" in text and "TANH_APPROXIMATION" in text:
            hidden = z * .5 * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + .044715*z**3)))
        elif " = silu(" in text:
            hidden = z / (1 + np.exp(-z))
        else:
            raise ValueError("unrecognized activation")
        hidden = hidden.astype(np.float16).astype(np.float64)
        y = (hidden @ w1.T + b1).astype(np.float16)
        y.astype("<f4").tofile(f)
