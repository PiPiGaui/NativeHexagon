"""Single dense 4096-square projection with independent rounded references."""
from pathlib import Path
import sys
import numpy as np
import coremltools as ct
from coremltools.converters.mil.mil import Builder as mb, types

out = Path(sys.argv[1])
rng = np.random.default_rng(914)
w = rng.integers(-2,3,size=(4096,4096),dtype=np.int8).astype(np.float16)/np.float16(512)
bias = rng.integers(-2,3,size=4096).astype(np.float16)/np.float16(64)

@mb.program(input_specs=[mb.TensorSpec(shape=(4,4096),dtype=types.fp16)],
            opset_version=ct.target.iOS18)
def net(x):
    return mb.linear(x=x,weight=w,bias=bias)

ct.convert(net,convert_to="mlprogram",minimum_deployment_target=ct.target.iOS18,
           skip_model_load=True).save(str(out/"stream.mlpackage"))
with (out/"stream.ref").open("wb") as f:
    for r in range(2):
        x=((np.arange(4*4096)*7+5*r)%73-36).reshape(4,4096)*0.03125*(1-r/16)
        y=x.astype(np.float16).astype(np.float64) @ w.astype(np.float64).T+bias
        y.astype(np.float16).astype("<f4").tofile(f)
