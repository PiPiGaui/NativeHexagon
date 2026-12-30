"""Train and export two small classifiers on disjoint sklearn digits splits.
Run train with torch and the sklearn wheel, then export with coremltools.
The transformer consumes 32 adjacent pixel pairs plus positional features.
"""
import sys
from pathlib import Path
import numpy as np

out = Path(sys.argv[2])
if sys.argv[1] == 'train':
    import torch as t
    from torch import nn
    from torch.nn import functional as f
    t.set_num_threads(3)
    t.manual_seed(715)
    data = np.loadtxt(sys.argv[3], delimiter=',')
    data = data[np.random.default_rng(913).permutation(len(data))]
    labels = t.tensor(data[:, -1], dtype=t.long)
    raw = t.tensor(data[:, :-1]/16, dtype=t.float32)
    for name in ('vision', 'block'):
        block = name == 'block'
        x = raw
        if block:
            pos = t.eye(32).expand(len(raw), -1, -1)
            x = t.cat([raw.reshape(-1,32,2).repeat(1,1,16),pos], dim=2)
        widths = [64]*9 if block else [64,128,64]
        layers = nn.ModuleList(nn.Linear(a,b) for a,b in zip(widths,widths[1:]))
        def predict(v):
            if not block:
                return layers[1](f.relu(layers[0](v)))
            z = f.layer_norm(v,(64,),eps=1/1024)
            q,k,val = [l(z) for l in layers[:3]]
            h = v + layers[3](((q @ k.transpose(-2,-1))*0.125).softmax(-1) @ val)
            z = h * t.rsqrt((h*h).mean(-1,keepdim=True)+1/1024)
            return layers[7](h + layers[6](f.silu(layers[4](z))*layers[5](z)))
        opt = t.optim.AdamW(layers.parameters(),lr=0.003)
        for epoch in range(20):
            for idx in t.randperm(1536).split(64):
                logits = predict(x[idx])
                if block:
                    logits = logits.mean(1)
                loss = f.cross_entropy(logits[:,:10],labels[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with t.no_grad():
            # Keep logits in a fixed small range for FP16 deployment.
            layers[-1].weight.div_(64)
            layers[-1].bias.div_(64)
            test = x[1536:1792]
            y = predict(test)
            pred = (y.mean(1) if block else y)[:,:10].argmax(-1)
            print(name, int((pred==labels[1536:1792]).sum()),'of 256',flush=True)
            np.savez(out/name,**{k:v.numpy().astype('float16') for k,v in layers.state_dict().items()})
            test.numpy().astype('<f2').tofile(out/(name+'.in'))
            labels[1536:1792].numpy().astype('uint8').tofile(out/(name+'.labels'))
elif sys.argv[1] == 'reference':
    # Independent FP64 evaluation of the deployed FP16 input and parameters.
    params = np.load(out/'block.npz')
    def project(i,v):
        return v @ params[f'{i}.weight'].astype(np.float64).T + params[f'{i}.bias']
    x = np.fromfile(out/'block.in',dtype='<f2').reshape(-1,32,64).astype(np.float64)
    z = x-x.mean(-1,keepdims=True)
    z /= np.sqrt((z*z).mean(-1,keepdims=True)+1/1024)
    q,k,v = [project(i,z) for i in range(3)]
    scores = q @ k.swapaxes(-1,-2) / 8
    prob = np.exp(scores-scores.max(-1,keepdims=True))
    prob /= prob.sum(-1,keepdims=True)
    h = x+project(3,prob @ v)
    z = h/np.sqrt((h*h).mean(-1,keepdims=True)+1/1024)
    gate = project(4,z)
    y = project(7,h+project(6,gate/(1+np.exp(-gate))*project(5,z)))
    y.astype('<f2').astype('<f4').tofile(out/'block.ref')
elif sys.argv[1] == 'export':
    import coremltools as ct
    from coremltools.converters.mil.mil import Builder as mb, types
    for name in ('vision','block'):
        params = np.load(out/(name+'.npz'))
        def layer(i,x):
            return mb.linear(x=x, weight=params[f'{i}.weight'], bias=params[f'{i}.bias'])
        @mb.program(input_specs=[mb.TensorSpec(shape=(32,64),dtype=types.fp16)],
                    opset_version=ct.target.iOS18)
        def net(x):
            if name=='vision':
                return layer(1,mb.relu(x=layer(0,x)))
            z = mb.layer_norm(x=x,axes=[-1],epsilon=np.float16(1/1024))
            q,k,v = [layer(i,z) for i in range(3)]
            scores = mb.mul(x=mb.matmul(x=q,y=k,transpose_y=True),y=np.float16(.125))
            h = mb.add(x=x,y=layer(3,mb.matmul(x=mb.softmax(x=scores,axis=-1),y=v)))
            r = mb.reduce_mean(x=mb.mul(x=h,y=h),axes=[-1],keep_dims=True)
            z = mb.mul(x=h,y=mb.rsqrt(x=mb.add(x=r,y=np.float16(1/1024)),epsilon=np.float16(0)))
            gate = mb.mul(x=mb.silu(x=layer(4,z)),y=layer(5,z))
            return layer(7,mb.add(x=h,y=layer(6,gate)))
        ct.convert(net,convert_to='mlprogram',minimum_deployment_target=ct.target.iOS18,
                   skip_model_load=True).save(str(out/(name+'.mlpackage')))
else:
    raise ValueError('expected train or export')
