"""Exact fixed-condition linear outputs, scoped to one denoising invocation."""
from contextlib import contextmanager
import torch

@contextmanager
def condition_cache(model):
    assert not model.training and not torch.is_grad_enabled()
    entries={}; originals=[]; refs=[]; casts={}; stats=dict(hits=0,misses=0,bytes=0)
    limit=768*1024**2
    def version(x):
        try:return x._version
        except RuntimeError:return None
    def signature(x):return (id(x),version(x),tuple(x.shape),tuple(x.stride()),x.dtype,x.device)
    def cast(x):
        if isinstance(x,dict):return {k:cast(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):
            # Global list-of-tensors is packed identically to the model.
            if isinstance(x,list) and x and all(torch.is_tensor(v) for v in x):
                from pixal3d.modules.sparse import VarLenTensor
                key=('list',tuple(signature(v) for v in x))
                if key not in casts:casts[key]=VarLenTensor.from_tensor_list([cast(v) for v in x]);refs.extend(x)
                return casts[key]
            return type(x)(cast(v) for v in x)
        if torch.is_tensor(x):
            if not x.is_floating_point():return x
            key=signature(x)
            if key not in casts:casts[key]=x.to(model.dtype);refs.append(x)
            return casts[key]
        if hasattr(x,'feats') and hasattr(x,'replace'):return x.replace(cast(x.feats))
        return x
    original_forward=model.forward
    def forward(x,t,cond,**kw):return original_forward(x,t,cast(cond),**kw)
    model.forward=forward
    for name,module in model.named_modules():
        if not isinstance(module,torch.nn.Linear) or not (name.endswith('to_kv') or name.endswith('proj_linear')):continue
        original=module.forward
        def cached(x, original=original,module=module):
            key=(id(module),signature(x),version(module.weight),None if module.bias is None else version(module.bias))
            if key in entries:stats['hits']+=1;return entries[key]
            value=original(x);stats['misses']+=1
            size=value.numel()*value.element_size()
            if stats['bytes']+size<=limit:entries[key]=value;refs.append(x);stats['bytes']+=size
            return value
        originals.append((module,original));module.forward=cached
    try:yield stats
    finally:
        model.forward=original_forward
        for module,original in originals:module.forward=original
        entries.clear();refs.clear();casts.clear()
        print('CONDITION_CACHE',stats,flush=True)
