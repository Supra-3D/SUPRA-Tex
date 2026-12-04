"""Small, explicit integration points for the optional Sprint implementation."""
from contextlib import contextmanager, nullcontext
import json

def audit(name, **values):
    print('SPRINT_AUDIT '+json.dumps(dict(operation=name,**values)),flush=True)

def mesh_factory(stock, optimization):
    if optimization == 'sprint':
        try:
            import fastpixal3d_cumesh
        except ImportError as error:
            audit('simplify',enabled=False,reason=str(error))
        else:
            audit('simplify',enabled=True)
            return fastpixal3d_cumesh.CuMesh()
    return stock.CuMesh()

def simplify_mesh(mesh, target, optimization, verbose=False):
    if optimization=='sprint' and type(mesh).__module__.startswith('fastpixal3d_cumesh'):
        return mesh.simplify(int(target),verbose=False,options={},sync_free=True,max_rounds=4096,
            sync_every=4,compact_edge_bits=True,ratio_thresh=5e-2,escalation_factor=20.,
            fuse_round_kernels=True,use_cuda_graph=False)
    return mesh.simplify(target,verbose=verbose)

def unwrap_mesh(mesh, size, optimization, **kwargs):
    if optimization != 'sprint':return mesh.uv_unwrap(**kwargs)
    import torch
    from .sprint_uv import uv_phase
    v,f=mesh.read()
    result=uv_phase(v,f.long(),torch.arange(len(v),device=v.device),size,use_stream=False)
    vv,ff,uv,vm=[result[k] for k in ('out_vertices','out_faces','out_uvs','out_vmaps')]
    if not torch.equal(vm[ff.long()],f.long()):raise RuntimeError('GPU UV changed face-corner mapping')
    audit('uv',enabled=True,stats=result['stats'])
    return vv,ff,uv,vm

def texture_maps(attrs,mask,layout,optimization):
    from supratex.inference.texture_export import prepare_texture_maps,quantize_texture
    if optimization != 'sprint':return prepare_texture_maps(attrs,mask,layout)
    import numpy as np
    from .sprint_bake import pullpush_fill
    packed=quantize_texture(pullpush_fill(attrs,mask))
    return tuple(np.ascontiguousarray(packed[...,layout[k]]) for k in ('base_color','metallic','roughness','alpha'))

def sample_grid(original,optimization,*args,**kwargs):
    if optimization != 'sprint':return original(*args,**kwargs)
    from .sprint_bake import fixed_bake_launch_config
    with fixed_bake_launch_config() as stats:
        out=original(*args,**kwargs)
    audit('bake_kernel',**dict(stats))
    return out

@contextmanager
def geometry_session(pipe, options, receipt):
    from .ss_student import check_structure_selection
    check_structure_selection(pipe, options)
    if options.geometry.ss_model == 'sprint_distilled':
        receipt['ss_student'] = dict(pipe._ss_student_audit)
        receipt['ss_student']['sampling_calls'] = []
        pipe._ss_student_calls = receipt['ss_student']['sampling_calls']
    from .sprint_conditioning import PipelineConditioning, SharedConditioning, verify_shared_weights
    if options.optimization != 'sprint':
        yield PipelineConditioning(pipe)
        return
    if not getattr(pipe,'_sprint_weights_verified',False):
        verify_shared_weights(pipe)
        pipe._sprint_weights_verified=True
    moved=[]
    try:
        for name in ('ss','shape_512','shape_1024'):
            model=getattr(pipe,'image_cond_model_'+name)
            previous=next(model.parameters()).device
            moved.append((model,previous));model.to(pipe.device)
        from pixal3d.modules.sparse import SparseTensor
        with SharedConditioning(pipe, sparse_tensor_cls=SparseTensor) as conditioning:
            yield conditioning
            receipt['sprint_conditioning']=conditioning.stats
    finally:
        for model,device in moved:model.to(device)

def sample_structure(pipe,options,*args,**kwargs):
    if options.geometry.ss_model == 'sprint_distilled':
        from .ss_student import sample_structure_student
        return sample_structure_student(pipe,options,*args,**kwargs)
    if options.optimization != 'sprint':return pipe.sample_sparse_structure(*args,**kwargs)
    from .condition_cache import condition_cache
    # CPU offload invalidates graph storage. Keep the original placement policy.
    if not pipe.low_vram:
        from .sprint_graph import graphed_forward
        with graphed_forward(pipe.models['sparse_structure_flow_model'],use_kv=True,strict=True,memo_kv=True) as stats:
            result=pipe.sample_sparse_structure(*args,**kwargs)
        audit('ss_cuda_graph',enabled=True,stats=stats)
        return result
    audit('ss_cuda_graph',enabled=False,reason='offload-compatible deployment uses eager forward')
    with condition_cache(pipe.models['sparse_structure_flow_model']):
        return pipe.sample_sparse_structure(*args,**kwargs)

def sample_shape(pipe,options,cond,model,coords,params):
    if options.optimization != 'sprint':return pipe.sample_shape_slat(cond,model,coords,params)
    from .condition_cache import condition_cache
    with condition_cache(model):return pipe.sample_shape_slat(cond,model,coords,params)
