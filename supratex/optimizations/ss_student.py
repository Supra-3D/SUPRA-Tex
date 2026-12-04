"""Explicit Sprint3D SS trajectory student; the Shape path is unchanged.

LoRA remains FP32 and unfused, as in the verified exploratory integration.
No extra classifier-free guidance is applied to the distilled flow.
"""
from pathlib import Path
from supratex.asset_paths import asset_root
import json
from contextlib import nullcontext

STUDENT_SHA256 = 'a938130271c96eaaf67643bb428aa2aa8e53033b09608ea3eedc5531d9b97396'
TIMES = (1.0, 0.9, 0.75, 0.6, 0.0)


def install_structure_student(pipe, model_root, options):
    options.validate()
    selection = options.geometry.ss_model
    if hasattr(pipe, '_ss_selection'):
        check_structure_selection(pipe, options)
        return
    if selection == 'original':
        pipe._ss_selection = selection
        return
    from .student_vendor.load import load_release, relative_state, check_target_modules, sha256_file
    from .student_vendor.lora import apply_lora, bind_lora_state, lora_parameter_names, lora_target_names

    release = asset_root() / 'models/sprint3d_ss'
    manifest = json.loads((release/'students.json').read_text())
    spec = manifest['students']['structure']
    if (spec['sha256'] != STUDENT_SHA256 or spec['fold'] != 'none'
            or spec['pipeline_key'] != 'sparse_structure_flow_model'
            or spec['steps']['t'] != list(TIMES) or spec['steps']['num_steps'] != 4
            or spec['steps']['update'] != 'euler' or spec['steps']['guidance_strength'] != 1.0):
        raise ValueError('unsupported SS student release or sampling contract')
    sources = json.loads((release/'sources.json').read_text())['sources']
    expected = {f['path']: f for source in sources if source['name']=='pixal3d' for f in source['files']}
    configured = pipe._pretrained_args['models']['sparse_structure_flow_model']
    base_hashes = {}
    for suffix in ('.json', '.safetensors'):
        entry = expected[spec['base_submodel'] + suffix]
        path = Path(model_root) / (configured + suffix)
        digest = sha256_file(path)
        if path.stat().st_size != entry['size'] or digest != entry['sha256']:
            raise ValueError(f'SS student base model mismatch: {path}')
        base_hashes[suffix] = digest
    weights = load_release(release, ['structure'], verify_sha256=True)['structure']
    model = pipe.models[weights.spec.model_key]
    check_target_modules(weights.spec, lora_target_names(model))
    adapters = apply_lora(model, rank=weights.spec.rank, alpha=weights.spec.alpha, init=False)
    state, prefix = relative_state(weights.state, lora_parameter_names(model))
    count = bind_lora_state(model, state)
    if count != 480 or len(adapters) != 240:
        raise ValueError(f'unexpected SS LoRA tensor count: {count}, {len(adapters)}')
    model.eval().requires_grad_(False)
    pipe._ss_selection = selection
    pipe._ss_student_audit = dict(model=selection, sha256=STUDENT_SHA256,
        base_sha256=base_hashes, tensors=count, adapters=len(adapters), rank=weights.spec.rank,
        alpha=weights.spec.alpha, fold='none', dtype='float32', times=list(TIMES),
        steps=4, guidance_strength=1.0, release=str(release))
    pipe._ss_student_calls = []
    print('SS_STUDENT_LOADED '+json.dumps(pipe._ss_student_audit),flush=True)


def check_structure_selection(pipe, options):
    if getattr(pipe, '_ss_selection', 'original') != options.geometry.ss_model:
        raise RuntimeError('SS model selection changed; restart worker with the requested --cfg')


def euler_rollout(flow, noise, condition):
    import torch
    sample = noise
    for t, next_t in zip(TIMES[:-1], TIMES[1:]):
        time = torch.tensor([1000.0*t]*sample.shape[0], device=sample.device, dtype=torch.float32)
        sample = sample - (t-next_t)*flow(sample, time, condition)
    return sample


def sample_structure_student(pipe, options, cond, resolution, num_samples=1, sampler_params=None):
    import torch
    from .adapters import audit
    from .condition_cache import condition_cache
    from .sprint_graph import graphed_forward
    check_structure_selection(pipe, options)
    if options.geometry.ss_steps != 4 or (sampler_params or {}).get('steps', 4) != 4:
        raise ValueError('SS distilled release requires exactly four steps')
    flow = pipe.models['sparse_structure_flow_model']
    # Preserve existing deployment noise/seed convention, including CPU generation.
    noise = torch.randn(num_samples,flow.in_channels,flow.resolution,flow.resolution,flow.resolution).to(pipe.device)
    accelerated = options.optimization == 'sprint'
    graph = accelerated and not pipe.low_vram and num_samples == 1
    context = (graphed_forward(flow,use_kv=True,strict=True,memo_kv=True) if graph
               else condition_cache(flow) if accelerated else nullcontext())
    if pipe.low_vram:flow.to(pipe.device)
    try:
        with context as stats:
            latent = euler_rollout(flow,noise,cond['cond'])
        if not torch.isfinite(latent).all():raise RuntimeError('nonfinite SS student output')
    finally:
        if pipe.low_vram:flow.cpu()
    decoder = pipe.models['sparse_structure_decoder']
    if pipe.low_vram:decoder.to(pipe.device)
    try:
        logits = decoder(latent)
        if not torch.isfinite(logits).all():raise RuntimeError('nonfinite SS decoder output')
        occupied = logits > 0
    finally:
        if pipe.low_vram:decoder.cpu()
    decoded_res = occupied.shape[2]
    if resolution > decoded_res or decoded_res % resolution:
        raise ValueError('SS support resolution must divide decoder resolution')
    if resolution != decoded_res:
        ratio = decoded_res//resolution
        occupied = torch.nn.functional.max_pool3d(occupied.float(),ratio,ratio,0)>0.5
    coords = torch.argwhere(occupied)[:,[0,2,3,4]].int()
    if not len(coords):raise RuntimeError('SS student produced empty support')
    record = dict(steps=4,times=list(TIMES),guidance_strength=1.0,support_resolution=resolution,
                  tokens=len(coords),cuda_graph=graph,graph_stats=dict(stats) if graph else None)
    pipe._ss_student_calls.append(record)
    audit('ss_distilled',**record)
    return coords
