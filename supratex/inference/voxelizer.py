"""Validated ordered CPU FDG conversion with an explicit original-CPU fallback.

No global o_voxel mutation, CUDA imports, checkpoint changes or GPU allocation.
"""
from functools import lru_cache, wraps
from pathlib import Path
from supratex.asset_paths import asset_root
import hashlib
import importlib.util
import threading
import time
import types
import warnings

CANDIDATE_SHA256 = 'dee48af3d5c84df0fc135137eaa389f0bdad41cab8efe69fc3ec9180ede7287a'
BASELINE_SHA256 = frozenset({
    'f8ac21d115c8b241cb21effaa70649bd3f9ac2ec6d0de5b24e6f7be73147882d',
    '10e1652a42f93442e6d1401886ccc48934f554d064a1924eff0376c56bc32952',
})
WRAPPER_SHA256 = '112bd474d580f279ac196129f7989df6fdafa7ed7e08c350f2b386553e73e17d'
_BINARY = asset_root() / 'deployment/ordered_cpu_ovoxel/voxel_ordered_eigen3490.so'
_lock = threading.Lock()
_last = None
_warned = set()

def status():
    """Last conversion in this process; None before its first geometry encoding."""
    with _lock:
        return None if _last is None else dict(_last)

def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class _Proxy:
    def __init__(self, base, **overrides):
        self._base = base
        self.__dict__.update(overrides)
    def __getattr__(self, name):
        return getattr(self._base, name)

@lru_cache(maxsize=8)
def _prepare(original, binary):
    """Cache verified private wrapper, including a failed load's fallback reason."""
    try:
        raw = original.__wrapped__
        baseline = raw.__globals__['_C']
        if _sha(baseline.__file__) not in BASELINE_SHA256:
            raise ValueError('baseline binary SHA256 is not validated')
        if _sha(raw.__code__.co_filename) != WRAPPER_SHA256:
            raise ValueError('o_voxel Python wrapper SHA256 is not validated')
        if _sha(binary) != CANDIDATE_SHA256:
            raise ValueError('ordered CPU binary SHA256 is not validated')
        spec = importlib.util.spec_from_file_location('voxel_ordered_eigen3490', binary)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        clone = types.FunctionType(raw.__code__, dict(raw.__globals__, _C=_Proxy(
            baseline, mesh_to_flexible_dual_grid_cpu=module.mesh_to_flexible_dual_grid_cpu)),
            raw.__name__, raw.__defaults__, raw.__closure__)
        clone.__kwdefaults__ = raw.__kwdefaults__
        return raw.__globals__['torch'].no_grad()(wraps(raw)(clone)), None
    except (OSError, ImportError, ValueError, RuntimeError, AttributeError, KeyError) as exc:
        return None, f'{type(exc).__name__}: {exc}'

def _convert_cpu(runtime, *, enabled, **kwargs):
    """Use ordered CPU only for the fixed ABI/parameter domain already validated."""
    global _last
    original = runtime['o_voxel'].convert.mesh_to_flexible_dual_grid
    resolution = kwargs.get('grid_size')
    supported = (type(resolution) is int and resolution in (256, 512, 1024)
                 and type(kwargs.get('aabb')) is list
                 and all(type(row) is list for row in kwargs['aabb'])
                 and kwargs['aabb'] == [[-.5]*3, [.5]*3]
                 and kwargs.get('voxel_size') is None
                 and (kwargs.get('face_weight', 1.), kwargs.get('boundary_weight', .2),
                      kwargs.get('regularization_weight', .01)) == (1., .2, .01)
                 and kwargs['vertices'].device.type == 'cpu'
                 and kwargs['faces'].device.type == 'cpu')
    reason = 'disabled' if not enabled else ('unsupported_parameters' if not supported else None)
    selected = None
    if enabled and supported:
        selected, reason = _prepare(original, str(_BINARY))
        if reason:
            with _lock:
                if reason not in _warned:
                    warnings.warn('Ordered CPU O-Voxel unavailable; using original CPU: '+reason, RuntimeWarning)
                    _warned.add(reason)
    backend = 'ordered_cpu' if selected is not None else 'original_cpu'
    began = time.perf_counter()
    # Do not mask an execution error after a validated candidate has been selected.
    result = (selected or original)(**kwargs)
    report = dict(requested=bool(enabled), backend=backend,
                  resolution=resolution if type(resolution) is int else None,
                  fallback_reason=reason, seconds=time.perf_counter()-began,
                  candidate_sha256=CANDIDATE_SHA256 if selected is not None else None)
    with _lock:
        _last = report
    return result


def convert(runtime, *, enabled, backend='auto', device='cpu', **kwargs):
    """Dispatch a requested backend, preserving GPU tensors into the encoder.

    auto retains the legacy ordered_cpu_voxel switch. CUDA load/compatibility
    failures fall back to that CPU policy; execution failures remain errors.
    """
    global _last
    if backend not in ('auto', 'original_cpu', 'ordered_cpu', 'cuda'):
        raise ValueError('invalid voxel backend: '+str(backend))
    torch = runtime['torch']
    resolution = kwargs.get('grid_size')
    cuda_reason = None
    if backend == 'cuda':
        from . import cuda_voxelizer
        supported = (type(resolution) is int and resolution in (256, 512, 1024)
                     and kwargs.get('aabb') == [[-.5]*3, [.5]*3]
                     and kwargs.get('voxel_size') is None
                     and (kwargs.get('face_weight', 1.), kwargs.get('boundary_weight', .2),
                          kwargs.get('regularization_weight', .01)) == (1., .2, .01))
        module, cuda_reason = cuda_voxelizer.prepare(torch, device) if supported else (None, 'unsupported_parameters')
        if module is not None:
            # Input geometry remains unchanged. The extension consumes [0,1]
            # grid-local coordinates and returns dual vertices in that frame.
            with torch.no_grad(), torch.cuda.device(device):
                torch.cuda.synchronize(device)
                began = time.perf_counter()
                vertices = (kwargs['vertices'].to(device=device, dtype=torch.float32) + .5).contiguous()
                faces = kwargs['faces'].to(device=device, dtype=torch.int32).contiguous()
                result = module.convert(vertices, faces, [1./resolution]*3,
                                        [0, 0, 0, resolution, resolution, resolution], 1., .2, .01)
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter()-began
            with _lock:
                _last = dict(requested=True, requested_backend='cuda', backend='cuda',
                             resolution=resolution, device=str(torch.device(device)),
                             fallback_reason=None, seconds=elapsed,
                             candidate_sha256=cuda_voxelizer.SHA256,
                             upstream_commit=cuda_voxelizer.COMMIT, numerically_exact=False)
            return result
        with _lock:
            if cuda_reason not in _warned:
                warnings.warn('CUDA O-Voxel unavailable; using CPU fallback: '+cuda_reason, RuntimeWarning)
                _warned.add(cuda_reason)
    cpu_enabled = enabled if backend in ('auto', 'cuda') else backend == 'ordered_cpu'
    cpu_kwargs = dict(kwargs, vertices=kwargs['vertices'].float().cpu().contiguous(),
                      faces=kwargs['faces'].long().cpu().contiguous())
    result = _convert_cpu(runtime, enabled=cpu_enabled, **cpu_kwargs)
    with _lock:
        _last['requested_backend'] = backend
        if backend == 'cuda':
            _last['requested'] = True
            _last['cpu_fallback_reason'] = _last['fallback_reason']
            _last['fallback_reason'] = cuda_reason
    return result
