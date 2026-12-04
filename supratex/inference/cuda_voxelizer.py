"""Pinned CUDA FDG extension; private loader, no global package replacement."""
from functools import lru_cache
from pathlib import Path
from supratex.asset_paths import asset_root
import hashlib
import importlib.util

SHA256 = '6235259bbf074116e5668f5060c603debd57268e4b6ca581a897b36782e2f345'
COMMIT = 'e477c69457c650dc680c02c2a1fb2ca58d3429ad'
BINARY = asset_root() / 'deployment/cuda_ovoxel/voxel_cuda_candidate.so'

@lru_cache(maxsize=4)
def load(binary):
    try:
        if hashlib.sha256(Path(binary).read_bytes()).hexdigest() != SHA256:
            raise ValueError('CUDA O-Voxel binary SHA256 is not validated')
        spec = importlib.util.spec_from_file_location('voxel_cuda_candidate', binary)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, None
    except (OSError, ImportError, ValueError, RuntimeError, AttributeError) as exc:
        return None, f'{type(exc).__name__}: {exc}'

def prepare(torch, device):
    if torch.device(device).type != 'cuda' or not torch.cuda.is_available():
        return None, 'CUDA device unavailable'
    if torch.__version__.split('+')[0] != '2.6.0' or torch.version.cuda != '12.4':
        return None, 'CUDA O-Voxel binary requires PyTorch 2.6.0 / CUDA 12.4'
    if torch.cuda.get_device_capability(device) != (8, 0):
        return None, 'CUDA O-Voxel binary validated for sm_80 only'
    return load(str(BINARY))
