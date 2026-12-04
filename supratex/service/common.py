"""Shared bootstrap and HTTP helpers for the resident service processes."""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_JSON = Path(os.environ.get('SUPRA_TEX_MODELS', REPO_ROOT / 'ckpts/ready/models.json')).expanduser().resolve()
STUBS = Path(__file__).resolve().parent / '_stubs'


def bootstrap() -> dict:
    """Read the prepared models.json and set the same runtime environment as ``scripts/run_example.py``."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts.run_example import read_config, runtime_environment

    config = read_config(MODELS_JSON)
    os.environ.update(runtime_environment(config, os.environ.get('SUPRA_TEX_ATTENTION', 'auto')))
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1')
    for source in reversed(os.environ['PYTHONPATH'].split(os.pathsep)):
        if source and source not in sys.path:
            sys.path.insert(0, source)
    return config


def ensure_modelscope_importable() -> None:
    """DiffSynth imports ``modelscope`` at module load; weights are local, so a stub suffices if it is absent."""
    try:
        import modelscope  # noqa: F401
    except ImportError:
        if str(STUBS) not in sys.path:
            sys.path.insert(0, str(STUBS))


def http_json(url: str, payload: dict | None = None, timeout: float = 30) -> dict:
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    request = urllib.request.Request(url, data=data, method='GET' if payload is None else 'POST',
                                     headers={} if payload is None else {'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode('utf-8'))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')
        try:
            detail = json.loads(detail).get('error') or detail
        except (json.JSONDecodeError, AttributeError):
            pass
        raise RuntimeError(f'{url} HTTP {exc.code}: {detail}') from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f'cannot reach {url}: {exc.reason}') from exc


def gpu_resident_enabled() -> bool:
    from supratex.inference_options import load_options

    enabled = load_options().runtime.gpu_resident
    if enabled:
        import torch
        if torch.cuda.get_device_properties(0).total_memory < 75 * 1024 ** 3:
            raise RuntimeError('runtime.gpu_resident requires an exclusive 80 GB-class GPU per stage')
    return enabled


def send_json(handler, code: int, payload: dict) -> None:
    body = json.dumps(payload).encode('utf-8')
    handler.send_response(code)
    handler.send_header('Content-Type', 'application/json')
    handler.send_header('Content-Length', str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)
