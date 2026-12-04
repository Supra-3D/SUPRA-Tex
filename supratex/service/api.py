"""Resident coordinator: public /generate and /health endpoints.

Geometry and Qwen material run in their resident stage workers. Background removal,
MoGe camera estimation, material completion and GLB export stay in this process on the
completion GPU. All models load at startup and are reused by every request.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import shutil
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PIL import Image

from supratex.service.common import MODELS_JSON, REPO_ROOT, bootstrap, http_json, send_json

GEO_URL = os.environ.get('SUPRA_TEX_GEOMETRY_URL', 'http://127.0.0.1:21111').rstrip('/')
QWEN_URL = os.environ.get('SUPRA_TEX_QWEN_URL', 'http://127.0.0.1:21112').rstrip('/')
STATE_DIR = Path(os.environ.get('SUPRA_TEX_STATE_DIR', REPO_ROOT / 'outputs/service')).expanduser().resolve()
INFER_TIMEOUT = int(os.environ.get('SUPRA_TEX_TIMEOUT', '3600'))
# Sparse floater policy used when a request leaves ``optimize_geometry`` on (the default).
OPTIMIZE_GEOMETRY_POLICY = 'position_or_tiny'
COMPLETION_STEPS_RANGE = (1, 50)

_job_lock = threading.Lock()
# Per-request completion steps; None uses the profile's completion.steps. Set only while holding _job_lock.
_completion_steps_override: int | None = None
_state = {'ready': False, 'error': None, 'loaded_seconds': 0.0, 'stages': {},
          'warmup': {'enabled': False, 'complete': False}}


class Busy(RuntimeError):
    """The service is loading or already running a request."""


def _install_remote_frontends() -> None:
    """Route the frontend's geometry and Qwen calls to the stage workers (file transport)."""
    import supratex.frontend.pipeline as frontend

    def remote_geometry(package, model_source, input_dir, output_dir, *, seed=42, initial_mesh_scale=1.0,
                        scale_search=False, target_padding=3, max_iterations=2, cuda_visible_devices=None,
                        cache_dir=None, revision=None, local_files_only=False, inference_options=None,
                        sparse_floater_policy=None):
        del package, model_source, cuda_visible_devices, cache_dir, revision, local_files_only
        result = http_json(f'{GEO_URL}/run', {
            'input_dir': str(input_dir), 'output_dir': str(output_dir), 'seed': int(seed),
            'initial_mesh_scale': float(initial_mesh_scale), 'scale_search': bool(scale_search),
            'target_padding': int(target_padding), 'max_iterations': int(max_iterations),
            'inference_options': inference_options.to_dict() if inference_options else None,
            'sparse_floater_policy': sparse_floater_policy,
        }, timeout=INFER_TIMEOUT)
        if not result.get('ok'):
            raise RuntimeError(result.get('error') or 'geometry stage failed')
        return {'geometry': result['geometry'], 'camera': result['camera'], 'receipt': result['receipt']}

    def remote_qwen(runtime, base_model, model_source, condition, output, *, deps=None, cache_dir=None,
                    revision=None, local_files_only=False, device='cuda:0', cuda_visible_devices=None):
        del runtime, base_model, model_source, deps, cache_dir, revision, local_files_only, device, cuda_visible_devices
        result = http_json(f'{QWEN_URL}/run', {'condition': str(condition), 'output': str(output)}, timeout=INFER_TIMEOUT)
        if not result.get('ok'):
            raise RuntimeError(result.get('error') or 'material stage failed')
        return Path(result['albedo']), Path(result['mra'])

    def split_gpus(material_backend, device):
        del material_backend, device
        return 'geometry', 'qwen'

    frontend.run_geometry = remote_geometry
    frontend.run_qwen = remote_qwen
    frontend._split_frontend_gpus = split_gpus


def _install_resident_preprocessors() -> None:
    """Keep MoGe and RMBG-2 loaded across requests."""
    import supratex.frontend.camera as camera
    import supratex.frontend.pipeline as frontend
    import supratex.frontend.preprocess as preprocess

    moge_box: dict = {}

    def estimate(image, model_path, module_name='moge.model.v2', resolution_level=9, device='cuda', *,
                 depth_output=None, depth_result=None):
        import importlib

        import numpy as np
        import torch
        from PIL import Image as PILImage

        if not 0 <= resolution_level <= 9:
            raise ValueError('resolution_level must be in [0, 9]')
        if depth_output is not None:
            depth_output = Path(depth_output)
            if depth_output.exists():
                raise FileExistsError(f'image depth output must be new: {depth_output}')
        checkpoint = Path(model_path)
        checkpoint = checkpoint / 'model.pt' if checkpoint.is_dir() else checkpoint
        key = str(checkpoint.resolve())
        model = moge_box.get(key)
        if model is None:
            model_cls = getattr(importlib.import_module(module_name), 'MoGeModel', None)
            if model_cls is None:
                raise RuntimeError(f'{module_name} does not expose MoGeModel')
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            print('MoGe: loading (resident)', flush=True)
            model = model_cls.from_pretrained(str(checkpoint)).to(device).eval()
            moge_box[key] = model
        rgb = (image if isinstance(image, PILImage.Image) else PILImage.open(image)).convert('RGB')
        width, height = rgb.size
        tensor = torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255.0).permute(2, 0, 1).to(device)
        with torch.inference_mode():
            result = model.infer(tensor, resolution_level=resolution_level, force_projection=True, apply_mask=True)
        estimated = camera.camera_from_intrinsics(result['intrinsics'].squeeze().float().cpu().numpy(),
                                                  width, height, resolution_level=resolution_level)
        if depth_output is not None:
            depth = camera._image_depth(result, width, height)
            depth_output.parent.mkdir(parents=True, exist_ok=True)
            with depth_output.open('xb') as stream:
                np.save(stream, depth, allow_pickle=False)
        if depth_result is not None:
            depth_result['image_depth'] = camera._image_depth(result, width, height)
        del tensor, result
        return estimated

    camera.estimate = estimate
    frontend.estimate = estimate

    rmbg_box: dict = {}
    original_load = preprocess.RMBG2._load

    def rmbg_load(self):
        key = str(Path(self.model_path).resolve())
        cached = rmbg_box.get(key)
        if cached is None:
            print('RMBG-2: loading (resident)', flush=True)
            cached = original_load(self)
            rmbg_box[key] = (cached, self._torch)
        else:
            self._torch = cached[1]
            cached = cached[0]
        self._model = cached
        return self._model

    preprocess.RMBG2._load = rmbg_load
    preprocess.RMBG2.close = lambda self: None


def _install_completion_cache() -> dict:
    """Load the completion model and VAEs once and hand the cached objects to every request."""
    import supratex.inference.pipeline as pipeline
    import supratex.pipelines.observation_guided_completion as completion

    cache: dict = {}
    original_load_vae = pipeline._load_vae
    original_load_state = pipeline.load_completion_state_dict
    original_build = completion.build_completion_model

    def load_vae(models, stem):
        key = str(Path(stem).expanduser().resolve())
        if key not in cache:
            cache[key] = original_load_vae(models, stem)
        return cache[key]

    def load_state(checkpoint, *, torch_module=None):
        if 'completion_model' in cache:
            return {}
        return original_load_state(checkpoint, torch_module=torch_module)

    def build_model(config, state, assign_weights=True):
        if 'completion_model' not in cache:
            cache['completion_model'] = original_build(config, state, assign_weights=assign_weights)
        return cache['completion_model']

    pipeline._load_vae = load_vae
    pipeline.load_completion_state_dict = load_state
    completion.build_completion_model = build_model
    return cache


def _install_completion_steps() -> None:
    """Per-request completion steps. Only the sampler's ``steps`` changes, never the profile options,
    so the configuration digest still matches what the stage workers registered."""
    import supratex.pipelines.observation_guided_completion as completion

    original_sample = completion.sample_material_latents

    def sample_material_latents(*args, steps=25, **kwargs):
        if _completion_steps_override is not None:
            steps = _completion_steps_override
        return original_sample(*args, steps=steps, **kwargs)

    completion.sample_material_latents = sample_material_latents


def _completion_steps(req: dict, options) -> int:
    value = req.get('completion_steps')
    if value is None:
        return options.completion.steps
    low, high = COMPLETION_STEPS_RANGE
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'completion_steps must be an integer in [{low}, {high}]')
    return value


def _warmup_completion(config: dict, cache: dict) -> None:
    import supratex.inference.pipeline as pipeline
    from supratex.pipelines.observation_guided_completion import build_completion_model

    print('completion: loading', flush=True)
    started = time.perf_counter()
    model_config, dataset, checkpoint_path, _stats = pipeline.validate_completion_artifacts(
        config['model_config'], config['checkpoint'], config['trellis_root'])
    runtime = pipeline._runtime()
    torch, models = runtime['torch'], runtime['models']
    torch.cuda.set_device(0)
    ckpts = pipeline._completion_vae_root(config['trellis_root'])
    stems = [pipeline._stem(ckpts / 'shape_enc_next_dc_f16c32_fp16', 'shape encoder'),
             pipeline._stem(ckpts / 'tex_enc_next_dc_f16c32_fp16', 'material encoder')]
    decoder_stems = pipeline.completion_decoder_stems(model_config, dataset, config['model_config'], config['trellis_root'])
    stems.extend(pipeline._stem(path, path.name) for path in decoder_stems.values())
    for stem in stems:
        pipeline._load_vae(models, stem).to('cuda').eval()
    state = pipeline.load_completion_state_dict(checkpoint_path, torch_module=torch)
    cache['completion_model'] = build_completion_model(model_config, state, assign_weights=True).to('cuda').eval()
    del state
    torch.cuda.empty_cache()
    print(f'completion: loaded in {time.perf_counter() - started:.1f}s', flush=True)


def _has_useful_alpha(img: Image.Image) -> bool:
    if img.mode != 'RGBA':
        return False
    extrema = img.getextrema()
    return bool(extrema) and len(extrema) >= 4 and extrema[3][0] < 255


def _worker_health(url: str) -> dict:
    """A worker answers 503 while loading or after a failed load; keep its JSON body
    (which names the stage and its error) instead of turning it into an exception."""
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(f'{url}/health', timeout=5) as response:
            return json.loads(response.read().decode('utf-8'))
    except urllib.error.HTTPError as exc:
        try:
            return json.loads(exc.read().decode('utf-8'))
        except ValueError:
            return {'ok': False, 'ready': False, 'error': f'HTTP {exc.code}'}
    except Exception as exc:  # not listening yet, or unreachable
        return {'ok': False, 'ready': False, 'error': str(exc)}


def _stage_health() -> dict:
    return {name: _worker_health(url) for name, url in (('geometry', GEO_URL), ('qwen', QWEN_URL))}


def _make_args(config: dict, image: Path, output: Path, work: Path, seed: int, use_alpha: bool, options):
    from supratex.inference_options import apply_options

    defaults = config.get('defaults') or {}
    args = SimpleNamespace(
        input=image, output=output, work_dir=work, seed=int(seed),
        attention=defaults.get('attention', 'auto'), low_vram=False, material_backend='qwen-image',
        local_files_only=True, cache_dir=None, use_input_alpha=use_alpha,
        rmbg_model=config.get('rmbg_model'), moge_model=config['moge_model'], resolution_level=9,
        geometry_package=Path(config['geometry_package']), geometry_model=config['geometry_model'],
        geometry_revision=None, geometry_initial_mesh_scale=1.0, geometry_scale_search=False,
        parallel_frontend=True, geometry_target_padding=3, geometry_max_iterations=2,
        firered_package=REPO_ROOT / 'supratex/frontend/material_model', firered_base=None,
        material_base=config['material_base'], qwen_runtime=Path(config['qwen_runtime']), qwen_deps=None,
        material_model=config['material_model'], material_weights=None, material_spec=None,
        material_checkpoint_manifest=None, revision=None, material_revision=None,
        pretrained=config['pretrained'], model_config=Path(config['model_config']),
        checkpoint=Path(config['checkpoint']), trellis_root=Path(config['trellis_root']),
        no_filter=False, dual_view=False, refine=True, remove_floaters=True, gutter=False, back_view_dir=None,
        texture_size=int(defaults.get('texture_size', 4096)),
        decimation_target=int(defaults.get('decimation_target', 500000)),
        texture_format=defaults.get('texture_format', 'png'), _pipeline_config=config,
    )
    # The profile overrides export/postprocess fields (refine, texture size, faces, ...).
    return apply_options(args, options)


def _generate(req: dict) -> dict:
    global _completion_steps_override
    if not _state['ready']:
        raise Busy(_state['error'] or 'SUPRA-Tex is still loading models')
    if not isinstance(req, dict) or not isinstance(req.get('save_dir'), str) or not isinstance(req.get('image_base64'), str):
        raise ValueError('save_dir and image_base64 must be strings')
    from supratex.case_timing import CaseTiming
    from supratex.inference.voxelizer import status as voxelizer_status
    from supratex.inference_options import save_options
    from supratex.service_profiles import current_service

    profile, options = current_service().select(req.get('profile'))
    optimize_geometry = req.get('optimize_geometry', True)
    if type(optimize_geometry) is not bool:
        raise ValueError('optimize_geometry must be a boolean')
    sparse_floater_policy = OPTIMIZE_GEOMETRY_POLICY if optimize_geometry else 'off'
    completion_steps = _completion_steps(req, options)
    if not _job_lock.acquire(blocking=False):
        raise Busy('SUPRA-Tex is running another request; retry later')
    _completion_steps_override = completion_steps
    save_dir = Path(os.path.abspath(os.path.expanduser(req['save_dir'])))
    glb_path = save_dir / 'mesh.glb'
    work_dir = save_dir / 'supra_tex_work'
    staging_glb = save_dir / 'supra_tex_staging.glb'
    input_path = save_dir / 'supra_tex_input.png'
    timing = None
    try:
        save_dir.mkdir(parents=True, exist_ok=True)
        input_image = Image.open(io.BytesIO(base64.b64decode(req['image_base64'])))
        use_alpha = _has_useful_alpha(input_image.convert('RGBA'))
        input_image.convert('RGBA' if use_alpha else 'RGB').save(input_path)
        for path in (staging_glb, glb_path):
            if path.exists() or path.is_symlink():
                path.unlink()
        if work_dir.exists():
            shutil.rmtree(work_dir)
        from infer import run as infer_run

        save_options(save_dir / 'effective_config.json', options)
        arguments = _make_args(_state['config'], input_path, staging_glb, work_dir, int(req.get('seed', 42)),
                               use_alpha, options)
        arguments.sparse_floater_policy = sparse_floater_policy
        if options.runtime.ipc_arrays:
            from supratex.array_ipc import call
            arguments.array_workers = {stage: (lambda payload, stage=stage: call(stage, payload, options))
                                       for stage in ('geometry', 'qwen')}
        timing = CaseTiming(str(save_dir))
        started = time.time()
        timing.start()
        print(f'generate profile={profile} seed={req.get("seed", 42)} alpha={use_alpha} refine={arguments.refine} '
              f'optimize_geometry={optimize_geometry}({sparse_floater_policy}) completion_steps={completion_steps}',
              flush=True)
        infer_run(arguments)
        if not staging_glb.is_file() or staging_glb.stat().st_size <= 0:
            raise RuntimeError(f'no GLB was written: {staging_glb}')
        # Keep the sparse-structure model/step audit before transient files are removed.
        geometry_receipts = list(work_dir.rglob('geometry_receipt.json'))
        if len(geometry_receipts) == 1:
            receipt_tmp = save_dir / 'geometry_receipt.tmp'
            shutil.copyfile(geometry_receipts[0], receipt_tmp)
            os.replace(receipt_tmp, save_dir / 'geometry_receipt.json')
        elif options.geometry.ss_model == 'sprint_distilled':
            raise RuntimeError('missing or ambiguous SS student geometry receipt')
        if options.postprocess.refine:
            refine_receipt = work_dir / 'refine' / 'receipt.json'
            if not refine_receipt.is_file():
                raise RuntimeError('missing refinement receipt')
            shutil.copyfile(refine_receipt, save_dir / 'refine_receipt.json')
            overlap_receipt = work_dir / 'refine' / 'preds' / 'export_overlap.json'
            if overlap_receipt.is_file():
                shutil.copyfile(overlap_receipt, save_dir / 'export_overlap.json')
        os.replace(staging_glb, glb_path)
        timing.finish()
        shutil.rmtree(work_dir, ignore_errors=True)
        elapsed = time.time() - started
        print(f'done {glb_path} | {datetime.now():%Y-%m-%d %H:%M:%S} | {elapsed:.1f}s', flush=True)
        result = {
            'status': 'done', 'glb_path': str(glb_path), 'backend': 'supra-tex', 'resident': True,
            'elapsed': elapsed, 'timing': timing.value, 'profile': profile, 'config_sha256': options.digest(),
            'optimize_geometry': optimize_geometry, 'sparse_floater_policy': sparse_floater_policy,
            'completion_steps': completion_steps, 'voxelizer': voxelizer_status(),
        }
        (save_dir / 'api_receipt.json').write_text(json.dumps(result, indent=2))
        return result
    except Exception as exc:
        if timing is not None:
            timing.finish()
            exc.timing = timing.value
            (save_dir / 'api_receipt.json').write_text(json.dumps({
                'status': 'error', 'error': str(exc), 'timing': timing.value, 'profile': profile,
                'config_sha256': options.digest(), 'completion_steps': completion_steps}, indent=2))
        raise
    finally:
        _completion_steps_override = None
        _job_lock.release()


def _startup_warmup() -> None:
    """Run one real case per profile before reporting ready, so the first user request is warm."""
    image_path = os.environ.get('SUPRA_TEX_WARMUP_IMAGE')
    if not image_path:
        return
    from supratex.service_profiles import current_service

    image = Path(image_path).resolve()
    data = image.read_bytes()
    _state['warmup'] = {'enabled': True, 'complete': False, 'image': str(image),
                        'input_sha256': hashlib.sha256(data).hexdigest()}
    deadline = time.monotonic() + int(os.environ.get('SUPRA_TEX_STARTUP_TIMEOUT', '1800'))
    while True:
        stages = _stage_health()
        errors = {k: v.get('error') for k, v in stages.items() if v.get('error') and v.get('stage')}
        if errors:
            raise RuntimeError(f'stage worker failed to start: {errors}')
        if all(v.get('ready') for v in stages.values()):
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(f'stage workers not ready: {stages}')
        time.sleep(2)
    service = current_service()
    profiles = [service.default] + [p for p in service.profiles if p != service.default]
    runs = {}
    for profile in profiles:
        out = STATE_DIR / 'warmups' / uuid.uuid4().hex
        req = {'image_base64': base64.b64encode(data).decode(), 'save_dir': str(out), 'seed': 42}
        if profile is not None:
            req['profile'] = profile
        result = _generate(req)
        runs[profile or 'default'] = dict(timing=result['timing'], output=str(out), config_sha256=result['config_sha256'])
        if profile == service.default:
            _state['warmup'].update(timing=result['timing'], output=str(out))
        (out / 'startup_warmup.json').write_text(json.dumps(runs[profile or 'default'], indent=2))
    _state['warmup'].update(complete=True, profiles=runs)


class ApiHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        print('[api] ' + fmt % args, flush=True)

    def do_GET(self) -> None:
        if self.path.split('?', 1)[0] != '/health':
            send_json(self, 404, {'ok': False, 'error': 'not found'})
            return
        from supratex.inference.voxelizer import status as voxelizer_status

        stages = _stage_health()
        # The HTTP server binds only after the startup warmup, so warmup state needs no check here.
        ok = _state['ready'] and all(item.get('ready') for item in stages.values())
        send_json(self, 200 if ok else 503, {
            'ok': ok, 'ready': ok, 'error': _state['error'], 'busy': _job_lock.locked(),
            'inference_config': _state.get('inference_config'), 'config_sha256': _state.get('config_sha256'),
            'service_profiles': _state.get('service_profiles'), 'warmup': _state['warmup'],
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES', ''), 'backend': 'supra-tex',
            'resident': True, 'models': str(MODELS_JSON), 'loaded_seconds': round(_state['loaded_seconds'], 1),
            'stages': stages, 'voxelizer': voxelizer_status(),
        })

    def do_POST(self) -> None:
        empty_timing = dict(run_started_at=None, run_finished_at=None, run_seconds=None)
        if self.path.split('?', 1)[0] != '/generate':
            send_json(self, 404, {'ok': False, 'error': 'not found'})
            return
        try:
            payload = json.loads(self.rfile.read(int(self.headers.get('Content-Length', '0'))).decode('utf-8'))
        except (ValueError, UnicodeError) as exc:
            send_json(self, 400, {'ok': False, 'error': str(exc), 'timing': empty_timing})
            return
        try:
            send_json(self, 200, _generate(payload))
        except Exception as exc:
            traceback.print_exc()
            code = 400 if isinstance(exc, (ValueError, KeyError)) else 503 if isinstance(exc, Busy) else 500
            send_json(self, code, {'ok': False, 'detail': str(exc), 'timing': getattr(exc, 'timing', empty_timing)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=int(os.environ.get('SUPRA_TEX_PORT', '21100')))
    parser.add_argument('--host', default=os.environ.get('SUPRA_TEX_HOST', '127.0.0.1'))
    parser.add_argument('--cfg', type=Path, help='profile registry or single inference YAML')
    args = parser.parse_args()
    from supratex.service_profiles import install_service, load_service

    service = load_service(args.cfg)
    install_service(service)
    _state.update(service_profiles=service.summary(), inference_config=service.options.to_dict(),
                  config_sha256=service.options.digest())
    started = time.perf_counter()
    try:
        config = bootstrap()
        os.environ['SUPRATEX_LOW_VRAM'] = '0'
        _state['config'] = config
        _install_remote_frontends()
        _install_resident_preprocessors()
        cache = _install_completion_cache()
        _install_completion_steps()
        _warmup_completion(config, cache)
        _state['ready'] = True
        _startup_warmup()
        _state['loaded_seconds'] = time.perf_counter() - started
    except Exception as exc:
        _state['ready'] = False
        _state['error'] = f'{type(exc).__name__}: {exc}'
        traceback.print_exc()
        print(f'api: startup failed: {_state["error"]}', flush=True)
    server = ThreadingHTTPServer((args.host, args.port), ApiHandler)
    print(f'SUPRA-Tex resident API | models={MODELS_JSON} | {args.host}:{args.port} | ready={_state["ready"]}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
