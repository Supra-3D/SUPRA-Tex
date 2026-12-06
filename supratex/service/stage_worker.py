"""Resident stage worker: load geometry or Qwen material once, then only run inference.

Run one process per GPU; ``serve.py`` starts both stages with the right environment.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from supratex.service.common import bootstrap, ensure_modelscope_importable, gpu_resident_enabled, send_json


class Stage:
    def __init__(self, name: str):
        self.name = name
        self.lock = threading.Lock()
        self.ready = False
        self.error: str | None = None
        self.loaded_seconds = 0.0

    def health(self) -> dict:
        return {
            'ok': self.ready and self.error is None,
            'ready': self.ready,
            'stage': self.name,
            'error': self.error,
            'loaded_seconds': round(self.loaded_seconds, 1),
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES', ''),
            'resident': True,
            'gpu_resident': gpu_resident_enabled() if self.ready else None,
        }


STAGE = Stage('unset')
HANDLER = None


def _load_geometry(config: dict) -> None:
    from supratex.frontend.geometry_runner import build_native_pipeline, run as geometry_run
    from supratex.inference.export_overlap import PreparedExports
    from supratex.inference_options import InferenceOptions, load_options
    from supratex.service_profiles import validate_registered

    package = Path(config['geometry_package'])
    model_root = Path(config['geometry_model'])
    if str(package) not in sys.path:
        sys.path.insert(0, str(package))
    started = time.perf_counter()
    print('geometry: loading Pixal3D', flush=True)
    pipeline = build_native_pipeline(model_root)
    if gpu_resident_enabled():
        pipeline.low_vram = False
        pipeline.cuda()
        for name in ('ss', 'shape_512', 'shape_1024'):
            getattr(pipeline, 'image_cond_model_' + name).to('cuda')
        print('geometry: all models resident on GPU', flush=True)
    STAGE.loaded_seconds = time.perf_counter() - started
    print(f'geometry: loaded in {STAGE.loaded_seconds:.1f}s', flush=True)

    export_worker = PreparedExports(load_options()) if load_options().runtime.overlap_export else None

    def handle(payload: dict) -> dict:
        if payload.get('operation'):
            if export_worker is None:
                raise RuntimeError('overlap export is disabled')
            return export_worker.handle(payload)
        selected = (InferenceOptions.from_dict(payload['inference_options'])
                    if payload.get('inference_options') else load_options())
        validate_registered(selected)
        output_dir = Path(payload['output_dir'])
        result = geometry_run(
            package, model_root, Path(payload['input_dir']), output_dir,
            options=selected,
            seed=int(payload.get('seed', 42)),
            initial_mesh_scale=float(payload.get('initial_mesh_scale', 1.0)),
            scale_search=bool(payload.get('scale_search', False)),
            target_padding=int(payload.get('target_padding', 3)),
            max_iterations=int(payload.get('max_iterations', 2)),
            pipeline=pipeline, prepared_input=payload.get('prepared_input'),
            sparse_floater_policy=payload.get('sparse_floater_policy'),
        )
        if payload.get('prepared_input') is not None:
            return result
        return {'geometry': str(output_dir / 'geometry.pt'), 'camera': str(output_dir / 'camera.json'),
                'receipt': str(output_dir / 'geometry_receipt.json')}

    global HANDLER
    HANDLER = handle


class QwenResident:
    """Keeps the Qwen material model in this process.

    Without ``runtime.gpu_resident`` the text encoder and the DiT take turns on the GPU.
    """

    def __init__(self, config: dict):
        import torch

        ensure_modelscope_importable()
        runtime = Path(config['qwen_runtime'])
        infer_path = runtime / 'examples/qwen_image_21/pbr/infer.py'
        for source in (runtime, infer_path.parent):
            if str(source) not in sys.path:
                sys.path.insert(0, str(source))
        spec = importlib.util.spec_from_file_location('supra_qwen_pbr_infer', infer_path)
        if spec is None or spec.loader is None:
            raise ImportError(f'cannot load {infer_path}')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.mod = module
        self.torch = torch

        from supratex.frontend.qwen_image import CANVAS, find_checkpoint
        checkpoint = find_checkpoint(Path(config['material_model']))
        base = Path(config['material_base'])
        started = time.perf_counter()
        print('qwen: loading material model', flush=True)
        cfg, weights, step = module.load_checkpoint(checkpoint)
        if cfg['resolution'] != CANVAS:
            raise ValueError(f"Qwen material model resolution is {cfg['resolution']}; "
                             f'SUPRA-Tex needs a model trained at {CANVAS}')
        os.environ['DIFFSYNTH_ATTENTION_IMPLEMENTATION'] = cfg['attention_backend']
        if cfg['deterministic_algorithms']:
            os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(cfg['deterministic_algorithms'])
        self.device = torch.device('cuda:0')
        torch.cuda.set_device(self.device)
        self.cfg = cfg | {'model_root': str(base)}
        self.step = step
        self.checkpoint = checkpoint
        self.base = base

        from diffsynth.models.qwen_image_21_text_encoder import QwenImage21TextEncoder
        from diffsynth.models.qwen_image_21_vae import QwenImage21VAE
        from diffsynth.pipelines.qwen_image_21 import QwenImage21Pipeline
        from diffsynth.utils.state_dict_converters.qwen_image_21_text_encoder import (
            QwenImage21TextEncoderStateDictConverter,
        )
        from inference_utils import checkpoint_component, explicit_load
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(str(base / 'processor'), local_files_only=True)
        processor.image_processor.size = {'shortest_edge': cfg['resolution'] ** 2, 'longest_edge': cfg['resolution'] ** 2}
        pipe = QwenImage21Pipeline(device=self.device, torch_dtype=torch.bfloat16)
        pipe.processor = processor
        self.pipe = pipe
        self.vae = explicit_load(QwenImage21VAE, checkpoint_component(base, 'vae'), self.device, torch.bfloat16)
        pipe.vae = self.vae
        self.encoder = explicit_load(QwenImage21TextEncoder, checkpoint_component(base, 'text_encoder'), self.device,
                                     torch.bfloat16, QwenImage21TextEncoderStateDictConverter)
        pipe.text_encoder = self.encoder
        self.model = module.build_model(self.cfg, self.device)
        module.strict_load_adapter(self.model, weights)
        del weights
        self.gpu_resident = gpu_resident_enabled()
        if not self.gpu_resident:
            self.encoder.to('cpu')
            torch.cuda.empty_cache()
        STAGE.loaded_seconds = time.perf_counter() - started
        print(f'qwen: loaded in {STAGE.loaded_seconds:.1f}s', flush=True)

    def run(self, condition: Path, output: Path, *, image_array=None):
        import json

        from PIL import Image, ImageChops
        from diffsynth.pipelines.qwen_image_21 import QwenImage21Unit_EditImageEmbedder, QwenImage21Unit_PromptEmbedder

        module, torch = self.mod, self.torch
        targets = [output / name for name in
                   ('native', 'input_rgba.png', 'inference.log', 'albedo.png', 'mra.png', 'qwen_receipt.json')]
        if any(path.exists() for path in targets):
            raise FileExistsError('Qwen material outputs already exist; select a fresh output directory')
        with (Image.fromarray(image_array) if image_array is not None else Image.open(condition)) as image:
            if image.mode != 'RGBA' or image.width != image.height:
                raise ValueError("Qwen condition must be the frontend's square straight RGBA canvas")
            source_size = image.size
            square = image.copy() if image.size == (1024, 1024) else image.resize((1024, 1024), Image.Resampling.LANCZOS)
        native = output / 'native'
        if image_array is None:
            output.mkdir(parents=True, exist_ok=True)
            square.save(output / 'input_rgba.png')
            native.mkdir()

        device = self.device
        resolution = self.cfg['resolution']
        if not self.gpu_resident:
            self.model.to('cpu')
            self.encoder.to(device)
        self.pipe.text_encoder = self.encoder
        self.pipe.vae = self.vae
        try:
            with torch.inference_mode():
                edited = QwenImage21Unit_EditImageEmbedder().process(
                    self.pipe, edit_image=[square], height=resolution, width=resolution,
                    tiled=False, tile_size=256, tile_stride=192)
                if edited['edit_image'][0].size != square.size:
                    raise ValueError('native edit path changed dimensions')
                rgb = edited['edit_latents'][0]
                values = QwenImage21Unit_PromptEmbedder().process(self.pipe, prompt=module.PROMPT, edit_image=[square])
            conditions = module.canonical_conditions(dict(values, rgb=rgb), resolution)
        finally:
            if not self.gpu_resident:
                self.encoder.to('cpu')
                torch.cuda.empty_cache()
        if not self.gpu_resident:
            self.model.to(device)
        _latent, decoded = module.predict_and_decode(self.model, self.vae, conditions, self.cfg, low_vram=False)
        maps, _diagnostics = module.output_maps(decoded, square, square,
                                                {'offset': [0, 0], 'content_size': [1024, 1024]}, False)
        coverage = square.getchannel('A')
        packed = []
        for name, image in zip(('albedo', 'mra'), maps):
            if image.mode != 'RGBA' or image.size != (1024, 1024):
                raise ValueError(f'Qwen native {name} must be RGBA 1024x1024')
            if ImageChops.difference(image.getchannel('A'), coverage).getbbox() is not None:
                raise ValueError(f'Qwen native {name} coverage differs from its input')
            if name == 'mra':
                if image.getchannel('B').getextrema() != (255, 255):
                    raise ValueError('Qwen native MR.B must be the constant 255 placeholder')
                packed.append(Image.merge('RGB', (image.getchannel('R'), image.getchannel('G'), coverage)))
            else:
                packed.append(image.convert('RGB'))
        if image_array is not None:
            import numpy as np
            return tuple(np.asarray(image) for image in packed)
        albedo, mra = output / 'albedo.png', output / 'mra.png'
        for image, path in zip(packed, (albedo, mra)):
            image.save(path)
            image.save(native / path.name)
        report = {
            'status': 'complete', 'checkpoint_step': self.step,
            'config': {key: self.cfg[key] for key in ('resolution', 'noise_seed', 'attention_backend')},
            'memory_policy': 'full_gpu_resident' if self.gpu_resident else 'process_resident_cpu_swap',
            'source_size': list(source_size),
        }
        (native / 'REPORT.json').write_text(json.dumps(report) + '\n', encoding='utf-8')
        receipt = {'backend': 'qwen-image', 'checkpoint': str(self.checkpoint), 'checkpoint_step': self.step,
                   'base_model': str(self.base), 'status': 'complete', 'resident': True}
        (output / 'qwen_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
        return albedo, mra


def _load_qwen(config: dict) -> None:
    resident = QwenResident(config)

    def handle(payload: dict) -> dict:
        albedo, mra = resident.run(Path(payload.get('condition', '.')), Path(payload['output']),
                                   image_array=payload.get('rgba'))
        return {'albedo': albedo, 'mra': mra} if 'rgba' in payload else {'albedo': str(albedo), 'mra': str(mra)}

    global HANDLER
    HANDLER = handle


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        print(f'[{STAGE.name}] ' + fmt % args, flush=True)

    def do_GET(self) -> None:
        if self.path.split('?', 1)[0] != '/health':
            send_json(self, 404, {'ok': False, 'error': 'not found'})
            return
        send_json(self, 200 if STAGE.ready else 503, STAGE.health())

    def do_POST(self) -> None:
        import json

        if self.path.split('?', 1)[0] != '/run':
            send_json(self, 404, {'ok': False, 'error': 'not found'})
            return
        if not STAGE.ready or HANDLER is None:
            send_json(self, 503, {'ok': False, 'error': STAGE.error or 'models are still loading'})
            return
        try:
            payload = json.loads(self.rfile.read(int(self.headers.get('Content-Length', '0'))).decode('utf-8'))
        except json.JSONDecodeError as exc:
            send_json(self, 400, {'ok': False, 'error': str(exc)})
            return
        if not STAGE.lock.acquire(blocking=False):
            send_json(self, 503, {'ok': False, 'error': f'{STAGE.name} is busy with another request'})
            return
        try:
            if any(key in payload for key in ('prepared_input', 'rgba', 'mesh_arrays', 'volume_arrays')):
                raise ValueError('array payloads require the private IPC socket')
            send_json(self, 200, {'ok': True, **HANDLER(payload)})
        except Exception as exc:
            traceback.print_exc()
            send_json(self, 500, {'ok': False, 'error': f'{type(exc).__name__}: {exc}'})
        finally:
            STAGE.lock.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('geometry', 'qwen'), required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--host', default=os.environ.get('SUPRA_TEX_WORKER_HOST', '127.0.0.1'))
    args = parser.parse_args()
    STAGE.name = args.stage
    try:
        config = bootstrap()
        (_load_geometry if args.stage == 'geometry' else _load_qwen)(config)
        from supratex.inference_options import load_options
        if load_options().runtime.ipc_arrays:
            from supratex.array_ipc import serve
            serve(os.environ['SUPRA_TEX_IPC_' + args.stage.upper()], HANDLER, STAGE.lock, load_options())
        STAGE.ready = True
    except Exception as exc:
        STAGE.error = f'{type(exc).__name__}: {exc}'
        traceback.print_exc()
        print(f'{args.stage}: startup failed: {STAGE.error}', flush=True)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f'{args.stage} worker | {args.host}:{args.port} | ready={STAGE.ready}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
