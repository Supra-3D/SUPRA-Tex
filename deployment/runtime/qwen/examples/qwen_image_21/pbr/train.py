#!/usr/bin/env python3
"""Train the SUPRA-Tex Qwen-Image-2.1 material adapter (reference implementation).

The frozen DiT gets attention LoRA plus two learned modality embeddings. From a
fixed noise field at t=1000 it predicts the albedo and MRA latents in one step
(``prediction = noise - velocity``), supervised with latent MSE. Inputs come
from ``prepare_cache.py``. Checkpoints load directly with ``infer.py``.

Single GPU: ``python train.py --config cfg.json``.
Multi-GPU: ``torchrun --nproc-per-node N train.py --config cfg.json``.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from safetensors.torch import load_file

from inference_utils import (build_model, checkpoint_component, decode_pair, endpoint_noise,
                             explicit_load, log)

DEFAULTS = dict(
    max_steps=100000, gradient_accumulation_steps=1,
    learning_rate=5e-5, min_lr_ratio=0.1, warmup_steps=50, weight_decay=0.01, max_grad_norm=1.0,
    lora_rank=32, lora_alpha=32, lora_output_projection=False,
    seed=20260930, noise_seed=42, resolution=1024,
    gradient_checkpointing=True, attention_backend='torch',
    save_every=2500, log_every=10, preview_every=2500, resume=None,
)
REQUIRED = ('model_root', 'cache_dir', 'output_dir')


def read_config(path):
    raw = json.loads(Path(path).read_text())
    unknown = set(raw) - set(DEFAULTS) - set(REQUIRED)
    missing = [key for key in REQUIRED if not raw.get(key)]
    if unknown or missing:
        raise ValueError(f'unknown fields {sorted(unknown)}; missing fields {missing}')
    cfg = DEFAULTS | raw
    for key in ('model_root', 'cache_dir', 'output_dir'):
        cfg[key] = os.path.abspath(cfg[key])
    return cfg


def learning_rate(step, cfg):
    """Linear warmup, then cosine decay to ``min_lr_ratio``."""
    if step < cfg['warmup_steps']:
        return cfg['learning_rate'] * (step + 1) / cfg['warmup_steps']
    progress = min(1., (step - cfg['warmup_steps']) / max(1, cfg['max_steps'] - cfg['warmup_steps']))
    return cfg['learning_rate'] * (cfg['min_lr_ratio'] + (1 - cfg['min_lr_ratio']) * .5 * (1 + math.cos(math.pi * progress)))


def load_sample(path, device):
    return load_file(str(path), device=str(device))


def forward(model, batch, cfg, training):
    """One-step endpoint prediction; returns predicted latents and losses."""
    target = batch['target_latents']
    noise = endpoint_noise(target, cfg['noise_seed'])  # the same fixed field used at inference
    velocity = model(
        latents=noise, timestep=torch.full((1,), 1000., device=noise.device),
        prompt_embeds=batch['prompt_embeds'], prompt_embeds_mask=batch['prompt_embeds_mask'],
        edit_image_pad_mask=batch['edit_image_pad_mask'], edit_latents=[batch['rgb']],
        use_gradient_checkpointing=training and cfg['gradient_checkpointing'],
        use_flex_attention=False, kv_cache=None)
    prediction = noise.float() - velocity.float()
    per_map = (prediction - target.float()).square().mean(dim=(0, 2, 3, 4))
    return prediction, dict(loss=per_map.mean(), albedo=per_map[0], mra=per_map[1])


def save_preview(path, vae, prediction, batch):
    """GT albedo | predicted albedo | GT MR | predicted MR, on white."""
    with torch.no_grad():
        decoded = decode_pair(vae, prediction)[0].clamp(0, 1).float().cpu()
    target = batch['target_pixels'][0].float().cpu() / 255.
    alpha = target[0, 3:4]
    panels = []
    for index in range(2):
        for image in (target[index, :3], decoded[index, :3]):
            image = image * alpha + (1 - alpha)
            panels.append((image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
    Image.fromarray(np.concatenate(panels, axis=1)).save(path)


def save_checkpoint(model, optimizer, cfg, step):
    output = Path(cfg['output_dir'])
    path = output / f'checkpoint-{step:07d}.pt'
    trainable = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}
    config = {key: value for key, value in cfg.items() if key != 'resume'}
    torch.save(dict(format='qwen_pbr_endpoint_v1', step=step, config=config, model=trainable,
                    optimizer=optimizer.state_dict()), path.with_suffix('.pt.tmp'))
    os.replace(path.with_suffix('.pt.tmp'), path)
    # infer.py requires this completion record next to a trainer checkpoint.
    path.with_suffix('.complete.json').write_text(json.dumps(
        dict(status='complete', step=step, bytes=path.stat().st_size)) + '\n')
    log(f'saved {path}')


def resume(model, optimizer, path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('format') != 'qwen_pbr_endpoint_v1':
        raise ValueError(f'not a material trainer checkpoint: {path}')
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if trainable.keys() != state['model'].keys():
        raise ValueError('checkpoint adapter keys differ from this configuration')
    with torch.no_grad():
        for name, parameter in trainable.items():
            parameter.copy_(state['model'][name])
    optimizer.load_state_dict(state['optimizer'])
    return state['step']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    cfg = read_config(parser.parse_args().config)
    os.environ['DIFFSYNTH_ATTENTION_IMPLEMENTATION'] = cfg['attention_backend']

    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    if world > 1:
        dist.init_process_group('nccl')
    random.seed(cfg['seed'] + rank)
    torch.manual_seed(cfg['seed'])

    cache = json.loads((Path(cfg['cache_dir']) / 'cache.json').read_text())
    if cache['resolution'] != cfg['resolution']:
        raise ValueError(f'cache resolution {cache["resolution"]} differs from config {cfg["resolution"]}')
    files = [Path(cfg['cache_dir']) / sample['cache_file'] for sample in cache['samples']]
    output = Path(cfg['output_dir'])
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        (output / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')

    raw_model = build_model(cfg, device)  # frozen DiT + LoRA + modality embeddings (float32 trainables)
    parameters = [p for p in raw_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    start = resume(raw_model, optimizer, cfg['resume']) if cfg['resume'] else 0
    model = (torch.nn.parallel.DistributedDataParallel(raw_model, device_ids=[local_rank], broadcast_buffers=False)
             if world > 1 else raw_model)
    vae = None
    if rank == 0 and cfg['preview_every']:
        from diffsynth.models.qwen_image_21_vae import QwenImage21VAE
        vae = explicit_load(QwenImage21VAE, checkpoint_component(Path(cfg['model_root']), 'vae'), device, torch.bfloat16)

    log(f'training on {len(files)} samples, {world} GPU(s), from step {start}')
    model.train()
    accumulation = cfg['gradient_accumulation_steps']
    for step in range(start, cfg['max_steps']):
        for group in optimizer.param_groups:
            group['lr'] = learning_rate(step, cfg)
        optimizer.zero_grad(set_to_none=True)
        totals = dict(loss=0., albedo=0., mra=0.)
        for micro in range(accumulation):
            # Each rank draws its own sample; global batch = world x accumulation.
            batch = load_sample(random.choice(files), device)
            sync = model.no_sync() if world > 1 and micro < accumulation - 1 else contextlib.nullcontext()
            with sync:
                prediction, losses = forward(model, batch, cfg, training=True)
                (losses['loss'] / accumulation).backward()
            for key in totals:
                totals[key] += float(losses[key]) / accumulation
        norm = torch.nn.utils.clip_grad_norm_(parameters, cfg['max_grad_norm'])
        optimizer.step()
        done = step + 1
        if rank == 0 and (done % cfg['log_every'] == 0 or done == start + 1):
            row = dict(step=done, lr=learning_rate(step, cfg), grad_norm=float(norm), **totals)
            with (output / 'metrics.jsonl').open('a') as handle:
                handle.write(json.dumps(row) + '\n')
            log(' '.join(f'{key}={value:.4g}' if isinstance(value, float) else f'{key}={value}' for key, value in row.items()))
        if rank == 0 and vae is not None and (done % cfg['preview_every'] == 0 or done == cfg['max_steps']):
            (output / 'previews').mkdir(exist_ok=True)
            save_preview(output / 'previews' / f'{done:07d}.png', vae, prediction.detach(), batch)
        if rank == 0 and (done % cfg['save_every'] == 0 or done == cfg['max_steps']):
            save_checkpoint(raw_model, optimizer, cfg, done)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
