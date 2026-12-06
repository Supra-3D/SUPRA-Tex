#!/usr/bin/env python3
"""Encode RGB/albedo/MRA training triplets into frozen Qwen-Image-2.1 features.

Reference implementation of the data side of material training. Each sample is
placed on a transparent square canvas, exactly as at inference, then encoded
once with the frozen VAE and VL text encoder. Training reads only these caches.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from safetensors.torch import save_file

from inference_utils import PROMPT, checkpoint_component, explicit_load, log


def square_canvas(images, resolution):
    """Fit and center an aligned set of RGBA images; never crop or composite."""
    width, height = images['rgb'].size
    scale = min(1., resolution / max(width, height))
    content = (max(1, round(width * scale)), max(1, round(height * scale)))
    aligned = tuple(math.ceil(value / 32) * 32 for value in content)
    offset = tuple((aligned[i] - content[i]) // 2 + (resolution - aligned[i]) // 2 for i in range(2))
    result = {}
    for key, image in images.items():
        if image.size != (width, height):
            raise ValueError(f'{key} size {image.size} differs from rgb {(width, height)}')
        image = image.resize(content, Image.Resampling.LANCZOS) if image.size != content else image
        canvas = Image.new('RGBA', (resolution, resolution), (0, 0, 0, 0))
        canvas.paste(image, offset)
        result[key] = canvas
    return result


def load_sample(record, root, resolution):
    images = {}
    for key in ('rgb', 'albedo', 'mra'):
        path = Path(record[key])
        with Image.open(path if path.is_absolute() else root / path) as image:
            images[key] = image.convert('RGBA')
    images = square_canvas(images, resolution)
    # Coverage comes from the input image. MRA blue is a constant-one placeholder,
    # matching the released model's output contract.
    coverage = np.array(images['rgb'])[:, :, 3]
    for key in ('albedo', 'mra'):
        array = np.array(images[key])
        array[:, :, 3] = coverage
        if key == 'mra':
            array[:, :, 2] = 255
        images[key] = Image.fromarray(array, 'RGBA')
    return images


def image_tensor(image, device):
    array = torch.from_numpy(np.array(image, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0)
    return (array / 127.5 - 1).to(device=device, dtype=torch.bfloat16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True,
                        help='JSON list of {"id", "rgb", "albedo", "mra"}; relative paths are read from its folder')
    parser.add_argument('--model-root', type=Path, required=True, help='Local Qwen-Image-2.1 directory')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--resolution', type=int, default=1024)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.resolution % 32:
        parser.error('--resolution must be divisible by 32')
    records = json.loads(args.manifest.read_text())
    if not isinstance(records, list) or not records:
        raise ValueError('manifest must be a nonempty JSON list')
    if len({str(record['id']) for record in records}) != len(records):
        raise ValueError('manifest ids must be unique')
    args.output_dir.mkdir(parents=True, exist_ok=False)

    from transformers import AutoProcessor
    from diffsynth.models.qwen_image_21_vae import QwenImage21VAE
    from diffsynth.models.qwen_image_21_text_encoder import QwenImage21TextEncoder
    from diffsynth.pipelines.qwen_image_21 import (
        QwenImage21Pipeline, QwenImage21Unit_EditImageEmbedder, QwenImage21Unit_PromptEmbedder)
    from diffsynth.utils.state_dict_converters.qwen_image_21_text_encoder import (
        QwenImage21TextEncoderStateDictConverter)

    device = torch.device(args.device)
    pipe = QwenImage21Pipeline(device=device, torch_dtype=torch.bfloat16)
    pipe.processor = AutoProcessor.from_pretrained(str(args.model_root / 'processor'), local_files_only=True)
    pipe.processor.image_processor.size = {'shortest_edge': args.resolution ** 2, 'longest_edge': args.resolution ** 2}
    pipe.vae = explicit_load(QwenImage21VAE, checkpoint_component(args.model_root, 'vae'), device, torch.bfloat16)
    pipe.text_encoder = explicit_load(QwenImage21TextEncoder, checkpoint_component(args.model_root, 'text_encoder'),
                                      device, torch.bfloat16, QwenImage21TextEncoderStateDictConverter)
    edit_unit, prompt_unit = QwenImage21Unit_EditImageEmbedder(), QwenImage21Unit_PromptEmbedder()

    entries = []
    with torch.inference_mode():
        for index, record in enumerate(records):
            images = load_sample(record, args.manifest.parent, args.resolution)
            edited = edit_unit.process(pipe, edit_image=[images['rgb']], height=args.resolution,
                                       width=args.resolution, tiled=False, tile_size=256, tile_stride=192)
            conditions = prompt_unit.process(pipe, prompt=PROMPT, edit_image=edited['edit_image'])
            targets = [pipe.vae.encode(image_tensor(images[key], device), tiled=False) for key in ('albedo', 'mra')]
            prompt = conditions['prompt_embeds']
            mask = conditions.get('prompt_embeds_mask')
            tensors = {
                'rgb': edited['edit_latents'][0],                       # [1, 64, h, w]
                'target_latents': torch.stack(targets, dim=1),         # [1, 2, 64, h, w]: albedo, MRA
                'target_pixels': torch.stack([torch.from_numpy(np.array(images[key])).permute(2, 0, 1)
                                              for key in ('albedo', 'mra')]).unsqueeze(0),  # uint8 [1, 2, 4, H, W]
                'prompt_embeds': prompt,
                'prompt_embeds_mask': (torch.ones(prompt.shape[:2], dtype=torch.bool, device=device)
                                       if mask is None else mask.bool()),
                'edit_image_pad_mask': conditions['edit_image_pad_mask'].bool(),
            }
            path = args.output_dir / f'{index:07d}.safetensors'
            save_file({key: value.detach().cpu().contiguous() for key, value in tensors.items()}, str(path))
            entries.append(dict(id=str(record['id']), cache_file=path.name))
            log(f'encoded {index + 1}/{len(records)} {record["id"]}')

    (args.output_dir / 'cache.json').write_text(json.dumps(dict(
        resolution=args.resolution, model_root=str(args.model_root.absolute()), prompt=PROMPT, samples=entries),
        indent=2) + '\n')
    log(f'wrote {args.output_dir / "cache.json"}')


if __name__ == '__main__':
    main()
