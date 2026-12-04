#!/usr/bin/env python3
"""Inspect a SUPRA-Tex input; optionally normalize near-opaque RGBA alpha.

Requires Pillow. Inspection does not modify the image. Normalization is explicit,
uses a new PNG, preserves all RGB bytes and alpha below 250, and is not masking.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def image_stats(image: Image.Image) -> dict:
    result = {'mode': image.mode, 'size': list(image.size)}
    if image.mode != 'RGBA':
        return {**result, 'foreground_route': 'foreground_model_required',
                'alpha_note': 'Only genuine RGBA foreground alpha is reused by the pipeline.'}
    hist = image.getchannel('A').histogram()
    foreground = sum(hist[205:])
    trusted = sum(hist[254:])
    has_alpha = hist[255] < image.width * image.height and sum(hist[1:]) > 0
    result.update(foreground_route='input_alpha' if has_alpha else 'foreground_model_required',
                  non_opaque_rgba=has_alpha, transparent_pixels=hist[0],
                  crop_foreground_alpha_gt_204=foreground, trusted_alpha_ge_254=trusted,
                  trusted_fraction_of_crop_foreground=trusted / foreground if foreground else 0,
                  near_opaque_alpha_250_to_253=sum(hist[250:254]),
                  crop_foreground_present=foreground > 0)
    if not foreground:
        result['attention'] = 'No foreground above the crop threshold; this is not a usable input-alpha mask.'
    elif has_alpha and trusted / foreground < 0.85:
        result['attention'] = 'Limited trusted interior. Inspect intended opacity; this statistic is not a model acceptance gate.'
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--report', type=Path, help='New JSON file; otherwise print the report only')
    parser.add_argument('--normalize-near-opaque', action='store_true')
    parser.add_argument('--output', type=Path, help='New PNG, required only for explicit normalization')
    args = parser.parse_args()
    if args.normalize_near_opaque != (args.output is not None):
        parser.error('--normalize-near-opaque and --output must be supplied together')
    source = args.input.expanduser().resolve()
    output = args.output.expanduser().resolve() if args.output else None
    report_path = args.report.expanduser().resolve() if args.report else None
    if output and output.suffix.lower() != '.png':
        parser.error('Normalized output must be a new .png file')
    if (report_path is not None and report_path in (source, output)) or output == source:
        parser.error('Input, output, and report must be different files')
    for destination in (output, report_path):
        if destination and (destination.exists() or destination.is_symlink()):
            raise FileExistsError(f'Refusing to overwrite: {destination}')
    source_hash = digest(source)
    with Image.open(source) as original:
        original.load()
        result = {'source': str(source), 'source_sha256': source_hash,
                  'before': image_stats(original), 'image_modified': False,
                  'semantic_foreground_quality': 'requires_visual_inspection'}
        if output:
            if original.mode != 'RGBA':
                raise ValueError('Near-opaque normalization requires genuine RGBA; it does not segment RGB images')
            if original.getchannel('A').getextrema() in ((0, 0), (255, 255)):
                raise ValueError('Empty or fully opaque alpha cannot be fixed by near-opaque normalization')
            normalized = original.copy()
            normalized.putalpha(original.getchannel('A').point([255 if a >= 250 else a for a in range(256)]))
            output.parent.mkdir(parents=True, exist_ok=True)
            options = {'icc_profile': original.info['icc_profile']} if original.info.get('icc_profile') else {}
            with output.open('xb') as stream:
                normalized.save(stream, format='PNG', **options)
            with Image.open(output) as saved:
                rgb_equal = original.convert('RGB').tobytes() == saved.convert('RGB').tobytes()
                old_alpha, new_alpha = original.getchannel('A').tobytes(), saved.getchannel('A').tobytes()
                policy_equal = all(b == (255 if a >= 250 else a) for a, b in zip(old_alpha, new_alpha))
                masks_equal = all((a > 204) == (b > 204) and (a >= 128) == (b >= 128)
                                  for a, b in zip(old_alpha, new_alpha))
                if not (rgb_equal and policy_equal and masks_equal):
                    raise RuntimeError('Saved output does not preserve the normalization contract')
                result.update(output=str(output), output_sha256=digest(output), after=image_stats(saved),
                              image_modified=True, rgb_bytes_identical=rgb_equal,
                              crop_and_foreground_masks_identical=masks_equal,
                              policy='alpha>=250 becomes255; lower alpha and all RGB remain unchanged',
                              changed_alpha_pixels=sum(a != b for a, b in zip(old_alpha, new_alpha)))
    if digest(source) != source_hash:
        raise RuntimeError('The source image changed during inspection')
    result['source_preserved'] = True
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2)
            stream.write('\n')
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error))
