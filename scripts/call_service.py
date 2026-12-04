#!/usr/bin/env python3
"""Send one image to a running `serve.py` service and print its JSON receipt.

`--save-dir` is a directory on the machine running the service; the GLB is written
there as `mesh.glb`, with `timing.json` and `api_receipt.json` beside it.
"""
import argparse
import base64
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

PROFILES = ('256', '512', '1024', '256_faces500k', '512_faces500k', '1024_faces500k',
            'g256_m1024', 'g512_m1024', 'g256_m1024_faces500k', 'g512_m1024_faces500k')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--save-dir', type=Path, required=True, help='output directory on the service machine')
    parser.add_argument('--profile', choices=PROFILES, help="omit to use the service's default profile")
    parser.add_argument('--url', default='http://127.0.0.1:21100', help='service base URL (default: %(default)s)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--completion-steps', type=int, help="material completion steps, 1-50 (default: the profile's)")
    parser.add_argument('--optimize-geometry', action=argparse.BooleanOptionalAction, default=None,
                        help='sparse floater filter before shape sampling (service default: on)')
    parser.add_argument('--timeout', type=int, default=1200)
    args = parser.parse_args(argv)
    if args.completion_steps is not None and not 1 <= args.completion_steps <= 50:
        parser.error('--completion-steps must be in [1, 50]')

    payload = dict(image_base64=base64.b64encode(args.image.read_bytes()).decode(),
                   save_dir=str(args.save_dir.expanduser().resolve()), seed=args.seed)
    if args.profile is not None:
        payload['profile'] = args.profile
    if args.completion_steps is not None:
        payload['completion_steps'] = args.completion_steps
    if args.optimize_geometry is not None:
        payload['optimize_geometry'] = args.optimize_geometry
    request = urllib.request.Request(args.url.rstrip('/') + '/generate', data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        print(exc.read().decode('utf-8', errors='replace'), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
