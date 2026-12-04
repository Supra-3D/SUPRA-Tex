#!/usr/bin/env python3
"""Download the pinned Sprint3D sparse-structure student used by `optimization: sprint`.

The student is a LoRA on Pixal3D's sparse-structure flow model, distilled to 4 sampling steps.
It is released by AlayaLab under CC BY-NC 4.0 (non-commercial use only).
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from supratex.asset_paths import asset_root  # noqa: E402

REPO_ID = 'AlayaLab/sprint3d'
REVISION = '6c3864784f21a5da225ea2a78563f66f676228c5'
FILES = {
    'students.json': '310db80728d8f0ff5c95ae73ce43bb3c544a0560d7812ba339e099683cd311e5',
    'structure_student.safetensors': 'a938130271c96eaaf67643bb428aa2aa8e53033b09608ea3eedc5531d9b97396',
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', type=Path, default=asset_root() / 'models/sprint3d_ss',
                        help='destination (default: %(default)s)')
    args = parser.parse_args()
    for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        os.environ.pop(key, None)
    from huggingface_hub import hf_hub_download

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = args.output_dir / name
        if not (path.is_file() and sha256(path) == expected):
            path = Path(hf_hub_download(repo_id=REPO_ID, revision=REVISION, filename=name,
                                        local_dir=str(args.output_dir)))
        if sha256(path) != expected:
            raise SystemExit(f'SHA256 mismatch for {path}')
        print(f'ok  {path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
