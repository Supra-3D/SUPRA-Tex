"""Locations of the optional speed-up assets (voxelizer binaries, Sprint SS student).

They live under the repository root by default; set ``SUPRA_TEX_ASSET_ROOT`` to use
another directory with the same layout (``deployment/...`` and ``models/sprint3d_ss``).
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def asset_root() -> Path:
    return Path(os.environ.get('SUPRA_TEX_ASSET_ROOT') or REPO_ROOT)
