"""Opt-in floater filter on the final 64-cube sparse-structure decode (Pixal3D native geometry).

Standalone copy of ``sparse_floater_filter`` / ``resolve_sparse_floater_policy`` from SupraTex dev
``supratex/frontend/geometry_runner.py`` (commit 6abee8f), for checkouts that cannot take the git patch.
Select a policy with ``SUPRATEX_SPARSE_FLOATER_POLICY`` = off | tiny | position | position_or_tiny.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

SPARSE_FLOATER_POLICY_ENVIRONMENT = "SUPRATEX_SPARSE_FLOATER_POLICY"
SPARSE_FLOATER_POLICIES = ("off", "tiny", "position", "position_or_tiny")
CAMERA_AWARE_FLOATER_POLICIES = ("position", "position_or_tiny")


def resolve_sparse_floater_policy(policy: str | None = None) -> str:
    if policy is None:
        policy = os.environ.get(SPARSE_FLOATER_POLICY_ENVIRONMENT, "off")
    if not isinstance(policy, str) or policy not in SPARSE_FLOATER_POLICIES:
        raise ValueError("sparse_floater_policy must be one of: off, tiny, position, position_or_tiny")
    return policy


def load_foreground_alpha(input_dir: Path, policy: str):
    """Source alpha of ``condition_rgba.png`` for the camera-aware policies, else ``None``."""
    if policy not in CAMERA_AWARE_FLOATER_POLICIES:
        return None
    import numpy as np
    from PIL import Image

    with Image.open(Path(input_dir) / "condition_rgba.png") as rgba:
        return np.asarray(rgba.convert("RGBA"))[..., 3].copy()


@contextmanager
def sparse_floater_filter(decoder, policy: str, receipt: dict, *, camera: dict | None = None, alpha=None):
    """Filter only the final sparse-structure decoder call for this inference.

    ``tiny`` removes small compact components (size only). ``position`` removes small components
    (<= 5% of main) that lie behind the main body along source rays or are visible on image
    background; it needs the final generation ``camera`` and the source foreground ``alpha``.
    ``position_or_tiny`` removes a component when either rule fires (same camera/alpha needs).
    """
    policy = resolve_sparse_floater_policy(policy)
    report = {"policy": policy, "applied": False, "threshold": 0.0,
              "connectivity": 26, "max_fraction": 0.05 if policy in CAMERA_AWARE_FLOATER_POLICIES else 0.01,
              "max_extent": None if policy in CAMERA_AWARE_FLOATER_POLICIES else 0.15,
              "tiny_fraction": 0.01 if policy in ("tiny", "position_or_tiny") else None,
              "tiny_extent": 0.15 if policy in ("tiny", "position_or_tiny") else None,
              "batches": [], "removed_component_count": 0, "removed_voxel_count": 0}
    receipt["sparse_floater_filter"] = report
    if policy == "off":
        yield
        return
    if decoder is None:
        raise RuntimeError("sparse floater filter requires the sparse_structure_decoder")
    if policy in CAMERA_AWARE_FLOATER_POLICIES and (camera is None or alpha is None):
        raise ValueError(f"{policy} sparse floater policy requires the generation camera and source alpha")

    import torch
    from supratex.frontend.occupancy_cleanup import filter_occupancy

    def filter_output(_module, _inputs, output):
        if not isinstance(output, torch.Tensor) or output.ndim != 5 or output.shape[1] != 1:
            raise RuntimeError("sparse floater filter requires decoder logits shaped [B, 1, D, H, W]")
        if tuple(output.shape[2:]) != (64, 64, 64):
            raise RuntimeError("sparse floater filter requires 64-cube decoder logits")
        removed_masks = []
        for batch_index in range(output.shape[0]):
            logits = output[batch_index, 0]
            if policy in CAMERA_AWARE_FLOATER_POLICIES:
                from supratex.frontend.occupancy_position import filter_occupancy_position
                keep, batch_report = filter_occupancy_position(
                    logits.detach().float().cpu().numpy(), alpha=alpha,
                    tiny_fraction=.01 if policy == "position_or_tiny" else None, tiny_extent=.15,
                    **{key: float(camera[key]) for key in ("camera_angle_x", "distance", "mesh_scale")})
            else:
                keep, batch_report = filter_occupancy(logits.detach().float().cpu().numpy(), threshold=0.0,
                                                      max_fraction=.01, max_extent=.15, connectivity=26)
            occupied = logits.detach().gt(0).cpu().numpy()
            removed = occupied & ~keep
            batch_report.update(batch_index=batch_index, occupied_count_before=int(occupied.sum()),
                                occupied_count_after=int(keep.sum()), removed_voxel_count=int(removed.sum()))
            report["batches"].append(batch_report)
            report["removed_component_count"] += batch_report["removed_component_count"]
            report["removed_voxel_count"] += int(removed.sum())
            removed_masks.append(removed)
        report["applied"] = True
        if not any(mask.any() for mask in removed_masks):
            return output
        filtered = output.clone()
        for batch_index, removed in enumerate(removed_masks):
            if removed.any():
                filtered[batch_index, 0][torch.from_numpy(removed).to(device=output.device)] = -1
        return filtered

    handle = decoder.register_forward_hook(filter_output)
    try:
        yield
    finally:
        handle.remove()


__all__ = ["CAMERA_AWARE_FLOATER_POLICIES", "SPARSE_FLOATER_POLICIES", "load_foreground_alpha",
           "resolve_sparse_floater_policy", "sparse_floater_filter"]
