"""Camera-aware floater candidates for pre-pool voxel occupancy (the "position" policy).

A disconnected component is a candidate when it is small relative to the main
component AND its position contradicts the source view: either it lies behind
the main body's back surface along source-camera rays, or it is visible from
the source camera but projects onto image background. With ``tiny_fraction``
set (policy ``position_or_tiny``), the size-and-extent ``tiny`` rule of
``occupancy_cleanup.filter_occupancy`` is also applied, and a component is
removed when either rule fires. The report is a geometric/visual-hull candidate list, not a
semantic label: a real, separate object that sits behind the main body looks
the same from one view, which is why the size cap exists.

Coordinate contract (Pixal3D sparse-structure decoder, 64-cell grid):
logit axes (i0, i1, i2) = (x, y, z); +y up; +z toward the camera; cell ``i``
spans ``[(i/64 - .5)/mesh_scale, ((i+1)/64 - .5)/mesh_scale)``; the eye is at
``(0, 0, distance)``; ``u = W*(.5 + f*x/(d - z))``, ``v = H*(.5 - f*y/(d - z))``
with ``f = .5/tan(camera_angle_x/2)``.

Reference: outputs/floater_stable_20261117 (W6 design, W7 held-out, W9 frozen R7).
"""
from __future__ import annotations

from math import sqrt, tan
from typing import Any

import numpy as np

from supratex.frontend.occupancy_cleanup import _components, _neighbor_offsets, _occupancy_from_input

GRID = 64
RASTER = 768  # source-view raster used for the alpha test
_CORNERS = np.stack(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij"), -1).reshape(8, 3)
_FACES = np.asarray([[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]])


def _diagonal(cells: np.ndarray) -> float:
    """Half-open cell-extent bounding-box diagonal (same definition as ``filter_occupancy``)."""
    return sqrt(float(np.square(cells.max(axis=0) + 1 - cells.min(axis=0)).sum()))


def _alpha_masks(alpha: np.ndarray, focal: float, distance: float, mesh_scale: float) -> np.ndarray:
    """Foreground (bilinear-resized alpha > .5) dilated by one projected cell, at RASTER x RASTER."""
    from PIL import Image

    a = np.asarray(alpha)
    if a.ndim != 2:
        raise ValueError("alpha must be a [H, W] array")
    if a.dtype != np.uint8:
        a = np.clip(np.asarray(a, dtype=np.float64) * (255.0 if a.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    resized = np.asarray(Image.fromarray(a).resize((RASTER, RASTER), Image.Resampling.BILINEAR)).astype(np.float32) / 255.0
    fg = resized > .5
    radius = max(1, int(round(RASTER * focal * (1.0 / GRID / mesh_scale) / distance)))
    dilated = fg.copy()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy > radius * radius or (dx == 0 and dy == 0):
                continue
            ys, yd = (slice(0, RASTER - dy), slice(dy, RASTER)) if dy >= 0 else (slice(-dy, RASTER), slice(0, RASTER + dy))
            xs, xd = (slice(0, RASTER - dx), slice(dx, RASTER)) if dx >= 0 else (slice(-dx, RASTER), slice(0, RASTER + dx))
            dilated[yd, xd] |= fg[ys, xs]
    return dilated


def _raster_cells(cells: np.ndarray, focal: float, distance: float, mesh_scale: float, chunk: int = 4096) -> np.ndarray:
    """Union of projected full-cell boxes, tested at pixel centres (RASTER x RASTER bool)."""
    res = RASTER
    mask = np.zeros(res * res, bool)
    idx = np.asarray(cells, dtype=np.float64)
    if len(idx) == 0:
        return mask.reshape(res, res)
    lo = (idx / GRID - .5) / mesh_scale
    hi = ((idx + 1.) / GRID - .5) / mesh_scale
    corners = np.where(_CORNERS[None] == 0, lo[:, None, :], hi[:, None, :])
    depth = distance - corners[..., 2]
    u = res * (.5 + focal * corners[..., 0] / depth)
    v = res * (.5 - focal * corners[..., 1] / depth)
    c0 = np.floor(u.min(1) - .5).astype(int)
    r0 = np.floor(v.min(1) - .5).astype(int)
    width = int(max((np.ceil(u.max(1) - .5) - c0).max(), (np.ceil(v.max(1) - .5) - r0).max())) + 2
    off = np.arange(width)
    for s in range(0, len(idx), chunk):
        sl = slice(s, s + chunk)
        n = len(idx[sl])
        cols = c0[sl, None] + off[None]
        rows = r0[sl, None] + off[None]
        px = (cols + .5)[:, None, :].repeat(width, 1)
        py = (rows + .5)[:, :, None].repeat(width, 2)
        inside = np.zeros((n, width, width), bool)
        for face in _FACES:
            fu, fv = u[sl][:, face], v[sl][:, face]
            crosses = []
            for k in range(4):
                a, b = k, (k + 1) % 4
                ex = (fu[:, b] - fu[:, a])[:, None, None]
                ey = (fv[:, b] - fv[:, a])[:, None, None]
                crosses.append(ex * (py - fv[:, a, None, None]) - ey * (px - fu[:, a, None, None]))
            crosses = np.stack(crosses, 0)
            inside |= (crosses >= 0).all(0) | (crosses <= 0).all(0)
        valid = inside & (rows[:, :, None] >= 0) & (rows[:, :, None] < res) & (cols[:, None, :] >= 0) & (cols[:, None, :] < res)
        ni, ri, ci = np.nonzero(valid)
        mask[rows[ni, ri] * res + cols[ni, ci]] = True
    return mask.reshape(res, res)


def _ray_fractions(main: np.ndarray, cells: np.ndarray, distance: float, mesh_scale: float,
                   chunk: int = 512) -> tuple[float, float]:
    """(beyond_back, free_front) fractions of ``cells`` along camera->cell-centre rays (quarter-cell steps)."""
    eye = np.array([0., 0., distance])
    step = 0.25 / GRID / mesh_scale
    margin = 0.75 / GRID / mesh_scale
    beyond = free = 0
    for s in range(0, len(cells), chunk):
        p = ((np.asarray(cells[s:s + chunk], dtype=np.float64) + .5) / GRID - .5) / mesh_scale
        direction = p - eye
        length = np.linalg.norm(direction, axis=1)
        direction /= length[:, None]
        n_steps = np.ceil((length + 1.2) / step).astype(int)
        ts = np.arange(n_steps.max()) * step
        valid_t = np.arange(n_steps.max())[None] < n_steps[:, None]
        pts = eye[None, None] + ts[None, :, None] * direction[:, None, :]
        index = np.floor((pts * mesh_scale + .5) * GRID).astype(int)
        inside = valid_t & np.all((index >= 0) & (index < GRID), axis=2)
        hit = np.zeros(inside.shape, bool)
        hit[inside] = main[index[inside][:, 0], index[inside][:, 1], index[inside][:, 2]]
        front = (hit & (ts[None] < (length - margin)[:, None])).any(1)
        behind = (hit & (ts[None] > (length + margin)[:, None])).any(1)
        beyond += int((front & ~behind).sum())
        free += int((~front).sum())
    return beyond / len(cells), free / len(cells)


def filter_occupancy_position(
    logits: np.ndarray,
    *,
    camera_angle_x: float,
    distance: float,
    mesh_scale: float,
    alpha: np.ndarray,
    threshold: float = 0.0,
    max_fraction: float = 0.05,
    min_behind: float = 0.5,
    min_visible: float = 0.5,
    min_outside: float = 0.5,
    tiny_fraction: float | None = None,
    tiny_extent: float = 0.15,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return occupancy with position-contradicting small components removed (26-connectivity).

    ``alpha`` is the source foreground alpha ([H, W], uint8 0-255 or float 0-1) of the
    conditioning image the decoder was conditioned on. Removal requires
    ``count/main <= max_fraction`` and (``behind >= min_behind`` or
    (``visible >= min_visible`` and ``outside >= min_outside``)). An island whose
    footprint falls fully outside the image counts as ``outside = 1``. When ``tiny_fraction``
    is given, a component with ``count/main <= tiny_fraction`` and cell-extent bbox diagonal
    ``<= tiny_extent`` of the main component's is also removed (``reason = "tiny"``), exactly
    as ``occupancy_cleanup.filter_occupancy`` decides it.
    """
    for name, value in (("camera_angle_x", camera_angle_x), ("distance", distance), ("mesh_scale", mesh_scale)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not 0 < camera_angle_x < np.pi:
        raise ValueError("camera_angle_x must be between zero and pi")
    if tiny_fraction is not None and not (np.isfinite(tiny_fraction) and tiny_fraction >= 0
                                          and np.isfinite(tiny_extent) and tiny_extent >= 0):
        raise ValueError("tiny_fraction and tiny_extent must be finite and non-negative")
    occupancy = _occupancy_from_input(logits, threshold)
    if occupancy.shape != (GRID, GRID, GRID):
        raise ValueError("position policy requires 64-cube occupancy")
    components = _components(occupancy, _neighbor_offsets(26))
    filtered = occupancy.copy()
    report: dict[str, Any] = {
        "criterion": "position_candidate_not_semantic_proof",
        "policy": "position" if tiny_fraction is None else "position_or_tiny",
        "threshold": float(threshold), "connectivity": 26, "max_fraction": float(max_fraction),
        "min_behind": float(min_behind), "min_visible": float(min_visible), "min_outside": float(min_outside),
        "tiny_fraction": None if tiny_fraction is None else float(tiny_fraction),
        "tiny_extent": None if tiny_fraction is None else float(tiny_extent),
        "camera": {"camera_angle_x": float(camera_angle_x), "distance": float(distance), "mesh_scale": float(mesh_scale)},
        "occupied_count": int(occupancy.sum()), "main_component_index": None, "components": [],
        "removed_component_count": 0, "removed_voxel_count": 0,
    }
    if len(components) <= 1:
        if components:
            report["main_component_index"] = 0
        return filtered, report
    main_index = max(range(len(components)), key=lambda index: len(components[index]))
    report["main_component_index"] = main_index
    main = np.zeros_like(occupancy)
    main[tuple(components[main_index].T)] = True
    n_main = len(components[main_index])
    main_diagonal = _diagonal(components[main_index])
    focal = .5 / tan(camera_angle_x / 2.)
    dilated = None
    for index, cells in enumerate(components):
        if index == main_index:
            continue
        fraction = len(cells) / n_main
        entry: dict[str, Any] = {"index": index, "count": int(len(cells)), "fraction_of_main": float(fraction),
                                 "behind": None, "visible": None, "outside": None, "removed": False, "reason": None}
        if tiny_fraction is not None:
            extent = _diagonal(cells) / main_diagonal if main_diagonal else 0.0
            entry["extent_of_main"] = float(extent)
            if fraction <= tiny_fraction and extent <= tiny_extent:
                entry["reason"] = "tiny"
        if entry["reason"] is None and fraction <= max_fraction:
            behind, visible = _ray_fractions(main, cells, distance, mesh_scale)
            entry.update(behind=float(behind), visible=float(visible))
            remove = behind >= min_behind
            if remove:
                entry["reason"] = "behind"
            if not remove and visible >= min_visible:
                if dilated is None:
                    dilated = _alpha_masks(alpha, focal, distance, mesh_scale)
                footprint = _raster_cells(cells, focal, distance, mesh_scale)
                outside = float((footprint & ~dilated).sum() / footprint.sum()) if footprint.any() else 1.0
                entry["outside"] = outside
                remove = outside >= min_outside
                if remove:
                    entry["reason"] = "background"
        if entry["reason"] is not None:
            filtered[tuple(cells.T)] = False
            entry["removed"] = True
            report["removed_component_count"] += 1
            report["removed_voxel_count"] += int(len(cells))
        report["components"].append(entry)
    return filtered, report


__all__ = ["filter_occupancy_position"]
