"""Conservative geometric filtering for pre-pool voxel occupancy.

This module deliberately knows nothing about cameras, render evidence, or
semantic classes. A removed component is only a *geometric candidate* under
the configured size and extent rules; the report must not be read as semantic
proof that it is an artifact.
"""
from __future__ import annotations

from collections import deque
from itertools import product
from math import sqrt
from typing import Any

import numpy as np


def _neighbor_offsets(connectivity: int) -> tuple[tuple[int, int, int], ...]:
    """Return the local offsets for one of the standard 3-D connectivities."""
    if connectivity not in (6, 18, 26):
        raise ValueError("connectivity must be one of 6, 18, or 26")
    max_changed_axes = {6: 1, 18: 2, 26: 3}[connectivity]
    return tuple(
        offset
        for offset in product((-1, 0, 1), repeat=3)
        if offset != (0, 0, 0) and sum(axis != 0 for axis in offset) <= max_changed_axes
    )


def _occupancy_from_input(logits: np.ndarray, threshold: float) -> np.ndarray:
    values = np.asarray(logits)
    if values.ndim != 3:
        raise ValueError("logits must be a [D, H, W] ndarray")
    if values.dtype == np.bool_:
        return values.copy()
    if not np.issubdtype(values.dtype, np.number):
        raise TypeError("logits must be boolean or numeric")
    if not np.isfinite(values).all():
        raise ValueError("logits must contain only finite values")
    return values > threshold


def _components(
    occupancy: np.ndarray, offsets: tuple[tuple[int, int, int], ...]
) -> list[np.ndarray]:
    """Label occupied cells using a compact breadth-first 3-D traversal."""
    visited = np.zeros(occupancy.shape, dtype=bool)
    depth, height, width = occupancy.shape
    components: list[np.ndarray] = []
    for start in np.argwhere(occupancy):
        origin = tuple(int(item) for item in start)
        if visited[origin]:
            continue
        visited[origin] = True
        queue = deque([origin])
        cells: list[tuple[int, int, int]] = []
        while queue:
            cell = queue.popleft()
            cells.append(cell)
            for dz, dy, dx in offsets:
                neighbor = (cell[0] + dz, cell[1] + dy, cell[2] + dx)
                if (
                    0 <= neighbor[0] < depth
                    and 0 <= neighbor[1] < height
                    and 0 <= neighbor[2] < width
                    and occupancy[neighbor]
                    and not visited[neighbor]
                ):
                    visited[neighbor] = True
                    queue.append(neighbor)
        components.append(np.asarray(cells, dtype=np.intp))
    return components


def filter_occupancy(
    logits: np.ndarray,
    threshold: float = 0.0,
    *,
    max_fraction: float = 0.01,
    max_extent: float = 0.15,
    connectivity: int = 26,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return occupancy with only tiny, compact disconnected candidates removed.

    Numeric ``logits`` are thresholded with ``> threshold``; boolean input is
    used directly. The largest connected component is always preserved. A
    non-main component is removed only when both its cell-count ratio to the
    main component is at most ``max_fraction`` and its cell-extent bounding-box
    diagonal ratio is at most ``max_extent``. Bounds are half-open cell
    extents, so a voxel at index ``i`` occupies ``[i, i + 1)``.
    """
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    if not np.isfinite(max_fraction) or max_fraction < 0:
        raise ValueError("max_fraction must be finite and non-negative")
    if not np.isfinite(max_extent) or max_extent < 0:
        raise ValueError("max_extent must be finite and non-negative")

    occupancy = _occupancy_from_input(logits, threshold)
    components = _components(occupancy, _neighbor_offsets(connectivity))
    filtered = occupancy.copy()
    report: dict[str, Any] = {
        "criterion": "geometric_candidate_only_not_semantic_proof",
        "input_kind": "occupancy" if np.asarray(logits).dtype == np.bool_ else "logits",
        "threshold": float(threshold),
        "connectivity": int(connectivity),
        "max_fraction": float(max_fraction),
        "max_extent": float(max_extent),
        "occupied_count": int(occupancy.sum()),
        "main_component_index": None,
        "components": [],
        "removed_component_count": 0,
        "removed_voxel_count": 0,
    }
    if not components:
        return filtered, report

    main_index = max(range(len(components)), key=lambda index: len(components[index]))
    main_cells = components[main_index]
    main_min = main_cells.min(axis=0)
    main_max = main_cells.max(axis=0) + 1
    main_diagonal = sqrt(float(np.square(main_max - main_min).sum()))
    report["main_component_index"] = main_index

    for index, cells in enumerate(components):
        lower = cells.min(axis=0)
        upper = cells.max(axis=0) + 1
        diagonal = sqrt(float(np.square(upper - lower).sum()))
        count = len(cells)
        fraction = count / len(main_cells)
        extent = diagonal / main_diagonal if main_diagonal else 0.0
        geometric_candidate = (
            index != main_index
            and fraction <= max_fraction
            and extent <= max_extent
        )
        if geometric_candidate:
            filtered[tuple(cells.T)] = False
            report["removed_component_count"] += 1
            report["removed_voxel_count"] += count
        report["components"].append(
            {
                "index": index,
                "count": int(count),
                "bounds": {
                    "min": [int(value) for value in lower],
                    "max_exclusive": [int(value) for value in upper],
                },
                "bbox_diagonal": float(diagonal),
                "fraction_of_main": float(fraction),
                "extent_of_main": float(extent),
                "is_main": index == main_index,
                "geometric_candidate": bool(geometric_candidate),
                "removed": bool(geometric_candidate),
            }
        )
    return filtered, report


__all__ = ["filter_occupancy"]
