# Ordered CPU O-Voxel

Prebuilt ordered CPU `mesh_to_flexible_dual_grid` extension used when `runtime.ordered_cpu_voxel: true`
(or `voxel_backend: ordered_cpu`), and as the fallback for the CUDA backend.
`supratex/inference/voxelizer.py` loads `voxel_ordered_eigen3490.so` only if its SHA256 matches.

- Requires glibc 2.32 or newer (validated on 2.35).
- If the binary cannot be loaded, inference falls back to the original CPU voxelizer and records the reason.
- See `LICENSE.md` for the license of the bundled code.
