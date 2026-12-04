# CUDA O-Voxel

Prebuilt CUDA `mesh_to_flexible_dual_grid` extension used when `runtime.voxel_backend: cuda`.
`supratex/inference/cuda_voxelizer.py` loads `voxel_cuda_candidate.so` only if its SHA256 matches.

- Built for PyTorch 2.6.0 / CUDA 12.4 and validated on sm_80 (A100 / A800) only.
- On any other setup, or if the file is missing, inference falls back to the original CPU voxelizer
  and records the reason in the run metadata.
- Results are close to, but not bit-identical with, the CPU path.
- `source.tar.gz` contains the extension source for rebuilding on other GPUs: the
  binding and build script, plus `quantaji/o-voxel-gpu` at commit
  `e477c69457c650dc680c02c2a1fb2ca58d3429ad` (MIT; see `THIRD_PARTY_NOTICES.md`).
