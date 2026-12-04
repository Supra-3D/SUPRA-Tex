# CUDA O-Voxel

Prebuilt CUDA `mesh_to_flexible_dual_grid` extension used when `runtime.voxel_backend: cuda`.
`supratex/inference/cuda_voxelizer.py` loads `voxel_cuda_candidate.so` only if its SHA256 matches.

- Built for PyTorch 2.6.0 / CUDA 12.4 and validated on sm_80 (A100 / A800) only.
- On any other setup, or if the file is missing, inference falls back to the original CPU voxelizer
  and records the reason in the run metadata.
- Results are close to, but not bit-identical with, the CPU path.
- `source.tar.gz` contains the extension source (based on O-Voxel, with reference to
  [yuyujunjun/o-voxel-gpu](https://github.com/yuyujunjun/o-voxel-gpu)) for rebuilding on other GPUs.
