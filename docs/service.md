# Resident inference service

`serve.py` runs SUPRA-Tex as a long-lived HTTP service on three GPUs. Every model
loads once at startup, and requests only run inference. This is the setup behind
the release-note timings: on 3× A100 80GB with all speed-ups on and models warmed
up, the `512` profile takes 7–8 s and `1024` about 18.55 s (median).

| Process | GPU | Runs |
|---|---|---|
| geometry worker | 1st of `--gpus` | Pixal3D geometry; prepares the export mesh while completion runs |
| Qwen worker | 2nd | Qwen-Image albedo and metallic/roughness prediction |
| API | 3rd | background removal, MoGe camera, material completion, GLB export, `/generate`, `/health` |

Geometry and material prediction run at the same time. Images and arrays move
between processes over private Unix sockets instead of intermediate files.

## Requirements

- Linux and three free 80 GB-class NVIDIA GPUs. `runtime.gpu_resident` keeps every
  model of a stage on its GPU and refuses GPUs under 75 GB. On 24 GB cards
  the Qwen worker runs out of memory at startup and the service exits with that
  error; there, use the single-process route (`infer.py --cfg`), which is
  tested on RTX 3090 24 GB.
- The models prepared as in the [quickstart](quickstart.md#2-prepare-the-models),
  with `--with-rmbg` if you will send opaque RGB images.
- The Sprint3D sparse-structure student: `python scripts/download_sprint_student.py`.
  It is released under CC BY-NC 4.0, so it is for non-commercial use only.
- Optional: the CUDA O-Voxel extension in `deployment/cuda_ovoxel/` is used
  automatically on sm_80 with PyTorch 2.6 / CUDA 12.4. Elsewhere the service
  falls back to the CPU voxelizer and reports it under `voxelizer` in `/health`.

## Start

```bash
python serve.py --gpus 0,1,2
```

Startup loads all models, then runs one warmup request per profile on
`assets/spiny_whelk_shell.png`, and prints a `ready` summary. That takes
several minutes. Logs go to `outputs/service/logs/{geometry,qwen,api}.log`, and
Ctrl+C stops all three processes.

Useful options: `--models` (another `models.json`), `--cfg` (another profile
registry), `--port` (default 21100), `--host 0.0.0.0` (listen beyond
localhost), `--no-warmup`, and `--state-dir`. The two worker ports
(21111, 21112) always bind to localhost.

The service runs one request at a time. A request that arrives while another
is running gets HTTP 503 and should be retried.

## Request

```bash
python scripts/call_service.py --image path/to/image.png --save-dir outputs/demo --profile 512
```

Or call the HTTP endpoint directly: `POST /generate` with JSON:

| Field | Required | Meaning |
|---|---|---|
| `image_base64` | yes | PNG/JPEG bytes; an image with real alpha skips background removal |
| `save_dir` | yes | output directory on the service machine |
| `profile` | no | one of the profiles below; default `1024` |
| `seed` | no | default 42 |
| `completion_steps` | no | 1–50; overrides the profile's completion steps for this request |
| `optimize_geometry` | no | sparse floater filter before shape sampling; default `true` |

The response, also saved as `api_receipt.json`, includes `glb_path`
(`<save_dir>/mesh.glb`), `timing.run_seconds` (inference time, excluding upload
and queueing), the profile, and the voxelizer actually used.
`GET /health` reports readiness, the loaded profiles, warmup results, and each
worker's state.

## Profiles

Profiles live in [`configs/service/`](../configs/service/profiles.yml). G is the
geometry resolution and M is the material grid. Every profile uses the distilled
4-step sparse structure, 12 shape steps, 12 completion steps, and no texture
refinement. Each `*_faces500k` variant targets 500K faces instead of 10K. The
face target is an upper bound: cleanup can leave fewer faces.

| Profile | G / M | Texture | HR shape |
|---|---|---|---|
| `256` | 256 / 256 | 1K | skipped |
| `512` | 512 / 512 | 2K | skipped |
| `1024` (default) | 1024 / 1024 | 4K | 12 steps |
| `g256_m1024` | 256 / 1024 | 4K | skipped |
| `g512_m1024` | 512 / 1024 | 4K | skipped |

All profiles in one registry must share the same `runtime` block, sparse-structure
model, and `optimization`. Changing a profile requires restarting the service.
For one-off runs without the service, use `infer.py --cfg` with the
[single-process profiles](end_to_end.md#fast-inference-profiles).
