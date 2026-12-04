# Runtime and command recipes

Run project commands from the intended repository root. The skill may be
installed elsewhere: locate the checkout through the user's path/current
workspace and verify `infer.py` and `scripts/run_example.py` before execution.
If a checkout is needed, the project is
<https://github.com/Supra-3D/SUPRA-Tex>. Do not reset an existing checkout to
install the skill.

These are commands for the agent to execute as part of the user's asset request.
Do not hand the recipe back to the user when tools can perform it. First inspect
the host, available GPU memory, Python/Conda environments, and prepared model
configuration. If they are ready, go directly to inference. If setup is needed,
use the documented installer and model preparation, verify them, then continue
with the requested subject rather than ending after the bundled example.

Use an already authorized Linux GPU host when the local machine cannot run
inference. Transfer the selected input to it and bring the resulting GLB and
previews back to the user's workspace. If no such host is available, request
one; do not invent remote credentials or treat CPU/Mac as a CUDA runtime.

The maintained source documentation is `docs/quickstart.md`,
`docs/gpu_compatibility.md`, `docs/end_to_end.md`, `docs/frontend.md`,
`docs/texturing.md`, `docs/dual_view.md`, and (for the fast route) `docs/service.md` in that checkout. Recheck local
`--help` and those files when versions differ from these recipes.

## New inference environment

The default runtime uses Linux x86_64, Python 3.10, NVIDIA CUDA, a compatible
driver/compiler and native extensions. The project documents a CUDA 12.4 setup
and tested RTX 3090 24 GB offload configuration; this is not a universal minimum
VRAM guarantee. Check free GPU memory and system RAM, not just the GPU name.

```bash
conda create -n supra-tex python=3.10 -y
conda run -n supra-tex python scripts/install_runtime.py --conda --dry-run
conda run -n supra-tex python scripts/install_runtime.py --conda
conda run -n supra-tex python scripts/prepare_models.py --dry-run
conda run -n supra-tex python scripts/prepare_models.py
conda run -n supra-tex python scripts/check_runtime.py --config ckpts/ready/models.json
```

Reuse an existing working environment and prepared `models.json` when possible.
The `conda run` form also works across separate shell-tool calls. Run the Python
and `hf` commands below inside that environment (for example, prefix them with
`conda run -n supra-tex`) or use the verified environment's executables.
Use another dedicated name if `supra-tex` already belongs to unrelated work;
follow `docs/installation.md` for the supported venv route if Conda is unavailable.
Model preparation follows the project `pipeline.json` and selected revision;
do not substitute unrelated weights or copy another user's cache locations.
Upstream DINOv3 access is needed even for the default RGBA example. Check the
project's `docs/weights.md` and model-card access requirements. Use `hf auth login`
with an appropriately approved account when needed; never ask for a token in chat.
An existing approved login needs no new user action. If publisher approval or
interactive login is missing, identify the exact access step, let the user finish
it, then resume model preparation; do not repeatedly retry an access denial.

RGB/fully opaque inputs also need a foreground model:

```bash
python scripts/prepare_models.py --with-rmbg
```

Alternatively follow the documented BiRefNet/local `--rmbg` route. Do not add
opaque alpha to an image to bypass foreground extraction. A cache hit does not
prove that all required model files or access approvals are available.

## Prepared-model single-view route

```bash
python scripts/run_example.py --config ckpts/ready/models.json \
  --input inputs/subject.png --output outputs/subject_v1.glb \
  --work-dir outputs/subject_v1_work --attention sdpa --low-vram \
  --refine
```

This launches inference. Add `--print-command` only for a diagnostic preview,
then run without it to produce the asset. The runner automatically recognizes
genuine foreground RGBA; otherwise its configuration needs the foreground model.
`--attention sdpa --low-vram` is a conservative documented CUDA route, not a
CPU/Mac inference mode. Use the user's working attention/offload configuration
when appropriate. Omit `--refine` for an explicitly fast first pass.

The runner supplies model paths, backend, caches, and offline settings from
`--config`; it deliberately rejects overrides of those through extra arguments.
Use `infer.py` for documented model-selection changes. An alternative release
entrypoint, which may prepare/download missing weights, is:

```bash
python infer.py --pipeline supra3d/supra-tex \
  --input inputs/subject.png --output outputs/subject_v1.glb \
  --work-dir outputs/subject_v1_work --refine
```

`--pipeline-revision` selects the release snapshot. Defaults include seed 42,
4096 PNG textures and a 500000-face target, unless the selected manifest or user
overrides them. `--refine` requires 4096 PNG; a smaller atlas or WebP needs a
compatible route without that refinement, not an unsupported combination.

## Fast single-view route

Use this route when the user asks for speed, quick drafts, or many assets. It
uses the Sprint profiles in `configs/inference/`. First check that the checkout
has them, together with `supratex/inference_options.py` and
`scripts/download_sprint_student.py`; older checkouts do not. The profiles
require the Sprint3D sparse-structure student, downloaded once:

```bash
python scripts/download_sprint_student.py
```

The student is released under CC BY-NC 4.0 (non-commercial use only). If the
user's purpose is commercial, use the default route instead and say why.

```bash
python scripts/run_example.py --config ckpts/ready/models.json \
  --input inputs/subject.png --output outputs/subject_fast_v1.glb \
  --work-dir outputs/subject_fast_v1_work \
  --cfg configs/inference/sprint_g512_m1024.yml
```

| Profile | Geometry / material | Texture | Use |
|---|---|---|---|
| `sprint_512.yml` | 512 / 512 | 2K PNG | fastest draft |
| `sprint_g512_m1024.yml` | 512 / 1024 | 4K PNG | fast with full-resolution material |
| `sprint_1024.yml` | 1024 / 1024 | 4K PNG | high-resolution geometry, slower |

- With `--cfg`, the YAML sets the texture size, face target (10K), texture
  format, refinement (off), and floater removal. Explicit flags such as
  `--decimation-target 500000` still override it. The runner leaves those
  export settings to the YAML.
- `--refine` needs a 4096 PNG atlas, so add it only to the two 4K profiles.
  `sprint_512.yml` with `--refine` is rejected.
- Keep dual-view on the default route. Dual-view has not been validated with the
  Sprint profiles.
- `runtime.voxel_backend: cuda` uses the prebuilt extension only on sm_80
  (A100/A800) with PyTorch 2.6 / CUDA 12.4. Elsewhere it falls back to the CPU
  voxelizer; the run still succeeds and records the reason.
- Fast profiles trade some detail for speed. For a final quality-sensitive
  asset, compare against the default route when time allows, and keep the
  better result.

## Resident service for batches

For many assets or repeated iterations on a host with three free 80 GB-class
GPUs, `serve.py` loads every model once and serves requests over HTTP. See
`docs/service.md`. Startup, including one warmup per profile, takes several
minutes, so a single asset is usually faster through the fast single-view route.

```bash
python serve.py --gpus 0,1,2      # long-running: start it in the background and read its log
python scripts/call_service.py --image inputs/subject.png \
  --save-dir outputs/subject_svc_v1 --profile g512_m1024
```

- Wait for the `ready` summary, or for `GET /health` to report `"ready": true`,
  before sending requests. Logs are in `outputs/service/logs/`.
- `--save-dir` is a fresh directory on the service host. The result is
  `<save-dir>/mesh.glb`, with `timing.json` and `api_receipt.json` beside it.
- Profiles: `256`, `512`, `1024` (default), `g256_m1024`, `g512_m1024`, each
  also with a `_faces500k` variant. None refines textures or supports dual-view.
- The service handles one request at a time. HTTP 503 means it is busy or
  still loading: wait and retry, and send requests one after another.
- Stop the service you started (Ctrl+C or terminate the `serve.py` process)
  when the batch is done, unless the user wants it kept running. Never stop a
  service that someone else started.

## User-selected dual-view route

After checking capability and the user's choice, use fresh paths:

```bash
python scripts/run_example.py --config ckpts/ready/models.json \
  --input inputs/subject.png --output outputs/subject_dual_v1.glb \
  --work-dir outputs/subject_dual_v1_work --attention sdpa --low-vram \
  --dual-view
```

Automatic generation currently requires an external `codex` executable with
`gpt-6-astra`, `ultra` reasoning, and built-in `image_gen.imagegen` capability.
These are implementation requirements in `supratex/backview/harness/core.py` and
`run_batch.py`, not capabilities installed by the Python installer or supplied by
a normal text/vision API key. Recheck the checkout rather than inventing a fallback
model. If this capability is unavailable, explain it and offer single-view or a
previously prepared, matching back package.

Dual-view builds a real geometry/camera-bound rear normal/mask pack, generates
and reviews the rear image, predicts matching materials, then completes and
refines with both observations. It needs 4096 PNG. `--local-files-only` limits
weight loading; it does **not** make rear-image generation offline.

`--back-view-dir` means a validated prepared package, not an arbitrary rear PNG.
It must match the actual geometry, camera, condition images, and material model
records. Never reuse a similar-looking character's back package.

## Staged execution and recovery

Use `docs/dual_view.md` when reusing a successful frontend, splitting CUDA and
image-generation hosts, or recovering a partial run. Keep the actual recorded
paths instead of pasting default model paths over a customized installation.

The staged sequence is:

1. `python -m supratex.frontend.pipeline ... --record-material-provenance`
2. `python -m supratex.backview render --input-dir FRONT --output-dir PACK`
3. `python -m supratex.backview validate --pack-dir PACK --input-dir FRONT`
4. `python -m supratex.backview generate --pack-dir PACK --run-root RUN`
5. Add `--execute` to step 4 only after the user's dual-view choice/capabilities
   are settled. Inspect `RUN/report/index.html` and the retained visual review.
6. `python -m supratex.backview materials --front-input-dir FRONT --pack-dir PACK
   --run-root RUN --output-dir BACK`
7. `python texturing.py --pipeline supra3d/supra-tex --input-dir FRONT
   --back-view-dir BACK --dual-view --output NEW.glb --work-dir NEW_WORK`
8. `python -m supratex.backview validate --work-dir NEW_WORK`

Uppercase names above are path placeholders; use the full frontend command and
actual model bindings from the source guide. The frontend's
`--record-material-provenance` suppresses single-view `image_depth.npy` output.
An existing single-view packet that contains that file is not a valid dual-view
front; prepare a separate correctly bound packet rather than mutating evidence.

Generation planning makes no image request until `--execute`. To recover the
same generation run:

```bash
python -m supratex.backview.harness run --run-root RUN --execute
```

Without `--retry-review`, recovery can finish a missing review without a new
image. Use that flag only when intentionally requesting another attempt. Preserve
earlier candidates. Do not retry a terminal policy refusal with rewording or a
different model. A run lock requires checking the real worker process before
declaring it stale; an observation timeout alone is not failure.

Full `infer.py` does not resume a nonempty work directory and never overwrites a
GLB. Inspect retained files and processes first, then choose a new output/work
directory or the documented staged recovery. Do not reset a running shell job or
overwrite its launch script just because polling was interrupted.
