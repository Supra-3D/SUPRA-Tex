---
name: supra-tex
description: Create the user's requested textured 3D asset end to end with SUPRA-Tex from a one-sentence description, a named subject, or an image. Use when asked to make or generate a 3D model, character, figurine, or object in this repository; handle input preparation, runtime setup, inference, inspection, and GLB delivery. Not for 2D-only artwork or model training.
---

# SUPRA-Tex

The user has cloned the repository and describes the 3D asset they want. Own the
execution from that request to an actual textured GLB: prepare the input, make
the available runtime ready, run inference, inspect the export, and deliver it.
Run the commands yourself; do not stop at a tutorial, a plan, or an input image.
SUPRA-Tex itself takes an image, so a prompt-only request needs an image-generation
step before inference.

## Start from the request

Requests such as these are enough to begin:

- "Make a stylized astronaut figurine with an orange suit and deliver a GLB."
- "Turn this image into a textured 3D model."
- "Generate an Einstein bust with recognizable features, using dual-view."

Infer the subject, desired style, framing, and deliverable from the request and
existing conversation. Preserve explicit choices such as full body versus bust.
Choose routine settings, filenames, and output directories yourself. Use a fresh
run directory under `outputs/` and keep the inputs and receipts there. Default to
a textured GLB with useful real-model previews; do not require the user to specify
seeds, model paths, preprocessing flags, or a rendering tool. Ask only when an
ambiguity would materially change the requested asset or execution is blocked.

Locate this skill and the current checkout from the workspace. For a repository
copy, `SUPRATEX_SKILL` is `<repo>/skills/supra-tex`; for an installed copy, use its
actual directory. Verify `infer.py` and `scripts/run_example.py` at the repository
root. Do not ask the user to install or copy the skill when it is already readable.

Read [runtime.md](references/runtime.md) to check and prepare the execution host.
Reuse a working environment and weights; otherwise perform the documented setup
in a dedicated environment. Continue from setup into the user's generation task.
If a GPU host, model access approval, or image-generation capability is genuinely
missing, ask for that specific prerequisite and retain completed work so the task
can resume. A setup checklist alone is not the requested deliverable.

## Select single-view or dual-view

If the dual-view preference is unspecified, offer one short choice in the user's
language, before launching rear-image generation:

> Would you like dual-view enhancement? I recommend it when rear appearance and
> a complete turntable matter: it adds a geometry-matched back observation, with
> extra image-generation time/cost and model/tool requirements. Single-view is
> the faster route and needs no external back-image service.

Respect an existing answer; do not ask again after dual-view has been authorized.
Recommend dual-view for quality-oriented work, but do not promise that every
candidate will improve. Inspect the actual result and keep the better version
when a comparison is available. A new rear texture does not guarantee repaired
geometry. While waiting for a choice, useful independent work includes inspecting
the input, designing the front image, and checking the runtime. This choice is
optional: after giving the user an opportunity to reply, proceed with single-view
if no answer is available, and state the selection. Silence does not authorize
external rear-image generation. An explicit dual-view request already answers
the choice.

## Prepare one good input

- **Image supplied:** inspect it first. Use a suitable image directly; do not
  regenerate a good user reference by default. Preserve the original and make
  versioned derivatives for needed changes.
- **Prompt only:** use an available image-generation tool to create and save a
  reconstruction-friendly front image. Prefer the host's native image tool.
  If image generation is unavailable, explain that dependency and offer the
  user's configured generator or a supplied image; do not invent `infer.py
  --prompt`, silently change providers, or call a preview image a 3D result.
- **Recognizable person or anime character:** retain facial proportions,
  expression, hair silhouette, palette, and defining costume features. Compare
  the face as well as the full silhouette; a name label or costume alone is not
  a likeness check. Suggest a bust when it would improve face detail, without
  replacing a requested full-body asset.

For prompt templates and targeted input corrections, read
[input-design.md](references/input-design.md).

Prefer a complete, unobscured subject with useful margin, soft readable lighting,
and a clean background or genuine foreground alpha. Never infer transparency
from a checkerboard painted into RGB. A fully opaque PNG still needs foreground
extraction. Fine strands and thin disconnected details can become unstable mesh
geometry; use coherent sculpted forms when appropriate to the requested style.

For input diagnostics, run the bundled helper with a Pillow-enabled interpreter:

```bash
python "$SUPRATEX_SKILL/scripts/prepare_input.py" \
  --input inputs/subject.png --report outputs/subject_input.json
```

Set `SUPRATEX_SKILL` to the skill folder located above. The helper only inspects by
default. Its optional `--normalize-near-opaque --output NEW.png` is for generated
RGBA images whose intended solid interior is almost opaque: it changes only
alpha values 250–255 to 255, preserving RGB and lower alpha values. Inspect the
report; do not apply it to intentional translucency or use it as segmentation.

## Generate the 3D asset

Locate the intended SUPRA-Tex checkout and execution host. Full inference uses
the project's Linux/NVIDIA CUDA runtime; a Mac can prepare inputs or render
previews, but is not a supported substitute for that inference runtime. Use an
already authorized remote host if appropriate, without assuming anyone else's
machine names, caches, credentials, or paths.

Use the prepared-model runner and single-view or dual-view commands in the
runtime reference. Prefer the public entrypoints and the checkout's own current
documentation over recreating the pipeline. A printed command or passing
preflight is not a completed run: launch inference and follow it to completion.

Use a fresh output GLB and work directory for each attempt. Keep input images,
model selection, seed, and receipts with the result. `--seed` in the public
inference CLI controls both geometry and completion; material prediction uses
its fixed seed. Do not invent a public `--geometry-seed` option.

For high-detail faces, illustrations, or lettering, use `--refine` with
4096 PNG textures unless the user prioritizes speed. The fast single-view route may
omit it. `--dual-view` already
includes refinement of both observations. Keep the default single-view depth
filter unless a specific diagnosis justifies changing it.

When the user asks for speed, quick drafts, or many assets, use the fast route
in the runtime reference. It covers the Sprint profiles (`--cfg
configs/inference/sprint_*.yml`) for single runs and the three-GPU `serve.py`
service for batches. Fast profiles skip refinement and stay single-view. Their
distilled student is licensed for non-commercial use only. Keep the default
route for commercial use, dual-view, or when the user chooses quality over
speed.

## Inspect, correct, and deliver

Read [quality.md](references/quality.md) when inspecting outputs or iterating.
Check the actual exported GLB from front, both obliques, profile, back, and
underside when relevant. Check facial likeness separately from geometry and
material continuity. A successful process or `status: valid` is not a visual pass;
when refinement was requested, inspect whether the receipt says `applied` or
`skipped` and retain the reason.

Use an available 3D viewer. When Blender is available, the optional bundled
renderer makes real GLB previews and, with `--turntable`, an encoded rotation:

```bash
blender --background --python "$SUPRATEX_SKILL/scripts/render_asset.py" -- \
  --input outputs/subject_v1.glb --output-dir outputs/subject_v1_preview \
  --turntable
```

It needs no SUPRA-Tex model weights. `--front-yaw 180` suits the native pipeline
output; use `0` for a delivery GLB already oriented to +Z, or calibrate against
the actual face. Set a meaningful focus crop only when needed. The display
normalization never changes the delivered mesh. Video encoding needs `ffmpeg`.
If no viewer is available, return the real GLB with its review status clearly
stated; do not substitute an input-image animation as 3D evidence.

Iterate on a concrete defect. Keep a successful face when correcting hair or a
rear surface; compare seeds with other settings fixed when geometry is the
problem. Record any manual repair as a derivative rather than native generation.
Use an independent reviewer when useful and available within the user's scope;
do not require a fixed number of agents for every task.

Deliver the actual GLB and the previews/video requested, with a concise record of
input/reference sources, generation prompt if used, seeds, selected route,
refinement outcome, and any postprocessing. Distinguish completed assets from
inputs, intermediate meshes, and rejected candidates. Upload or publish only to
the destinations authorized in the conversation. Lead the final reply with a
usable link to the asset and its preview, rather than instructions for the user
to finish generating it.
