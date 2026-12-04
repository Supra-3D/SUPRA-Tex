# Quality and delivery

## Read runtime evidence

A full inference run writes `run.json` in its work directory. Confirm
`status: complete`, `stage: complete`, and the actual nonempty GLB. A preflight
error can occur before this record exists. Runtime checks or printed commands
are preparation evidence, not end-to-end inference.

When `--refine` or `--dual-view` was requested, inspect the relevant refinement
receipt under the work directory (`refine/receipt.json` for the full single-view
flow, `dual_view/receipt.json` for dual-view; staged paths can differ). The
pipeline may export a valid unrefined fallback with `refine: skipped`. Preserve
that fact and reason; do not label it an applied refinement.

The back harness distinguishes execution/eligibility from appearance:
`needs_review` can be used by the pipeline while retaining the defect label.
`needs_regeneration`, stale or missing evidence and hard-check failures cannot
be relabeled as successful clean observations.

## Inspect the exported model

Use actual GLB views, not only the input or an intermediate gray mesh:

- Front and both obliques: subject recognizability, eyes/lips, linework, material
  detail and continuity. For a known figure, the face must carry the likeness.
- Profile: nose/chin volume, neck or body thickness, props, ears and hair attachment.
- Back: plausible structure, coherent materials, seams, invented markings,
  floating strands, dark holes or an accidentally duplicated face.
- Underside when relevant: complete base/cutoff, visible voids, contact and tilt.

Final remeshing/export changes topology: huge raw-mesh boundary counts are not a
verdict on the final GLB. Conversely, a low boundary count does not exclude
self-intersections or visible gaps. Do not impose universal watertightness on a
rendering asset, and do not call it printable without the necessary checks.

A black region can be intended material, shadow, missing texture or a real
surface defect. Diagnose it in another view or base-color/geometry inspection
before deciding that another back texture will fix it.

## Bounded iteration

Target the observed failure and preserve good work. For a geometry comparison,
hold input, model/config, resolution and attention settings fixed and change a
documented seed. The public CLI's seed changes both geometry and completion;
use staged interfaces only when independent stage seeds are actually needed.
Do not report a seed difference as a general model-capability conclusion.

For identity-critical or unseen-back results, a second reviewer is useful when
available within the user's budget and authorization. It is not a universal
requirement for a quick one-object run. Respect the requested time/cost scope;
do not silently start an exhaustive overnight search.

Rigidly leveling a pedestal can improve presentation without changing mesh or
texture buffers. Measure its actual support plane; do not flatten a deliberate
action pose or hide a defect below a display floor. Manual geometry fixes should
produce a separate derivative with the operation and source recorded, especially
if adding a cap, deleting a component, or altering UVs/textures.

## Preview renderer

`scripts/render_asset.py` runs inside Blender. It renders front, two obliques,
profile, back and underside; `--focus-height` adds an optional closer crop.
Orientation is a display parameter, not a mesh edit. Tight world-space vertex
bounds are used because transformed local bounding-box corners can introduce
empty space beneath an already leveled model and make it appear to float.

Examples:

```bash
blender --background --python "$SUPRATEX_SKILL/scripts/render_asset.py" -- \
  --input outputs/subject.glb --output-dir outputs/subject_preview

blender --background --python "$SUPRATEX_SKILL/scripts/render_asset.py" -- \
  --input outputs/portrait.glb --output-dir outputs/portrait_preview \
  --front-yaw 0 --focus-height 0.35 --focus-scale 1.3 --turntable
```

For video the script renders an actual full orbit and invokes `ffmpeg` from PATH.
If encoding is unavailable, the frames remain available and the manifest states
that the video was not produced. Do not advertise a completed video until it
exists and its duration/frame count have been checked. Do not animate a flat
input image and present it as a 3D turntable.

## Deliver the requested result

Provide the real GLB and usable links/paths, with stills or a genuine rotation
when requested or useful. Retain a lightweight record of the input, reference
source, prompt, model/config revision, seeds, single/dual route, runtime receipts
and any repair. Standard `run.json` and harness receipts already contain much
of this; do not invent an elaborate audit project for a simple asset request.

State the visual status accurately: accepted, a candidate needing review, or a
partial run with its concrete missing step. Return generated artifacts even
when review tooling is unavailable, while clearly limiting quality claims.
External uploads, public sharing, and source publication follow the actual
conversation's authorization; do not inherit private hosts or destinations from
the skill author's prior sessions.
