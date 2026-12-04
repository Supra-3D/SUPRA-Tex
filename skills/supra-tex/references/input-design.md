# Input design

## Supplied images

Inspect the original composition, resolution, alpha and occlusion. A usable
portrait, illustration, product image or user reference can go directly to the
pipeline. Retain the original file and record the chosen derivative. If the user
asks for faithful reconstruction, do not silently turn it into a different pose,
style, body crop or collectible bust.

When only a name is provided and likeness matters, use available image/search
tools to select a clearly labeled portrait or canonical character reference,
keeping its source URL and attribution. Resolve an ambiguous era or character
version only when it materially changes the requested design.

Use named references intentionally for recognizable people/characters. Compare
the large facial masses, eye shape, nose, mouth, jaw and hair silhouette; inspect
a face crop without relying on clothes or a title. Preserve an anime character's
characteristic eye design, silhouette, accessories and palette rather than
converting every subject to the same photorealistic face.

## Prompt-only requests

Generate the front image with the available image tool, save the exact returned
file, and inspect it before spending a 3D run. Keep the generation prompt and any
reference-image source. Use explicit reference roles for edits; a later targeted
hair correction is an edit, not permission to regenerate a successful face.

The following are scaffolds, not mandatory wording. Adapt pose, crop, style and
materials to the request. Do not add a pedestal, costume, nameplate or accessories
unless they support the requested asset.

**Recognizable portrait/bust when that framing is appropriate**

```text
Create a premium [requested style] 3D collectible portrait of [named subject],
using the supplied reference to preserve [specific facial and hair features].
Complete [requested head/bust/body framing], with real depth and a clean finished
cutoff if it is a bust. Near-frontal eye-level view with both facial sides readable,
soft neutral studio lighting, crisp natural materials, and margin around all hair
and shoulders. [Genuine transparent background if supported.] No text or nameplate
used as a substitute for the likeness. [Pose/costume details requested by user.]
```

**Anime/full-body figure**

```text
One complete [character] figure in [requested anime/collectible style]. Preserve
[distinctive hair shape, eye design, expression, clothing palette and accessories].
Show the entire requested pose without cropping the feet, hair or props. Keep
major limbs and accessories readable rather than overlapping the face/torso.
Use clear volumes and sensible thickness for [thin parts]. Soft readable lighting,
a clean isolated background, no multi-view sheet, extra figures or captions.
```

**Object or imaginary design**

```text
One complete [object] as a [requested style/material] 3D asset, with [defining
shape and surface details]. A single informative front/three-quarter view,
complete silhouette and visible openings, coherent physical thickness, soft
neutral lighting and clean background. Preserve [requested lettering/branding]
when it belongs to the design; do not add arbitrary labels.
```

Do not over-illuminate, embed a strong cast shadow in the object, or crop away
structural parts just to make a prettier input. Translucent materials and fine
hair/foliage may be harder cases: preserve the requested look, but choose coherent
solid forms when the user wants a robust sculpted asset.

## Focused corrections after real 3D inspection

- Good face but wire-like rear hair: edit the input toward joined sculpted locks
  with shallow strand grooves, keeping the accepted face and body. Recheck the
  actual generated edit; do not assert untouched pixels without verification.
- Bad rear material or missing back design: consider the authorized dual-view
  route using the **rendered normal pack from this geometry**. A guessed rear
  photograph in a different camera is not equivalent.
- Missing limbs/props or broken large volume: geometry needs a new candidate or
  better input composition. A new texture cannot be assumed to fix it.
- Already-good supplied reference: prefer a geometry/seed comparison or focused
  pipeline diagnosis over reauthoring the entire image.

## Alpha inspection helper

`scripts/prepare_input.py` reports image mode, source SHA, visible foreground,
trusted foreground and whether a foreground model is needed. The project's
observation trust region uses alpha >=254; geometry cropping uses alpha >204.
These are different contracts. Anti-aliasing at the outer silhouette is normal.

Only for an intended opaque generated subject whose interior is stored near
opaque, use a **new** output file:

```bash
python "$SUPRATEX_SKILL/scripts/prepare_input.py" \
  --input inputs/subject.png --normalize-near-opaque \
  --output inputs/subject_opaque_v1.png --report outputs/subject_alpha.json
```

It must preserve RGB bytes, lower alpha, and foreground masks at the pipeline's
crop threshold. It does not remove backgrounds, make a fully opaque PNG usable
with `--use-input-alpha`, or prove semantic mask quality. If the subject itself
is broadly transparent, fix the actual input/mask instead of weakening trust
thresholds or converting all nonzero alpha to solid.
