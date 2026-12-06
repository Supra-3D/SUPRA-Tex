# Qwen-Image-2.1 material inference

This runtime loads the SUPRA-Tex material adapter with the complete
Qwen-Image-2.1 base model to predict albedo, metallic, and roughness from an
RGB or RGBA image. The adapter includes attention LoRA weights and learned
modality embeddings.

For the complete SUPRA-Tex handoff, use the
[material frontend](../../../../../../docs/frontend.md). It prepares the
foreground and camera, then converts the native material outputs into the
canonical albedo/MRA maps used by 3D completion.

## Models and runtime

The base model directory must contain the complete `transformer/`,
`text_encoder/`, `vae/`, and `processor/` components, including their configs,
safetensors shards and indexes, tokenizer, and processor files. The adapter
requires `adapter_model.safetensors` and its sibling `adapter_config.json`.
See [model weights](../../../../../../docs/weights.md) for download instructions.

Keep `infer.py`, `inference_utils.py`, and `inference_offload.py` together with
this runtime's `diffsynth/` package. Install the dependencies using the
[repository installation guide](../../../../../../docs/installation.md).
The inference process loads local model files and requires a CUDA device.

## Run material inference directly

From the SUPRA-Tex repository root:

```bash
PYTHONPATH="$PWD/deployment/runtime/qwen${PYTHONPATH:+:$PYTHONPATH}" \
python deployment/runtime/qwen/examples/qwen_image_21/pbr/infer.py \
  --checkpoint /path/to/material/adapter_model.safetensors \
  --model-root /path/to/Qwen-Image-2.1 \
  --input /path/to/condition_rgba.png \
  --output-dir outputs/material
```

Use a new output directory. Add `--low-vram` for CPU offload, or
`--restore-input-size` to restore the original image dimensions after prediction.
The released adapter uses a 1024-square canvas, seed 42, Torch attention, and
one endpoint-prediction step. Input colors should be straight RGB with coverage
in the alpha channel; do not premultiply RGB by alpha.

The output directory contains `albedo.png`, `mra.png`, and `REPORT.json`.
Albedo is sRGB. In the native MRA output, red is linear metallic, green is
linear roughness, blue is a constant-one placeholder, and alpha preserves input
coverage. The SUPRA-Tex frontend replaces the blue placeholder with coverage
when producing its canonical RGB MRA map. Input alpha describes coverage;
these outputs do not estimate material transparency.

## Train the material adapter

`prepare_cache.py` and `train.py` are a compact reference implementation of
how the adapter is trained. They have not been run as a release pipeline; use
them to understand the method or as a starting point for your own data.

1. Write a manifest: a JSON list of aligned triplets. `rgb` is the input
   image, with coverage in alpha. `albedo` and `mra` are the matching maps
   (MRA red = metallic, green = roughness; blue is ignored).

   ```json
   [{"id": "chair_000", "rgb": "chair/rgb.png", "albedo": "chair/albedo.png", "mra": "chair/mra.png"}]
   ```

2. Encode each triplet once with the frozen VAE and VL text encoder, then train:

   ```bash
   export PYTHONPATH="$PWD/deployment/runtime/qwen${PYTHONPATH:+:$PYTHONPATH}"
   cd deployment/runtime/qwen/examples/qwen_image_21/pbr
   python prepare_cache.py --manifest /path/to/manifest.json \
     --model-root /path/to/Qwen-Image-2.1 --output-dir outputs/material_cache
   cp train_config.example.json my_config.json   # edit model_root and paths
   torchrun --nproc-per-node 8 train.py --config my_config.json
   ```

The backbone stays frozen. Training updates rank-32 LoRA on the attention
projections and two modality embeddings (albedo, MRA). From a fixed noise field
at t=1000, the model predicts both material latents in one step, supervised with
latent MSE. This matches the single-step inference above. `previews/` shows
ground truth next to predictions. Training the full-size backbone needs 80
GB-class GPUs.

A checkpoint loads directly with `infer.py --checkpoint`. To use your model in
the full image-to-3D pipeline, pass the training output directory as
`--material-model`. The newest complete `checkpoint-*.pt` is used, and the
model must be trained at resolution 1024.
