"""Observation-guided PBR completion and GLB export.

The public boundary begins with a mesh/camera/RGBA observation plus albedo and
MRA maps.  Geometry prediction and 2D map prediction intentionally remain
outside this inference-only package.
"""
from __future__ import annotations

from supratex.inference_options import load_options
from . import voxelizer

import json
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping

from . import native_observation
from .checkpoint import load_completion_state_dict, validate_completion_checkpoint

RESOLUTION = native_observation.RESOLUTION
LAYOUT = {"base_color": slice(0, 3), "metallic": slice(3, 4), "roughness": slice(4, 5), "alpha": slice(5, 6)}
# Released completion-model ABI. It is checked once, when the config is loaded.
MODEL_ABI = {"in_channels": 64, "out_channels": 32, "cond_channels": 0, "model_channels": 1536,
             "num_heads": 12, "num_blocks": 60, "base_block_policy": "alternating_u_x",
             "v11_init_policy": "odd_copy_even_identity", "direct_modulation_broadcast": True,
             "rope_freq": [1, 10000], "dtype": "float32"}


def _file(path: str | Path, label: str) -> Path:
    value = Path(path)
    if not value.is_file():
        raise FileNotFoundError(f"missing {label}: {value}")
    return value


def _normalization(value: Any, label: str) -> dict[str, list[float]]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} normalization must be an object")
    result: dict[str, list[float]] = {}
    for key in ("mean", "std"):
        raw = value.get(key)
        if not isinstance(raw, list) or len(raw) != 32:
            raise ValueError(f"{label} normalization requires 32-value {key}")
        result[key] = [float(item) for item in raw]
    if not all(math.isfinite(item) for item in result["mean"] + result["std"]) or any(item <= 0 for item in result["std"]):
        raise ValueError(f"{label} normalization standard deviations must be positive")
    return result


def load_contract(model_config: str | Path, checkpoint: str | Path) -> tuple[dict[str, Any], dict[str, Any], Path]:
    """Load the public model ABI without inspecting or hashing weight bytes."""
    config_path, checkpoint_path = _file(model_config, "model config"), _file(checkpoint, "checkpoint")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        dataset = config["dataset"]["args"]
        model = config["models"]["denoiser"]
        args = model["args"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("model config does not satisfy the Supra-Tex inference ABI") from error
    if config.get("format") == "supratex_completion" and config.get("schema_version") != 1:
        raise ValueError("unsupported Supra-Tex completion config schema_version")
    if model.get("name") != "InterleavedFlowTransformer":
        raise ValueError("model config must select InterleavedFlowTransformer")
    if int(dataset.get("resolution", -1)) != RESOLUTION or dataset.get("attrs") != ["base_color", "metallic", "roughness", "alpha"]:
        raise ValueError("model config must describe 1024 base-color/metallic/roughness/alpha inputs")
    mismatched = {key: args.get(key) for key, expected in MODEL_ABI.items() if args.get(key) != expected}
    if mismatched:
        raise ValueError(f"model config does not match the released completion ABI: {mismatched}")
    if dataset.get("bridge_z_obs_args", {}).get("partial_support_mode") != "partial_messages":
        raise ValueError("model config requires partial observation messages")
    _normalization(dataset.get("shape_slat_normalization"), "shape")
    material = _normalization(dataset.get("pbr_slat_normalization"), "material")
    for key in ("pbr_mean", "pbr_std"):
        expected = material["mean" if key.endswith("mean") else "std"]
        if [float(value) for value in args.get(key, [])] != expected:
            raise ValueError(f"model {key} must exactly match material normalization")
    return config, dataset, checkpoint_path


def _stem(path: str | Path, label: str) -> Path:
    stem = Path(path)
    _file(Path(f"{stem}.json"), f"{label} config")
    _file(Path(f"{stem}.safetensors"), f"{label} weights")
    return stem


def load_completion_contract(model_config: str | Path, checkpoint: str | Path) -> tuple[dict[str, Any], dict[str, Any], Path, dict[str, list[float]]]:
    """Validate the model ABI and observation statistics without loading weights."""
    config, dataset, checkpoint_path = load_contract(model_config, checkpoint)
    validate_completion_checkpoint(checkpoint_path)
    path = Path(dataset["bridge_z_obs_args"]["partial_z_obs_normalization_path"])
    if not path.is_absolute():
        path = Path(model_config).expanduser().absolute().parent / path
    partial_stats = _normalization(json.loads(_file(path, "partial normalization").read_text(encoding="utf-8")), "partial observation")
    model_args = config["models"]["denoiser"]["args"]
    for key in ("partial_mean", "partial_std"):
        expected = partial_stats["mean" if key.endswith("mean") else "std"]
        if [float(value) for value in model_args.get(key, [])] != expected:
            raise ValueError(f"model {key} must exactly match partial-observation normalization")
    return config, dataset, checkpoint_path, partial_stats


def _completion_vae_root(trellis_root: str | Path) -> Path:
    root = Path(trellis_root).expanduser()
    return root / "ckpts" if (root / "ckpts").is_dir() else root


def completion_decoder_stems(config: Mapping[str, Any], dataset: Mapping[str, Any],
                             model_config: str | Path, trellis_root: str | Path) -> dict[str, Path]:
    """Resolve release VAE dependencies or preserve legacy config-relative paths."""
    base = Path(model_config).expanduser().absolute().parent
    standalone = config.get("format") == "supratex_completion"
    if standalone:
        base = _completion_vae_root(trellis_root)
    stems = {}
    for key in ("pretrained_shape_slat_dec", "pretrained_pbr_slat_dec"):
        value = dataset.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"model config requires {key}")
        path = Path(value).expanduser()
        if standalone and (path.name != value or value in (".", "..") or "\\" in value):
            raise ValueError(f"standalone completion {key} must be a bare sparse VAE stem")
        stems[key] = path if path.is_absolute() else base / path
    return stems


def validate_completion_artifacts(model_config: str | Path, checkpoint: str | Path,
                                  trellis_root: str | Path) -> tuple[dict[str, Any], dict[str, Any], Path, dict[str, list[float]]]:
    """Check completion metadata, safe-file headers, and all VAE files before GPU work."""
    contract = load_completion_contract(model_config, checkpoint)
    config, dataset, _, _ = contract
    ckpts = _completion_vae_root(trellis_root)
    stems = [ckpts / "shape_enc_next_dc_f16c32_fp16", ckpts / "tex_enc_next_dc_f16c32_fp16"]
    stems.extend(completion_decoder_stems(config, dataset, model_config, trellis_root).values())
    for stem in stems:
        _stem(stem, "completion artifact")
    return contract


def _load_vae(models: Any, stem: Path) -> Any:
    """Build a sparse VAE on the meta device so weights are not randomly initialized first.

    Checkpoint tensors are cast to the constructor's dtypes, exactly as the
    copy-based loader does. Partial checkpoints or constructor-made tensors that
    a meta shell cannot materialize fall back to models.from_pretrained.
    """
    import torch
    from safetensors.torch import load_file

    config = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8"))
    with torch.device("meta"):
        model = getattr(models, config["name"])(**config["args"])
    expected = model.state_dict()
    state = load_file(f"{stem}.safetensors", device="cpu")
    if state.keys() != expected.keys() or any(state[name].shape != target.shape for name, target in expected.items()):
        return models.from_pretrained(str(stem))
    model.load_state_dict({name: state[name].to(dtype=target.dtype) for name, target in expected.items()},
                          strict=True, assign=True)
    if any(isinstance(value, torch.Tensor) and value.is_meta
           for module in model.modules() for value in (*module._parameters.values(), *module._buffers.values(), *vars(module).values())):
        return models.from_pretrained(str(stem))
    return model


def _load_geometry(root: Path, torch: Any) -> tuple[Any, Any]:
    """Read geometry.pt, or a compressed geometry.npz with the same verts/faces arrays."""
    if not (root / "geometry.pt").is_file() and (root / "geometry.npz").is_file():
        import numpy as np
        with np.load(root / "geometry.npz") as arrays:
            try:
                return torch.from_numpy(arrays["verts"]).float().contiguous(), torch.from_numpy(arrays["faces"]).long().contiguous()
            except KeyError as error:
                raise ValueError("geometry.npz must contain arrays verts and faces") from error
    geometry = torch.load(_file(root / "geometry.pt", "geometry.pt or geometry.npz"), map_location="cpu", weights_only=True)
    try:
        return geometry["verts"].float().contiguous(), geometry["faces"].long().contiguous()
    except (KeyError, AttributeError) as error:
        raise ValueError("geometry.pt must contain tensor keys verts and faces") from error


def _load_case(input_dir: str | Path, torch: Any, image: Any, remove_floaters: bool = False, prepared_case=None) -> dict[str, Any]:
    root = Path(input_dir)
    if prepared_case is None:
        required = {name: _file(root / name, name) for name in ("camera.json", "condition_rgba.png", "albedo.png", "mra.png")}
        vertices, faces = _load_geometry(root, torch)
    else:
        vertices = torch.from_numpy(prepared_case['geometry']['verts']).float().contiguous()
        faces = torch.from_numpy(prepared_case['geometry']['faces']).long().contiguous()
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("geometry must contain verts[N,3] and faces[M,3]")
    if prepared_case is None:
        rgba = image.open(required["condition_rgba.png"]).convert("RGBA")
        albedo, mra = image.open(required["albedo.png"]).convert("RGB"), image.open(required["mra.png"]).convert("RGB")
    else:
        rgba = image.fromarray(prepared_case['rgba']).convert('RGBA')
        albedo, mra = (image.fromarray(prepared_case[k]).convert('RGB') for k in ('albedo','mra'))
    if rgba.size[0] != rgba.size[1]:
        raise ValueError("condition_rgba.png must be square")
    if albedo.size != (RESOLUTION, RESOLUTION) or mra.size != (RESOLUTION, RESOLUTION):
        raise ValueError("albedo.png and mra.png must be 1024 by 1024 RGB maps")
    try:
        camera = dict(prepared_case["camera"]) if prepared_case is not None else json.loads(required["camera.json"].read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError("camera.json must be valid JSON") from error
    if "camera_angle_x" not in camera or "distance" not in camera:
        raise ValueError("camera.json must provide canonical camera_angle_x and distance")
    image_depth = None
    if (prepared_case is not None and prepared_case.get("image_depth") is not None) or (prepared_case is None and (root / "image_depth.npy").is_file()):
        import numpy as np
        raw = prepared_case["image_depth"] if prepared_case is not None else np.load(root / "image_depth.npy", allow_pickle=False)
        if raw.shape != rgba.size[::-1]:
            raise ValueError("image_depth.npy must match the condition_rgba.png pixel grid")
        if raw.dtype.kind not in "fiu":
            raise ValueError("image_depth.npy must contain numeric camera-z depths")
        raw = raw.astype(np.float32)
        raw[~np.isfinite(raw) | (raw <= 0)] = np.nan
        image_depth = np.asarray(image.fromarray(raw).resize((RESOLUTION, RESOLUTION), image.Resampling.NEAREST), dtype=np.float32)
    if os.environ.get('SUPRA_TEX_AUDIT_ARRAYS') == '1':
        import numpy as np, hashlib
        arrays = dict(vertices=vertices.numpy(), faces=faces.numpy(), rgba=np.asarray(rgba),
                      albedo=np.asarray(albedo), mra=np.asarray(mra))
        if image_depth is not None: arrays['image_depth'] = image_depth
        audit = {k: dict(shape=list(v.shape), dtype=v.dtype.str, sha256=hashlib.sha256(v.tobytes()).hexdigest()) for k,v in arrays.items()}
        audit['camera'] = camera
        (root.parent.parent/'handoff_audit.json').write_text(json.dumps(audit,indent=2))
    if remove_floaters:
        import numpy as np
        from .geometry_cleanup import remove_floaters as clean
        vertices, faces, report = clean(vertices, faces, camera, np.asarray(rgba.getchannel("A")))
        vertices, faces = vertices.contiguous(), faces.contiguous()
        print(f"Floaters: removed {report['removed_components']} of {report['components']} components "
              f"({report['removed_faces']} of {report['faces']} faces)", flush=True)
    return {"vertices": vertices, "faces": faces, "rgba": rgba, "albedo": albedo, "mra": mra, "camera": camera,
            "image_depth": image_depth}


def _runtime() -> dict[str, Any]:
    from .runtime import configure_inference_runtime
    configure_inference_runtime()
    from .kernel_config import configure_sparse_kernels
    kernel_config = configure_sparse_kernels()
    if kernel_config["enabled"]:
        print(f"Sparse kernels: {kernel_config['preset']}", flush=True)
    import numpy as np
    import o_voxel
    import torch
    import torch.nn.functional as F
    import utils3d
    from PIL import Image, ImageFilter
    from supratex import models
    from supratex.modules import sparse
    from supratex.representations import MeshWithVoxel
    from .mesh_export import to_glb
    return locals()


def _camera(spec: Mapping[str, Any], device: str, torch: Any, utils3d: Any) -> tuple[Any, Any]:
    if "extrinsic" in spec and ("projection_intrinsic" in spec or "intrinsic" in spec):
        intrinsic = spec.get("projection_intrinsic", spec.get("intrinsic"))
        external, projection = torch.as_tensor(spec["extrinsic"], dtype=torch.float32, device=device), torch.as_tensor(intrinsic, dtype=torch.float32, device=device)
        if external.shape != (4, 4) or projection.shape != (3, 3): raise ValueError("camera matrices must be 4x4 and 3x3")
        return external, projection
    if "distance" not in spec or "camera_angle_x" not in spec: raise ValueError("camera must supply distance and camera_angle_x")
    eye = torch.tensor([0., 0., float(spec["distance"]) * float(spec.get("mesh_scale", 1.0))], device=device)
    return utils3d.torch.extrinsics_look_at(eye, torch.zeros(3, device=device), torch.tensor([0., 1., 0.], device=device)), utils3d.torch.intrinsics_from_fov_xy(torch.tensor(float(spec["camera_angle_x"]), device=device), torch.tensor(float(spec["camera_angle_x"]), device=device))


def _shape(vertices: Any, faces: Any, encoder: Any, runtime: Mapping[str, Any], device: str, options=None) -> tuple[Any, Any]:
    options = options or load_options()
    RESOLUTION = options.completion.resolution
    LATENT_RESOLUTION = RESOLUTION // 16
    torch, o_voxel, sparse = runtime["torch"], runtime["o_voxel"], runtime["sparse"]
    indices, dual_vertices, intersected = voxelizer.convert(runtime, enabled=options.runtime.ordered_cpu_voxel, backend=options.runtime.voxel_backend, device=device, vertices=vertices, faces=faces, grid_size=RESOLUTION, aabb=[[-.5, -.5, -.5], [.5, .5, .5]], face_weight=1., boundary_weight=.2, regularization_weight=1e-2, timing=False)
    offsets = (dual_vertices.float() * RESOLUTION - indices.float()).clamp(0, 1)
    coords = torch.cat((torch.zeros_like(indices[:, :1]), indices), dim=1).int().to(device)
    vertices_sparse = sparse.SparseTensor(offsets.to(device), coords)
    with torch.no_grad(): latent = encoder(vertices_sparse, vertices_sparse.replace(intersected.bool().to(device)))
    return latent, sparse.SparseTensor(torch.zeros(coords.shape[0], 6, device=device), coords)


ALIGNMENT_WARNING_IOU = .9


def _alignment_report(uv: Any, alpha: Any, admission: Mapping[str, int], np: Any, image: Any, image_filter: Any, options=None) -> dict[str, float]:
    """Compare the projected geometry silhouette with the image foreground and print the result."""
    options = options or load_options()
    RESOLUTION = options.completion.resolution
    LATENT_RESOLUTION = RESOLUTION // 16
    pixels = (uv.detach().cpu().numpy() * RESOLUTION).astype(np.int64)
    inside = (pixels >= 0).all(1) & (pixels < RESOLUTION).all(1)
    splat = np.zeros((RESOLUTION, RESOLUTION), dtype=np.uint8)
    splat[pixels[inside, 1], pixels[inside, 0]] = 255
    # Surface cells project to about one pixel each; a 3x3 closing fills the gaps.
    silhouette = np.asarray(image.fromarray(splat).filter(image_filter.MaxFilter(3)).filter(image_filter.MinFilter(3))) > 0
    foreground = np.asarray(image.fromarray(alpha).resize((RESOLUTION, RESOLUTION), image.Resampling.NEAREST)) > 127
    overlap = float((silhouette & foreground).sum())
    report = {"silhouette_iou": overlap / max(float((silhouette | foreground).sum()), 1.),
              "geometry_inside_image": overlap / max(float(silhouette.sum()), 1.),
              "image_covered_by_geometry": overlap / max(float(foreground.sum()), 1.), **admission}
    rejected = [f"missed geometry {admission['trusted_rays'] - admission['first_hits']}",
                f"depth edge {admission['rejected_depth_edge']}"]
    rejected += [f"{label} {admission[key]}" for key, label in (("rejected_silhouette", "silhouette margin"),
                                                                ("rejected_grazing", "grazing"),
                                                                ("rejected_image_depth", "image-depth mismatch")) if admission.get(key)]
    print(f"Observation: silhouette IoU {report['silhouette_iou']:.3f} "
          f"(geometry inside image {report['geometry_inside_image']:.3f}, image covered {report['image_covered_by_geometry']:.3f}); "
          f"admitted {admission['admitted']} of {admission['trusted_rays']} trusted pixels ({', '.join(rejected)})", flush=True)
    if report["silhouette_iou"] < ALIGNMENT_WARNING_IOU:
        print(f"Warning: the image and geometry silhouettes disagree (IoU {report['silhouette_iou']:.3f} < "
              f"{ALIGNMENT_WARNING_IOU}); mismatched regions rely on completion rather than the image.", flush=True)
    return report


def _source_footprint_safe(keep: Any, grid: Any, runtime: Mapping[str, Any], device: str) -> Any:
    """Reject material samples with nonzero weight in a depth-mismatch pixel.

    Use the actual material-sampling grid and interpolation conventions, rather
    than a separately rounded CPU projection of voxel centres.
    """
    torch, F, np = runtime["torch"], runtime["F"], runtime["np"]
    unsafe = torch.from_numpy(np.asarray(~keep, dtype=np.float32)).to(device)[None, None]
    contribution = F.grid_sample(unsafe, grid, mode="bilinear", align_corners=False,
                                 padding_mode="border")[0, 0, 0]
    return contribution <= 1e-6


def _partial(surface: Any, shape: Any, case: Mapping[str, Any], external: Any, projection: Any, encoder: Any, normalization: Mapping[str, Any], runtime: Mapping[str, Any], device: str, options=None) -> tuple[Any, dict[str, Any]]:
    """Encode observations and return the depth-gate handoff for front refine."""
    options = options or load_options()
    RESOLUTION = options.completion.resolution
    LATENT_RESOLUTION = RESOLUTION // 16
    torch, F, np, image, image_filter, sparse = runtime["torch"], runtime["F"], runtime["np"], runtime["Image"], runtime["ImageFilter"], runtime["sparse"]
    coords = surface.coords[:, 1:].long(); points = (coords.float() + .5) / RESOLUTION - .5
    camera = (torch.cat((points, torch.ones_like(points[:, :1])), dim=1) @ external.T)[:, :3]
    uvw = camera @ projection.T; uv = uvw[:, :2] / uvw[:, 2:3].clamp(min=1e-8)
    grid = torch.stack((uv[:, 0] * 2 - 1, uv[:, 1] * 2 - 1), dim=1).view(1, 1, -1, 2)
    def sampled(source: Any) -> Any:
        data = np.asarray(source.convert("RGB").resize((RESOLUTION, RESOLUTION), image.Resampling.LANCZOS), dtype=np.float32).copy() / 255.
        return F.grid_sample(torch.from_numpy(data).permute(2, 0, 1).to(device)[None], grid, mode="bilinear", align_corners=False, padding_mode="border")[0, :, 0].T.clamp(0, 1)
    alpha = np.asarray(case["rgba"].getchannel("A"), dtype=np.uint8)
    mask = image.fromarray(np.where(alpha >= 254, 255, 0).astype(np.uint8)).resize((RESOLUTION, RESOLUTION), image.Resampling.NEAREST).filter(image_filter.MinFilter(5))
    trusted = torch.from_numpy(np.asarray(mask, dtype=np.uint8).copy() == 255)
    bits, ordered, order = native_observation.build_occupancy_index(coords, options=options)
    admission: dict[str, Any] = {}
    depth_gate: dict[str, Any] = {}
    completion_metadata: dict[str, Any] = {}
    case = dict(case)
    if case.get("image_depth") is not None and case["image_depth"].shape != (RESOLUTION, RESOLUTION):
        case["image_depth"] = np.asarray(image.fromarray(case["image_depth"]).resize((RESOLUTION, RESOLUTION), image.Resampling.NEAREST), dtype=np.float32)
    if case.get("image_depth") is None:
        owners = native_observation.pixel_first_occupied(dict(case["camera"]), bits, trusted, stats=admission, options=options)
    else:
        owners = native_observation.pixel_first_occupied(dict(case["camera"]), bits, trusted, stats=admission,
                                                         image_depth=case["image_depth"], depth_gate_out=depth_gate, options=options)
    _alignment_report(uv, alpha, admission, np, image, image_filter, options=options)
    if admission.get("image_depth"):
        diagnostic = admission["image_depth"]
        detail = f" ({diagnostic['reason']})" if diagnostic.get("reason") else ""
        print(f"Image depth gate: {diagnostic['status']}{detail}; "
              f"{diagnostic['valid_pixels']} paired depth pixels, "
              f"{diagnostic['rejected_pixels']} mismatch pixels", flush=True)
    visible = native_observation.owner_rows(coords, owners, ordered, order, options=options)
    if "keep_mask" in depth_gate:
        depth_keep = np.asarray(depth_gate["keep_mask"], dtype=bool)
        safe = _source_footprint_safe(depth_keep, grid, runtime, device)
        admission["rejected_image_depth_footprint_owners"] = int((visible & ~safe).sum())
        visible &= safe
        admission["observed_voxels"] = int(visible.sum())
        completion_metadata = {"observation_keep": depth_keep, "observation_admission": admission}
        print(f"Observation image depth: excluded {admission['rejected_image_depth_footprint_owners']} "
              f"additional voxel samples crossing the mismatch mask; {admission['observed_voxels']} observed voxels", flush=True)
    if not bool(visible.any()): raise RuntimeError("the trusted alpha gate leaves no observed material surface")
    with torch.no_grad():
        observation = native_observation.encode_partial(encoder, coords, visible, sampled(case["albedo"]), sampled(case["mra"]), shape.coords[:, 1:], dict(normalization), sparse, device, options=options)
    return observation, completion_metadata


def _export(output: Path, representation: Any, texture_size: int, decimation_target: int, texture_format: str, runtime: Mapping[str, Any], *, gutter: bool = False, low_vram: bool = False, options=None, prepared_scene=None) -> None:
    options = options or load_options()
    RESOLUTION = options.completion.resolution
    LATENT_RESOLUTION = RESOLUTION // 16
    if output.suffix.lower() != ".glb": raise ValueError("output must have a .glb suffix")
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(f".{output.name}.publish.lock")
    try:
        handle = lock.open("x")
    except FileExistsError as error:
        raise FileExistsError(f"another process is publishing {output}") from error
    handle.close()
    if output.exists():
        lock.unlink(missing_ok=True)
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    temporary = output.with_name(f".{output.stem}.tmp.{os.getpid()}.glb")
    try:
        scene = prepared_scene
        if scene is None:
            scene = runtime["to_glb"](vertices=representation.vertices, faces=representation.faces, attr_volume=representation.attrs, coords=representation.coords, attr_layout=LAYOUT, grid_size=RESOLUTION, remesh_resolution=options.export.remesh_resolution, aabb=[[-.5, -.5, -.5], [.5, .5, .5]], decimation_target=decimation_target, texture_size=texture_size, remesh=True, remesh_band=1, remesh_project=0, use_tqdm=True, optimization=options.optimization, **({"low_vram": True} if low_vram else {}))
        if gutter:
            from .gutter import apply_gutter
            print(f"Gutter postprocess: {apply_gutter(scene)}", flush=True)
        scene.apply_transform(runtime["np"].asarray([[-1, 0, 0, 0], [0, 0, -1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=runtime["np"].float64))
        if options.optimization == 'sprint' and texture_format == 'png':
            from supratex.optimizations.sprint_glb import glb_bytes
            temporary.write_bytes(glb_bytes(scene))
        else:
            scene.export(str(temporary), extension_webp=texture_format == "webp")
        if output.exists():
            raise FileExistsError(f"refusing to overwrite existing output: {output}")
        os.replace(temporary, output)
        (output.parent/"export_grid.json").write_text(json.dumps(dict(geometry_resolution=options.geometry.resolution, material_resolution=RESOLUTION, remesh_resolution=options.remesh_resolution, texture_size=texture_size), indent=2))
    finally:
        temporary.unlink(missing_ok=True)
        lock.unlink(missing_ok=True)


def _stage_sparse(value: Any, device: str, *, keep_topology: bool = False) -> Any:
    """Transfer sparse data without retaining backend caches on its old device.

    SparseTensor.to()/cpu() share spatial/backend caches. Encoder subdivision
    maps are semantic: the decoders use them to reproduce the input surface,
    overriding predicted subdivisions. Preserve those maps when requested;
    convolution and attention caches are safe to recompute on the new device.
    """
    def transfer(item: Any) -> Any:
        if isinstance(item, dict):
            return {key: transfer(child) for key, child in item.items()}
        if isinstance(item, (list, tuple)):
            return type(item)(transfer(child) for child in item)
        if hasattr(item, "detach") and hasattr(item, "to"):
            return item.detach().to(device)
        return item
    staged = type(value)(value.feats.detach().to(device), value.coords.detach().to(device),
                         shape=value._shape, scale=value._scale)
    if keep_topology:
        staged._spatial_cache = {
            scale: {name: transfer(item) for name, item in cache.items()
                    if name.startswith(("channel2spatial_", "upsample_")) or name == "shape"}
            for scale, cache in value._spatial_cache.items()
        }
    return staged


@contextmanager
def _completion_stage(model: Any, torch: Any, device: str, *, layer_offload: bool = False):
    """Own one model's residency, including cleanup after failed inference."""
    previous = getattr(model, "low_vram", False)
    try:
        if layer_offload:
            model.low_vram = True
        else:
            model.to(device)
        model.eval()
        with torch.no_grad():
            yield model
    finally:
        model.to("cpu")
        if layer_offload:
            model.low_vram = previous
        torch.cuda.empty_cache()


def _run_completion_low_vram(*, case: Mapping[str, Any], back_case: Mapping[str, Any] | None,
                             ckpts: Path, config: Mapping[str, Any], dataset: Mapping[str, Any],
                             checkpoint_path: Path, partial_stats: Mapping[str, Any], resolved: Any,
                             runtime: Mapping[str, Any], device: str, seed: int, output: str | Path,
                             texture_size: int, decimation_target: int, texture_format: str, gutter: bool, options=None) -> dict[str, Any]:
    """Serialize completion stages and keep only their CPU handoffs alive."""
    options = options or load_options()
    RESOLUTION = options.completion.resolution
    LATENT_RESOLUTION = RESOLUTION // 16
    torch, models = runtime["torch"], runtime["models"]
    print("Completion low VRAM: sequential models, CPU handoffs, decoder layer offload", flush=True)
    shape_encoder = _load_vae(models, _stem(ckpts / "shape_enc_next_dc_f16c32_fp16", "shape encoder"))
    with _completion_stage(shape_encoder, torch, device):
        shape, surface = _shape(case["vertices"], case["faces"], shape_encoder, runtime, device, options=options)
        shape_cpu = _stage_sparse(shape, "cpu", keep_topology=True)
        shape = _stage_sparse(shape, device)
    del shape_encoder
    texture_encoder = _load_vae(models, _stem(ckpts / "tex_enc_next_dc_f16c32_fp16", "material encoder"))
    with _completion_stage(texture_encoder, torch, device):
        if back_case is None:
            external, projection = _camera(case["camera"], device, torch, runtime["utils3d"])
            observation, completion_metadata = _partial(surface, shape, case, external, projection, texture_encoder, partial_stats, runtime, device, options=options)
            del external, projection
        else:
            from .dual_view import encode_two_views
            observation, completion_metadata = encode_two_views(surface, shape, case, back_case, texture_encoder,
                                                       partial_stats, runtime, device)
    del texture_encoder, surface
    torch.cuda.empty_cache()

    from supratex.pipelines.observation_guided_completion import build_completion_model, sample_material_latents
    state = load_completion_state_dict(checkpoint_path, torch_module=torch)
    model = build_completion_model(config, state, assign_weights=True)
    model.resolution = RESOLUTION // 16
    del state
    with _completion_stage(model, torch, device):
        shape_condition = shape.replace(feats=(shape.feats - torch.as_tensor(dataset["shape_slat_normalization"]["mean"], device=device)[None]) / torch.as_tensor(dataset["shape_slat_normalization"]["std"], device=device)[None])
        noise = shape.replace(feats=torch.randn((shape.coords.shape[0], 32), generator=torch.Generator(device=device).manual_seed(int(seed)), device=device))
        print("Observation cache: disabled (low VRAM)", flush=True)
        sampled = sample_material_latents(model, noise, concat_cond=shape_condition, partial_z_obs=observation, steps=options.completion.steps, rescale_t=3., sigma_min=1e-5, use_observation_cache=False).samples
        if not torch.equal(sampled.coords, noise.coords) or sampled.feats.shape != noise.feats.shape:
            raise RuntimeError("material sampler changed sparse support or feature shape")
        generated = shape.replace(feats=sampled.feats.float() * torch.as_tensor(dataset["pbr_slat_normalization"]["std"], device=device)[None] + torch.as_tensor(dataset["pbr_slat_normalization"]["mean"], device=device)[None])
        generated_cpu = _stage_sparse(generated, "cpu")
    del model, shape, shape_condition, noise, sampled, generated, observation
    torch.cuda.empty_cache()

    # Reuse the encoder's exact support in both decoders. Do not carry GPU
    # convolution caches or the unused decoded mesh into material decoding.
    shape_decoder = _load_vae(models, _stem(resolved(dataset["pretrained_shape_slat_dec"]), "shape decoder"))
    shape_decoder.set_resolution(RESOLUTION)
    with _completion_stage(shape_decoder, torch, device, layer_offload=True):
        shape = _stage_sparse(shape_cpu, device, keep_topology=True)
        decoded_shape, guide = shape_decoder(shape, return_subs=True, return_mesh=False)
        guide_cpu = [_stage_sparse(value, "cpu") for value in guide]
    del shape_decoder, shape, decoded_shape, guide
    generated_cpu._spatial_cache = shape_cpu._spatial_cache
    del shape_cpu
    torch.cuda.empty_cache()

    material_decoder = _load_vae(models, _stem(resolved(dataset["pretrained_pbr_slat_dec"]), "material decoder"))
    with _completion_stage(material_decoder, torch, device, layer_offload=True):
        generated = _stage_sparse(generated_cpu, device, keep_topology=True)
        guide = [_stage_sparse(value, device) for value in guide_cpu]
        decoded = material_decoder(generated, guide_subs=guide) * .5 + .5
        if decoded.feats.shape[1] != 6: raise RuntimeError("material decoder must emit six PBR channels")
        decoded_cpu = _stage_sparse(decoded, "cpu")
    del material_decoder, generated, generated_cpu, guide, guide_cpu, decoded
    torch.cuda.empty_cache()
    representation = runtime["MeshWithVoxel"](case["vertices"], case["faces"], [-.5, -.5, -.5], 1. / RESOLUTION, decoded_cpu.coords[:, 1:].int(), decoded_cpu.feats.float().clamp(0, 1), torch.Size([1, 6, RESOLUTION, RESOLUTION, RESOLUTION]), layout=LAYOUT)
    del decoded_cpu
    _export(Path(output), representation, texture_size, decimation_target, texture_format, runtime, gutter=gutter, low_vram=True, options=options)
    completion_metadata["voxelizer"] = voxelizer.status()
    return completion_metadata


def _run_completion(*, input_dir: str | Path, output: str | Path, model_config: str | Path, checkpoint: str | Path, trellis_root: str | Path, seed: int = 42, device: str = "cuda", texture_size: int = 4096, decimation_target: int = 500000, texture_format: str = "png", gutter: bool = False, back_case: Mapping[str, Any] | None = None, remove_floaters: bool = False, options=None, prepared_case=None) -> dict[str, Any]:
    """Complete PBR texture from public input maps and write one new GLB."""
    options = options or load_options()
    RESOLUTION = options.completion.resolution
    LATENT_RESOLUTION = RESOLUTION // 16
    if device != "cuda": raise ValueError("public material completion currently requires device='cuda'")
    if texture_size <= 0 or decimation_target <= 0 or texture_format not in {"png", "webp"}: raise ValueError("invalid GLB export settings")
    config, dataset, checkpoint_path, partial_stats = validate_completion_artifacts(model_config, checkpoint, trellis_root)
    decoder_stems = completion_decoder_stems(config, dataset, model_config, trellis_root)
    decoder_paths = {dataset[key]: path for key, path in decoder_stems.items()}
    def resolved(value: str) -> Path:
        return decoder_paths[value]
    runtime = _runtime(); torch, models = runtime["torch"], runtime["models"]
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is unavailable")
    case = _load_case(input_dir, torch, runtime["Image"], remove_floaters, prepared_case=prepared_case); ckpts = _completion_vae_root(trellis_root)
    if back_case is not None and (case.get("image_depth") is not None or back_case.get("image_depth") is not None):
        raise ValueError("image_depth.npy consistency gating currently supports single-view completion only; "
                         "remove it or prepare the front view with --no-image-depth")
    if os.environ.get("SUPRATEX_LOW_VRAM", "0") == "1":
        return _run_completion_low_vram(case=case, back_case=back_case, ckpts=ckpts, config=config,
                                        dataset=dataset, checkpoint_path=checkpoint_path, partial_stats=partial_stats,
                                        resolved=resolved, runtime=runtime, device=device, seed=seed, output=output,
                                        texture_size=texture_size, decimation_target=decimation_target,
                                        texture_format=texture_format, gutter=gutter, options=options)
    from .export_overlap import ExportOverlap
    with ExportOverlap(case, options) as export_job:
        shape_encoder = _load_vae(models, _stem(ckpts / "shape_enc_next_dc_f16c32_fp16", "shape encoder")).to(device).eval()
        texture_encoder = _load_vae(models, _stem(ckpts / "tex_enc_next_dc_f16c32_fp16", "material encoder")).to(device).eval()
        external, projection = _camera(case["camera"], device, torch, runtime["utils3d"])
        shape, surface = _shape(case["vertices"], case["faces"], shape_encoder, runtime, device, options=options)
        if not options.runtime.gpu_resident:
            shape_encoder.to("cpu"); torch.cuda.empty_cache()
        if back_case is None:
            observation, completion_metadata = _partial(surface, shape, case, external, projection, texture_encoder, partial_stats, runtime, device, options=options)
        else:
            from .dual_view import encode_two_views
            observation, completion_metadata = encode_two_views(surface, shape, case, back_case, texture_encoder,
                                                       partial_stats, runtime, device)
        if not options.runtime.gpu_resident:
            texture_encoder.to("cpu"); torch.cuda.empty_cache()
        from supratex.pipelines.observation_guided_completion import build_completion_model, sample_material_latents
        state = load_completion_state_dict(checkpoint_path, torch_module=torch)
        model = build_completion_model(config, state, assign_weights=True).to(device).eval()
        model.resolution = RESOLUTION // 16
        del state
        shape_condition = shape.replace(feats=(shape.feats - torch.as_tensor(dataset["shape_slat_normalization"]["mean"], device=device)[None]) / torch.as_tensor(dataset["shape_slat_normalization"]["std"], device=device)[None])
        noise = shape.replace(feats=torch.randn((shape.coords.shape[0], 32), generator=torch.Generator(device=device).manual_seed(int(seed)), device=device))
        # Cache fixed observation work within this sample only. Retain ample room
        # for attention activations; low-memory devices keep the uncached path.
        cache_bytes = 2 * (len(model.blocks) + len(model.refiners)) * observation.feats.shape[0] * model.model_channels * 2
        free_bytes, _ = torch.cuda.mem_get_info(noise.feats.device)
        use_cache = free_bytes >= cache_bytes * 1.25 + 8 * 1024 ** 3
        print(f"Observation cache: {'enabled' if use_cache else 'disabled (memory headroom)'}", flush=True)
        sampled = sample_material_latents(model, noise, concat_cond=shape_condition, partial_z_obs=observation, steps=options.completion.steps, rescale_t=3., sigma_min=1e-5, use_observation_cache=use_cache).samples
        if not torch.equal(sampled.coords, noise.coords) or sampled.feats.shape != noise.feats.shape:
            raise RuntimeError("material sampler changed sparse support or feature shape")
        generated = shape.replace(feats=sampled.feats.float() * torch.as_tensor(dataset["pbr_slat_normalization"]["std"], device=device)[None] + torch.as_tensor(dataset["pbr_slat_normalization"]["mean"], device=device)[None])
        if not options.runtime.gpu_resident:
            model.to("cpu"); torch.cuda.empty_cache()
        shape_stem, material_stem = _stem(resolved(dataset["pretrained_shape_slat_dec"]), "shape decoder"), _stem(resolved(dataset["pretrained_pbr_slat_dec"]), "material decoder")
        shape_decoder, material_decoder = _load_vae(models, shape_stem).to(device).eval(), _load_vae(models, material_stem).to(device).eval()
        shape_decoder.set_resolution(RESOLUTION)
        with torch.no_grad(): _, guide = shape_decoder(shape, return_subs=True, **({'return_mesh': False} if options.optimization == 'sprint' else {})); decoded = material_decoder(generated, guide_subs=guide) * .5 + .5
        if decoded.feats.shape[1] != 6: raise RuntimeError("material decoder must emit six PBR channels")
        representation = runtime["MeshWithVoxel"](case["vertices"].to(device), case["faces"].to(device), [-.5, -.5, -.5], 1. / RESOLUTION, decoded.coords[:, 1:].int(), decoded.feats.float().clamp(0, 1), torch.Size([1, 6, RESOLUTION, RESOLUTION, RESOLUTION]), layout=LAYOUT)
        if export_job.enabled:
            export_job.write(representation, output, gutter)
        else:
            _export(Path(output), representation, texture_size, decimation_target, texture_format, runtime, gutter=gutter, options=options)
        completion_metadata["voxelizer"] = voxelizer.status()
        return completion_metadata


def _require_reprojection_atlas(texture_size: int, texture_format: str) -> None:
    from supratex.pipeline_config import REFINE_ATLAS
    if {"texture_size": texture_size, "texture_format": texture_format} != REFINE_ATLAS:
        raise ValueError("--refine and --dual-view require a 4096 PNG atlas")


def _publish(final: Path, output: Path, tag: str) -> None:
    """Copy a finished mesh to ``output`` without replacing another writer's file."""
    import shutil
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{tag}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as target, final.open("rb") as source:
            shutil.copyfileobj(source, target)
        try:
            os.link(temporary, output)
        except OSError as error:
            # Some shared filesystems do not implement hard links. Keep the
            # no-overwrite contract; API consumers read only after completion.
            import errno
            if error.errno not in {errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV, errno.ENOSYS}:
                raise
            created = None
            try:
                with output.open("xb") as target, temporary.open("rb") as source:
                    created = os.fstat(target.fileno())
                    shutil.copyfileobj(source, target)
                    target.flush()
                    os.fsync(target.fileno())
            except BaseException:
                if created is not None:
                    try:
                        current = output.stat()
                        if (current.st_dev, current.st_ino) == (created.st_dev, created.st_ino):
                            output.unlink()
                    except FileNotFoundError:
                        pass
                raise
    finally:
        temporary.unlink(missing_ok=True)


def _publish_unrefined(native: Path, output: Path, gutter: bool, error: Exception) -> None:
    """Publish the completed mesh without refinement after a refinement failure."""
    print(f"WARNING: texture refinement failed and was skipped ({type(error).__name__}: {error}); "
          f"writing the unrefined result to {output}", file=sys.stderr, flush=True)
    if not gutter:
        _publish(native, output, "unrefined")
        return
    # Refinement normally supplies the gutter; apply the export-time one instead.
    import tempfile
    import trimesh
    from .gutter import apply_gutter
    scene = trimesh.load(native, force="scene")
    for mesh in scene.geometry.values():
        apply_gutter(mesh)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        padded = Path(directory) / "mesh.glb"
        scene.export(str(padded))
        _publish(padded, output, "unrefined")


def _stage_refine_observation(prepared_case, destination):
    """Persist only small observation maps required by the existing refine workers.

    Geometry, depth admission and completion continue using the original arrays.
    No mesh/voxel tensor file roundtrip is introduced.
    """
    from PIL import Image
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for key, name, mode in (("rgba", "condition_rgba.png", "RGBA"),
                            ("albedo", "albedo.png", "RGB"), ("mra", "mra.png", "RGB")):
        Image.fromarray(prepared_case[key]).convert(mode).save(destination / name)
    (destination / "camera.json").write_text(json.dumps(prepared_case["camera"]), encoding="utf-8")
    # run_front_view derives condition_rgb by the same alpha premultiplication
    # as the file frontend, and preserves the source RGBA/albedo/MRA bytes.
    return destination


def _run_front_reprojection(arguments: dict[str, Any], work_dir: str | Path | None) -> None:
    """Complete one view, then reproject its reference observation into the atlas."""
    from .dual_view import digest, write_json

    output = Path(arguments["output"]).expanduser().resolve()
    work = Path(work_dir).expanduser().resolve() if work_dir else output.with_name(output.stem + "_refine")
    if output.suffix.lower() != ".glb":
        raise ValueError("output must have a .glb suffix")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    if work.exists():
        raise FileExistsError(f"--refine work directory must be new: {work}")
    _require_reprojection_atlas(arguments["texture_size"], arguments["texture_format"])
    source = Path(arguments["input_dir"]).expanduser().resolve()
    work.mkdir(parents=True)
    # Reprojection always ends with its observation-guided one-texel gutter, so
    # the export-time nearest-color gutter (--gutter) is not applied first.
    receipt = {"profile": "supratex.front_refinement", "view": "front", "status": "running", "stage": "texture",
               "input": str(source), "output": str(output), "seed": arguments["seed"],
               "decimation_target": arguments["decimation_target"], "gutter": "continuous (reprojection)",
               "checkpoint": str(Path(arguments["checkpoint"]).expanduser().resolve()),
               "model_config": str(Path(arguments["model_config"]).expanduser().resolve())}
    import time
    started = time.perf_counter()
    timings = {"transport": "unix_arrays" if arguments.get("prepared_case") is not None else "files"}
    receipt["timing"] = timings
    write_json(work / "receipt.json", receipt)
    try:
        if arguments.get("prepared_case") is not None:
            source = _stage_refine_observation(arguments["prepared_case"], work / "observation")
        timings["observation_handoff_seconds"] = time.perf_counter() - started
        receipt["refine_input"] = str(source)
        completion_started = time.perf_counter()
        native = work / "preds/mesh.glb"
        completion = _run_completion(**{**arguments, "input_dir": source, "output": native, "gutter": False})
        timings["completion_export_seconds"] = time.perf_counter() - completion_started
        cleanup_started = time.perf_counter()
        # Reprojection runs in separate CUDA workers; release cached blocks first.
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
        receipt.update(stage="reprojection", native_mesh=str(native), native_mesh_sha256=digest(native))
        write_json(work / "receipt.json", receipt)
        from .reprojection import run_front_view
        timings["pre_refine_cleanup_seconds"] = time.perf_counter() - cleanup_started
        reprojection_started = time.perf_counter()
        try:
            keep = (completion or {}).get("observation_keep")
            if keep is None:
                final = run_front_view(native, source, work / "reproject")
            else:
                receipt["image_depth_admission"] = completion.get("observation_admission", {})
                receipt["reprojection_excluded_source_pixels"] = int((~keep).sum())
                final = run_front_view(native, source, work / "reproject", keep=keep)
        except Exception as error:
            timings["refine_seconds"] = time.perf_counter() - reprojection_started
            _publish_unrefined(native, output, arguments["gutter"], error)
            timings["total_seconds"] = time.perf_counter() - started
            receipt.update(status="valid", stage="complete", refine="skipped",
                           refine_error=f"{type(error).__name__}: {error}", mesh=str(native),
                           gutter="export-time" if arguments["gutter"] else False,
                           output_sha256=digest(output))
            write_json(work / "receipt.json", receipt)
            return
        timings["refine_seconds"] = time.perf_counter() - reprojection_started
        publish_started = time.perf_counter()
        _publish(final, output, "reproject")
        timings["publish_seconds"] = time.perf_counter() - publish_started
        timings["total_seconds"] = time.perf_counter() - started
        receipt.update(status="valid", stage="complete", refine="applied", mesh=str(final),
                       output_sha256=digest(output))
        write_json(work / "receipt.json", receipt)
    except Exception as error:
        receipt.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(work / "receipt.json", receipt)
        raise


def run_completion(*, input_dir: str | Path, output: str | Path, model_config: str | Path,
                   checkpoint: str | Path, trellis_root: str | Path, seed: int = 42,
                   device: str = "cuda", texture_size: int = 4096,
                   decimation_target: int = 500000, texture_format: str = "png", gutter: bool = False,
                   back_view_dir: str | Path | None = None, work_dir: str | Path | None = None,
                   refine: bool = False, remove_floaters: bool = False, options=None, prepared_case=None) -> None:
    """Complete one view by default, optionally refining it, or publish a refined dual-view result."""
    if prepared_case is not None and back_view_dir is not None:
        raise ValueError("prepared arrays currently support single-view inference only")
    arguments = dict(prepared_case=prepared_case, input_dir=input_dir, output=output, model_config=model_config,
                     checkpoint=checkpoint, trellis_root=trellis_root, seed=seed, device=device,
                     texture_size=texture_size, decimation_target=decimation_target,
                     texture_format=texture_format, gutter=gutter, remove_floaters=remove_floaters, options=options or load_options())
    if back_view_dir is not None and any((Path(root) / "image_depth.npy").is_file()
                                         for root in (input_dir, back_view_dir)):
        raise ValueError("image_depth.npy consistency gating currently supports single-view completion only; "
                         "remove it or prepare the front view with --no-image-depth")
    # Dual-view refines both views itself, so --refine needs no separate pass there.
    if refine and back_view_dir is None:
        _run_front_reprojection(arguments, work_dir)
        return
    if back_view_dir is None:
        if work_dir is not None:
            raise ValueError("completion --work-dir is reserved for dual-view inference or --refine")
        _run_completion(**arguments)
        return
    from .dual_view import CAMERA_PROTOCOL, PROTOCOL, digest, load_back_case, write_json

    output = Path(output).expanduser().resolve()
    work = Path(work_dir).expanduser().resolve() if work_dir else output.with_name(output.stem + "_dual_view")
    if output.suffix.lower() != ".glb":
        raise ValueError("output must have a .glb suffix")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    if work.exists():
        raise FileExistsError(f"dual-view work directory must be new: {work}")
    _require_reprojection_atlas(texture_size, texture_format)
    front_root, back_root = Path(input_dir).expanduser().resolve(), Path(back_view_dir).expanduser().resolve()
    back = load_back_case(front_root, back_root)
    work.mkdir(parents=True)
    receipt = {"protocol": PROTOCOL, "camera_protocol": CAMERA_PROTOCOL, "view": "dual",
               "status": "running", "stage": "texture", "front_input": str(front_root),
               "back_input": str(back_root), "output": str(output),
               "back_view_review": back["back_view_review"],
               "review_changed_since_preparation": back["review_changed_since_preparation"],
               "checkpoint": str(Path(checkpoint).expanduser().resolve()),
               "model_config": str(Path(model_config).expanduser().resolve()),
               "seed": seed, "sampler": "Euler", "steps": (options or load_options()).completion.steps,
               "decimation_target": decimation_target, "gutter": "continuous (reprojection)",
               "geometry_sha256": digest(front_root / "geometry.pt"),
               "cameras_sha256": digest(back_root / "cameras.json"),
               "front_material_receipt_sha256": digest(front_root / "material_receipt.json"),
               "back_material_receipt_sha256": digest(back_root / "material_receipt.json")}
    write_json(work / "receipt.json", receipt)
    try:
        native = work / "preds/mesh.glb"
        # Reprojection ends with its observation-guided gutter, so skip the export-time one.
        arguments.update(input_dir=front_root, output=native, back_case=back, gutter=False)
        stats = _run_completion(**arguments)
        # Reprojection runs in separate CUDA workers. Release the completion
        # allocator's inactive blocks before those processes create contexts.
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
        write_json(work / "receipt_texture.json", {**receipt, "status": "success",
                   "dual_stats": stats, "sampling_calls": 1, "mesh": str(native), "mesh_sha256": digest(native)})
        receipt.update(stage="reprojection")
        write_json(work / "receipt.json", receipt)
        from .reprojection import run_dual_view, validate_dual_view
        try:
            final = run_dual_view(native, front_root, back_root, back["cameras"], work)
            validation = validate_dual_view(work, raise_on_invalid=True)
        except Exception as error:
            final, validation, refine_error = None, None, error
        # Model and reprojection work can be long-running. Revalidate the
        # original inputs and generation evidence before publishing the mesh.
        current_back = load_back_case(front_root, back_root)
        if current_back["back_view_review"] != receipt["back_view_review"]:
            raise RuntimeError("back-view review changed during dual-view completion; rerun with the current review")
        bindings = {"geometry_sha256": front_root / "geometry.pt",
                    "cameras_sha256": back_root / "cameras.json",
                    "front_material_receipt_sha256": front_root / "material_receipt.json",
                    "back_material_receipt_sha256": back_root / "material_receipt.json"}
        for key, path in bindings.items():
            if receipt[key] != digest(path):
                raise RuntimeError(f"input changed during dual-view completion: {key}")
        if final is None:
            _publish_unrefined(native, output, gutter, refine_error)
            receipt.update(status="valid", stage="complete", refine="skipped",
                           refine_error=f"{type(refine_error).__name__}: {refine_error}", mesh=str(native),
                           gutter="export-time" if gutter else False,
                           mesh_sha256=digest(native), output_sha256=digest(output), dual_stats=stats)
        else:
            _publish(final, output, "dual-view")
            receipt.update(status="valid", stage="complete", refine="applied", mesh=str(final),
                           mesh_sha256=digest(final), output_sha256=digest(output), dual_stats=stats,
                           postprocess_validation=validation, stitched_19_phase_checked=False)
        write_json(work / "receipt.json", receipt)
    except Exception as error:
        receipt.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(work / "receipt.json", receipt)
        raise
