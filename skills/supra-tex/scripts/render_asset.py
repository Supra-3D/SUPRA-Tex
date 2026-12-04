"""Render an actual SUPRA-Tex GLB inside Blender; no model weights required.

blender --background --python render_asset.py -- --input asset.glb
  --output-dir preview [--turntable] [--front-yaw 0]
Requires Blender with glTF import; video encoding additionally uses ffmpeg.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import bpy
from mathutils import Vector
import numpy as np


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input', required=True, type=Path)
parser.add_argument('--output-dir', required=True, type=Path)
parser.add_argument('--front-yaw', type=float, default=180, help='Display yaw in degrees; native output usually needs180, +Z-front delivery needs0')
parser.add_argument('--size', type=int, default=768)
parser.add_argument('--samples', type=int, default=16)
parser.add_argument('--focus-height', type=float, help='Optional focus target Z after display normalization')
parser.add_argument('--focus-scale', type=float, default=1.3)
parser.add_argument('--turntable', action='store_true')
parser.add_argument('--frames', type=int, default=120)
parser.add_argument('--fps', type=int, default=30)
args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
if args.size < 64 or args.size % 2 or min(args.samples, args.frames, args.fps) < 1 or args.focus_scale <= 0:
    parser.error('Use an even size>=64 and positive samples/frames/fps/focus-scale')
source, output = args.input.expanduser().resolve(), args.output_dir.expanduser().resolve()
if source.suffix.lower() != '.glb' or not source.is_file():
    parser.error('--input must be an existing GLB')
if output.exists() and (not output.is_dir() or any(output.iterdir())):
    parser.error('--output-dir must be absent or empty')
source_hash = digest(source)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=str(source))
meshes = [o for o in scene.objects if o.type == 'MESH' and len(o.data.vertices)]
if not meshes:
    raise RuntimeError('No mesh to render')

# Actual referenced vertices, not rotated local bounding-box corners.
bounds = []
for obj in meshes:
    local = np.empty(len(obj.data.vertices) * 3, dtype=np.float64)
    obj.data.vertices.foreach_get('co', local)
    local = local.reshape(-1, 3)
    indices = np.empty(len(obj.data.loops), dtype=np.int32)
    obj.data.loops.foreach_get('vertex_index', indices)
    if len(indices):
        local = local[np.unique(indices)]
    matrix = np.asarray(obj.matrix_world, dtype=np.float64)
    world = local @ matrix[:3, :3].T + matrix[:3, 3]
    bounds.append((world.min(axis=0), world.max(axis=0)))
low, high = np.min([b[0] for b in bounds], axis=0), np.max([b[1] for b in bounds], axis=0)
extent, center = high - low, (high + low) / 2
if not np.isfinite(extent).all() or max(extent) <= 1e-10:
    raise RuntimeError('Invalid or degenerate mesh bounds')
scale = 2 / max(extent)
original_roots = [o for o in scene.objects if o.parent is None]
pivot = bpy.data.objects.new('Preview yaw only', None)
normalization = bpy.data.objects.new('Preview normalization only', None)
scene.collection.objects.link(pivot)
scene.collection.objects.link(normalization)
normalization.parent = pivot
normalization.scale = (scale,) * 3
normalization.location = Vector(-center * scale)
pivot.rotation_euler.z = math.radians(args.front_yaw)
for obj in original_roots:
    obj.parent = normalization
bpy.context.view_layer.update()
output.mkdir(parents=True, exist_ok=True)

scene.render.engine = 'CYCLES'
scene.cycles.samples = args.samples
scene.cycles.use_denoising = True
scene.cycles.device = 'CPU'
try:
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for backend in ['OPTIX', 'CUDA', 'METAL', 'HIP']:
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            supported = [d for d in prefs.devices if d.type == backend]
            if supported:
                for device in prefs.devices:
                    device.use = device.type == backend
                scene.cycles.device = 'GPU'
                break
        except (TypeError, RuntimeError):
            continue
except (KeyError, AttributeError):
    pass
scene.render.resolution_x = scene.render.resolution_y = args.size
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'
try:
    scene.view_settings.view_transform = 'AgX'
except TypeError:
    scene.view_settings.view_transform = 'Standard'
world = bpy.data.worlds.new('Neutral preview studio')
scene.world = world
world.use_nodes = True
world.node_tree.nodes['Background'].inputs[0].default_value = (.12, .15, .20, 1)
world.node_tree.nodes['Background'].inputs[1].default_value = .5


def aim(obj, point):
    obj.rotation_euler = (Vector(point) - obj.location).to_track_quat('-Z', 'Y').to_euler()


def area(name, location, energy, size):
    data = bpy.data.lights.new(name, 'AREA')
    data.energy, data.shape, data.size = energy, 'DISK', size
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.location = location
    aim(obj, (0, 0, .1))
    return obj


area('Soft key', (-3, -4, 4), 500, 4)
area('Soft fill', (3, -2.5, 2), 350, 3)
area('Rear rim', (1, 2, 3.5), 550, 3)
bottom_z = float((low[2] - center[2]) * scale)
bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, bottom_z - .0005))
floor = bpy.context.object
floor.name = 'Display floor only'
material = bpy.data.materials.new('Neutral floor')
material.diffuse_color = (.055, .065, .085, 1)
material.use_nodes = True
material.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (.055, .065, .085, 1)
material.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = .8
floor.data.materials.append(material)
bpy.ops.object.camera_add()
camera = bpy.context.object
camera.data.type = 'ORTHO'
scene.camera = camera
full_scale = 1.18 * max(extent[2], math.hypot(extent[0], extent[1])) * scale


def view(yaw, focus=False):
    angle = math.radians(yaw)
    target = Vector((0, 0, args.focus_height if focus else 0))
    camera.data.ortho_scale = args.focus_scale if focus else full_scale
    camera.location = (math.sin(angle) * 6, -math.cos(angle) * 6, target.z + .4)
    aim(camera, target)


views = [('front', 0), ('threequarter', -30), ('other_threequarter', 30), ('side', 90), ('back', 180)]
for name, yaw in views:
    view(yaw)
    scene.render.filepath = str(output / (name + '.png'))
    bpy.ops.render.render(write_still=True)
if args.focus_height is not None:
    view(0, focus=True)
    scene.render.filepath = str(output / 'focus.png')
    bpy.ops.render.render(write_still=True)
floor.hide_render = True
underside = area('Underside inspection fill', (0, -1, -4), 400, 4)
camera.data.ortho_scale = full_scale
camera.location = (0, -.25, -6)
aim(camera, (0, 0, 0))
scene.render.filepath = str(output / 'bottom.png')
bpy.ops.render.render(write_still=True)
floor.hide_render = False
underside.hide_render = True

video = {'requested': args.turntable, 'status': 'not_requested'}
if args.turntable:
    for engine in ['BLENDER_EEVEE_NEXT', 'BLENDER_EEVEE']:
        try:
            scene.render.engine = engine
            break
        except TypeError:
            continue
    frames = output / 'frames'
    frames.mkdir()
    for frame in range(args.frames):
        view(360 * frame / args.frames)
        scene.render.filepath = str(frames / f'{frame:04d}.png')
        bpy.ops.render.render(write_still=True)
    video.update(frames=args.frames, fps=args.fps, duration_seconds=args.frames / args.fps,
                 engine=scene.render.engine, status='frames_only_ffmpeg_unavailable')
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg:
        movie = output / 'turntable.mp4'
        result = subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y',
                                 '-framerate', str(args.fps), '-i', str(frames / '%04d.png'),
                                 '-c:v', 'libx264', '-preset', 'fast', '-crf', '18',
                                 '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-an', str(movie)],
                                capture_output=True, text=True)
        if result.returncode == 0 and movie.is_file() and movie.stat().st_size:
            video.update(status='encoded', file=str(movie), sha256=digest(movie))
        else:
            video.update(status='encoding_failed', error=result.stderr[-2000:])
if digest(source) != source_hash:
    raise RuntimeError('Source GLB changed during rendering')
record = {'source_glb': str(source), 'source_sha256': source_hash, 'source_unchanged': True,
          'blender': bpy.app.version_string, 'display_transform_only': True,
          'mesh_or_texture_modified': False, 'source_bounds': [low.tolist(), high.tolist()],
          'bounds_method': 'referenced_world_vertices', 'front_yaw': args.front_yaw,
          'still_size': args.size, 'still_views': [n for n, _ in views] + ['bottom']
          + (['focus'] if args.focus_height is not None else []), 'video': video,
          'visual_quality': 'awaiting_actual_image_review'}
(output / 'render.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record, indent=2))
if args.turntable and video['status'] != 'encoded':
    raise SystemExit(2)
