"""Validated, immutable inference configuration; independent of model artifacts."""
from __future__ import annotations
from dataclasses import dataclass, asdict, fields, replace
import hashlib
import json
import os
from pathlib import Path

@dataclass(frozen=True)
class Geometry:
    resolution: int = 1536
    ss_steps: int = 12
    ss_model: str = "original"
    shape_steps: int = 12
    shape_hr_steps: int = 12

@dataclass(frozen=True)
class Completion:
    resolution: int = 1024
    steps: int = 25

@dataclass(frozen=True)
class Export:
    texture_size: int = 4096
    decimation_target: int = 500000
    texture_format: str = 'png'
    remesh_resolution: int | None = None  # None preserves the historical material-grid resolution.

@dataclass(frozen=True)
class Postprocess:
    refine: bool = True
    remove_floaters: bool = True

@dataclass(frozen=True)
class Runtime:
    gpu_resident: bool = False
    overlap_export: bool = False
    ipc_arrays: bool = False
    ordered_cpu_voxel: bool = False
    voxel_backend: str = "auto"

@dataclass(frozen=True)
class InferenceOptions:
    version: int = 1
    optimization: str = 'none'
    geometry: Geometry = Geometry()
    completion: Completion = Completion()
    export: Export = Export()
    postprocess: Postprocess = Postprocess()
    runtime: Runtime = Runtime()

    def to_dict(self):
        result = asdict(self)
        if self.export.remesh_resolution is None:
            result['export'].pop('remesh_resolution')  # Preserve old config digests and snapshots.
        return result

    @property
    def remesh_resolution(self):
        return self.export.remesh_resolution or self.completion.resolution

    def digest(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    def validate(self):
        if type(self.version) is not int or self.version != 1:
            raise ValueError('configuration version must be 1')
        if self.optimization not in ('none', 'sprint'):
            raise ValueError('optimization must be none or sprint')
        for obj in (self.geometry, self.completion, self.export):
            for f in fields(obj):
                if f.name in ('texture_format', 'ss_model', 'remesh_resolution'):
                    continue
                v = getattr(obj, f.name)
                if type(v) is not int or v <= 0:
                    raise ValueError(f'{type(obj).__name__}.{f.name} must be a positive integer')
        if self.geometry.ss_model not in ('original', 'sprint_distilled'):
            raise ValueError('geometry.ss_model must be original or sprint_distilled')
        if self.geometry.ss_model == 'sprint_distilled' and self.geometry.ss_steps != 4:
            raise ValueError('the released Sprint3D SS student requires ss_steps=4')
        if self.geometry.resolution not in (128,256,512,1024,1536):
            raise ValueError('geometry.resolution must be 128, 256, 512, 1024 or 1536')
        if self.completion.resolution not in (128,256,512,1024):
            raise ValueError('completion.resolution must be 128, 256, 512 or 1024')
        if self.export.texture_size not in (1024,2048,4096):
            raise ValueError('export.texture_size must be 1024, 2048 or 4096')
        if self.export.texture_format not in ('png','webp'):
            raise ValueError('export.texture_format must be png or webp')
        if self.export.remesh_resolution is not None and (
                type(self.export.remesh_resolution) is not int or
                self.export.remesh_resolution not in (128,256,512,1024,1536)):
            raise ValueError('export.remesh_resolution must be null or 128/256/512/1024/1536')
        if any(type(getattr(self.postprocess,f.name)) is not bool for f in fields(self.postprocess)):
            raise ValueError('postprocess fields must be booleans')
        if self.postprocess.refine and (self.export.texture_size != 4096 or self.export.texture_format != 'png'):
            raise ValueError('refine requires a 4096 PNG atlas')
        if self.runtime.voxel_backend not in ("auto", "original_cpu", "ordered_cpu", "cuda"):
            raise ValueError("runtime.voxel_backend must be auto/original_cpu/ordered_cpu/cuda")
        if type(self.runtime.ordered_cpu_voxel) is not bool:
            raise ValueError('runtime.ordered_cpu_voxel must be boolean')
        if type(self.runtime.ipc_arrays) is not bool:
            raise ValueError('runtime.ipc_arrays must be boolean')
        if self.runtime.ipc_arrays and not self.runtime.gpu_resident:
            raise ValueError('ipc_arrays requires resident GPUs')
        if type(self.runtime.overlap_export) is not bool:
            raise ValueError("runtime.overlap_export must be boolean")
        if self.runtime.overlap_export and not self.runtime.gpu_resident:
            raise ValueError("overlap_export requires gpu_resident")
        if type(self.runtime.gpu_resident) is not bool:
            raise ValueError("runtime.gpu_resident must be boolean")
        if self.runtime.gpu_resident and (self.geometry.resolution > 1024 or self.completion.resolution > 1024):
            raise ValueError("GPU residency currently supports geometry/completion <=1024; use offload for larger resolutions")
        return self

    @classmethod
    def from_dict(cls, value):
        def construct(typ, data):
            if not isinstance(data, dict):
                raise ValueError(f'{typ.__name__} must be a mapping')
            unknown = set(data) - {f.name for f in fields(typ)}
            if unknown:
                raise ValueError(f'unknown {typ.__name__} keys: {sorted(unknown)}')
            return typ(**data)
        if not isinstance(value, dict):
            raise ValueError('configuration must be a mapping')
        value = dict(value)
        for key, typ in [('geometry',Geometry),('completion',Completion),('export',Export),('postprocess',Postprocess),('runtime',Runtime)]:
            if key in value:
                value[key] = construct(typ,value[key])
        return construct(cls,value).validate()

def load_options(path=None):
    if path is not None:
        return InferenceOptions.from_dict(read_yaml(path))
    raw = os.environ.get('SUPRA_TEX_INFERENCE_OPTIONS')
    return InferenceOptions.from_dict(json.loads(raw)) if raw else InferenceOptions()

def install_options(options):
    options.validate()
    os.environ['SUPRA_TEX_INFERENCE_OPTIONS'] = json.dumps(options.to_dict(), sort_keys=True)

def apply_options(args, options):
    for section in (options.export,options.postprocess):
        for key,value in asdict(section).items(): setattr(args,key,value)
    args.inference_options=options
    return args

def save_options(path, options):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps({'sha256':options.digest(),'options':options.to_dict()},indent=2)+'\n')
    tmp.replace(path)


def read_yaml(path):
    import yaml
    class UniqueLoader(yaml.SafeLoader):
        pass
    def mapping(loader,node,deep=False):
        result = {}
        for key_node,value_node in node.value:
            key=loader.construct_object(key_node,deep=deep)
            if key in result: raise ValueError(f'duplicate YAML key: {key}')
            result[key]=loader.construct_object(value_node,deep=deep)
        return result
    UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,mapping)
    return yaml.load(Path(path).read_text(encoding='utf-8'),Loader=UniqueLoader)
