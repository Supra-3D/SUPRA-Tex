"""Immutable, startup-resolved profile registry. Request options never mutate env."""
import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from .inference_options import InferenceOptions, load_options, install_options, read_yaml

ENV = 'SUPRA_TEX_SERVICE_PROFILES'

class ServiceProfiles:
    def __init__(self, options, default=None, profiles=None):
        self.options = options.validate()
        self.default = default
        self.profiles = MappingProxyType(dict(profiles or {}))
        if self.profiles:
            if default not in self.profiles or self.profiles[default] != options:
                raise ValueError('default_profile must name a registered profile')
            for name, value in self.profiles.items():
                if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',name):
                    raise ValueError('profile names must be 1-64 ASCII letters, digits, _ or -')
                value.validate()
                if value.runtime != options.runtime or not value.runtime.ipc_arrays or not value.runtime.overlap_export:
                    raise ValueError('multi-profile service requires shared resident/overlap/array runtime')
                if value.geometry.ss_model != options.geometry.ss_model or value.optimization != options.optimization:
                    raise ValueError('profiles must share SS weights and optimization backend')
        elif default is not None:
            raise ValueError('default_profile requires profiles')

    def select(self, profile=None):
        if profile is None:
            return self.default, self.options
        if type(profile) is not str or profile not in self.profiles:
            raise ValueError('unknown profile; available profiles: '+', '.join(self.profiles))
        return profile, self.profiles[profile]

    def snapshot(self):
        return dict(version=1,default_profile=self.default,options=self.options.to_dict(),
                    profiles={k:v.to_dict() for k,v in self.profiles.items()})

    def digest(self):
        return hashlib.sha256(json.dumps(self.snapshot(),sort_keys=True).encode()).hexdigest()

    def summary(self):
        return dict(default_profile=self.default,sha256=self.digest(),
                    profiles={k:dict(config_sha256=v.digest(),inference_config=v.to_dict()) for k,v in self.profiles.items()})

def load_service(path=None):
    if path is None:
        raw=os.environ.get(ENV)
        if not raw:return ServiceProfiles(load_options())
        data=json.loads(raw)
        if set(data)!={'version','default_profile','options','profiles'} or data['version']!=1:
            raise ValueError('invalid service snapshot')
        result=ServiceProfiles(InferenceOptions.from_dict(data['options']),data['default_profile'],
                              {k:InferenceOptions.from_dict(v) for k,v in data['profiles'].items()})
        if result.options!=load_options():raise ValueError('service and default configuration snapshots differ')
        return result
    data=read_yaml(path)
    if not isinstance(data,dict) or 'profiles' not in data:
        return ServiceProfiles(InferenceOptions.from_dict(data))
    if set(data)!={'version','default_profile','profiles'} or type(data['version']) is not int or data['version']!=1:
        raise ValueError('service YAML requires version: 1, default_profile, profiles')
    if not isinstance(data['profiles'],dict) or not data['profiles']:
        raise ValueError('profiles must be a nonempty mapping of names to YAML files')
    profiles={}
    for name, file in data['profiles'].items():
        if not isinstance(file,str) or not file:raise ValueError('profile file must be a nonempty string')
        profiles[name]=load_options(Path(path).resolve().parent/file)
    default=data['default_profile']
    if not isinstance(default,str) or default not in profiles:raise ValueError('unknown default_profile')
    return ServiceProfiles(profiles[default],default,profiles)

def install_service(service):
    install_options(service.options)
    if service.profiles:os.environ[ENV]=json.dumps(service.snapshot(),sort_keys=True)
    else:os.environ.pop(ENV,None)
    current_service.cache_clear()

@lru_cache(maxsize=1)
def current_service():
    return load_service()

def validate_registered(options):
    service=current_service()
    allowed=service.profiles.values() if service.profiles else (service.options,)
    if not any(options.digest()==v.digest() for v in allowed):
        raise ValueError('configuration is not registered in this worker service')
    return options
