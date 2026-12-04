"""Request-scoped geometry export on the idle geometry GPU, overlapping completion.

Tensor handoffs use a private host-memory directory; no completed-result cache.
Every prepared export is bound to one random token and immutable config digest.
"""
import concurrent.futures,json,os,tempfile,time,urllib.request,urllib.error,uuid
from pathlib import Path

def _rpc(url,payload):
    request=urllib.request.Request(url+'/run',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(request,timeout=600) as response: result=json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(exc.read().decode(errors='replace')) from exc
    if not result.get('ok'):raise RuntimeError(result)
    return result

class ExportOverlap:
    def __init__(self,case,options):
        self.case=case;self.options=options;self.enabled=options.runtime.overlap_export
        self.finished=False;self.future=None;self.arrays=options.runtime.ipc_arrays

    def __enter__(self):
        if not self.enabled:return self
        import torch
        self.url=os.environ['SUPRA_TEX_GEOMETRY_URL'].rstrip('/')
        self.token=uuid.uuid4().hex
        self.directory=None if self.arrays else tempfile.TemporaryDirectory(prefix='supratex-export-',dir='/dev/shm')
        self.root=None if self.arrays else Path(self.directory.name)
        self.pool=concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            data={'vertices':self.case['vertices'].detach().cpu(),'faces':self.case['faces'].detach().cpu()}
            payload=dict(operation='prepare_export',token=self.token,options=self.options.to_dict())
            if self.arrays:payload['mesh_arrays']={k:v.numpy() for k,v in data.items()}
            else:
                torch.save(data,self.root/'mesh.pt');payload['handoff']=str(self.root)
            self.submitted_at=time.perf_counter()
            self.future=self.pool.submit(self.rpc,payload)
        except BaseException:
            self.pool.shutdown(wait=True)
            if self.directory is not None:self.directory.cleanup()
            raise
        return self

    def rpc(self,payload):
        payload = dict(payload, options=self.options.to_dict())
        if self.arrays:
            from supratex.array_ipc import call
            return call('geometry',payload,self.options)
        return _rpc(self.url,payload)

    def write(self,representation,output,gutter):
        import torch
        volume_ready_at=time.perf_counter()
        # CPU transfer is synchronized and counted in the enclosing API timer.
        data={'attrs':representation.attrs.detach().cpu(),'coords':representation.coords.detach().cpu()}
        payload=dict(operation='finish_export',token=self.token,output=str(output),gutter=gutter)
        if self.arrays:payload['volume_arrays']={k:v.numpy() for k,v in data.items()}
        else:torch.save(data,self.root/'volume.pt')
        prepared=self.future.result()
        result=self.rpc(payload)
        self.finished=True
        record=dict(submitted_at=self.submitted_at,volume_ready_at=volume_ready_at,completion_window_overlap_seconds=max(0.,min(prepared['timing']['end'],volume_ready_at)-max(prepared['timing']['start'],self.submitted_at)),token=self.token,config_sha256=self.options.digest(),prepare=prepared['timing'],finish=result['timing'],transport='unix_arrays' if self.arrays else 'private /dev/shm tensor files + local HTTP control')
        record['grid']=prepared['grid']
        (Path(output).parent/'export_overlap.json').write_text(json.dumps(record,indent=2))

    def __exit__(self,exc_type,exc,tb):
        if not self.enabled:return False
        try:
            if self.future is not None:
                try:
                    self.future.result()
                    if not self.finished:self.rpc(dict(operation='discard_export',token=self.token))
                except Exception:
                    if exc_type is None:raise
        finally:
            self.pool.shutdown(wait=True)
            if self.directory is not None:self.directory.cleanup()
        return False

class PreparedExports:
    """One outstanding export per serialized geometry worker; bounded stale lifetime."""
    def __init__(self,options):
        self.options=options;self.pending={}

    def handle(self,payload):
        import torch
        from supratex.inference_options import InferenceOptions
        from .mesh_export import prepare_glb,finish_glb
        from .pipeline import LAYOUT,_export,_runtime
        now=time.monotonic()
        for key,item in list(self.pending.items()):
            if now-item['created']>600:
                item['generator'].close();del self.pending[key]
        from supratex.service_profiles import validate_registered
        options=InferenceOptions.from_dict(payload['options']) if 'options' in payload else self.options
        validate_registered(options)
        op=payload['operation'];token=payload['token']
        if len(token)!=32 or any(c not in '0123456789abcdef' for c in token):raise ValueError('invalid export token')
        if token in self.pending and self.pending[token]['options'].digest()!=options.digest():
            raise ValueError('export token belongs to a different profile')
        if op=='discard_export':
            item=self.pending.pop(token,None)
            if item is not None:item['generator'].close()
            return {'discarded':True}
        if op=='prepare_export':
            if self.pending:raise RuntimeError('another request owns the prepared export')
            if options.runtime.ipc_arrays:
                root=None
                data={k:torch.from_numpy(v) for k,v in payload['mesh_arrays'].items()}
            else:
                root=Path(payload['handoff']).resolve()
                if root.parent!=Path('/dev/shm') or not root.name.startswith('supratex-export-'):raise ValueError('invalid private handoff directory')
                data=torch.load(root/'mesh.pt',map_location='cpu',weights_only=True)
            torch.cuda.synchronize();start=time.perf_counter()
            gen=prepare_glb(vertices=data['vertices'].float().cuda(),faces=data['faces'].int().cuda(),attr_layout=LAYOUT,aabb=[[-.5]*3,[.5]*3],grid_size=options.completion.resolution,remesh_resolution=options.export.remesh_resolution,decimation_target=options.export.decimation_target,texture_size=options.export.texture_size,remesh=True,remesh_band=1,remesh_project=0,optimization=options.optimization)
            torch.cuda.synchronize();end=time.perf_counter()
            self.pending[token]=dict(generator=gen,root=root,created=now,options=options)
            return {'prepared':True,'grid':dict(geometry_resolution=options.geometry.resolution,material_resolution=options.completion.resolution,remesh_resolution=options.remesh_resolution,texture_size=options.export.texture_size),'timing':dict(start=start,end=end,seconds=end-start)}
        if op!='finish_export':raise ValueError('unknown export operation')
        item=self.pending.pop(token)
        try:
            data=({k:torch.from_numpy(v) for k,v in payload['volume_arrays'].items()} if options.runtime.ipc_arrays else torch.load(item['root']/'volume.pt',map_location='cpu',weights_only=True))
            torch.cuda.synchronize();start=time.perf_counter()
            scene=finish_glb(item['generator'],data['attrs'].cuda(),data['coords'].cuda())
            _export(Path(payload['output']),None,options.export.texture_size,options.export.decimation_target,options.export.texture_format,_runtime(),gutter=bool(payload['gutter']),options=options,prepared_scene=scene)
            torch.cuda.synchronize();end=time.perf_counter()
            return {'published':True,'timing':dict(start=start,end=end,seconds=end-start)}
        finally:item['generator'].close()
