"""Local typed-array RPC. JSON metadata + raw bytes; never pickle or intermediate files.

Unix sockets live in a manager-owned 0700 directory, with 0600 sockets. Array
transfers are CPU copies, not CUDA IPC or zero-copy. Each connection is one RPC.
"""
import json, math, os, socket, socketserver, struct, threading, time
import numpy as np

MAX_HEADER = 1024 * 1024
MAX_BYTES = 2 * 1024**3


def _read(sock, size):
    data = bytearray(size)
    view = memoryview(data)
    while view:
        n = sock.recv_into(view)
        if not n:
            raise EOFError('truncated array IPC message')
        view = view[n:]
    return data


def send(sock, value):
    arrays = []
    def pack(v):
        if isinstance(v, np.ndarray):
            if v.dtype.kind not in 'biuf' or v.dtype.itemsize not in (1, 2, 4, 8):
                raise ValueError('array IPC requires plain numeric arrays')
            a = np.ascontiguousarray(v) if v.ndim else v.copy()
            arrays.append(a)
            return {'__array__': len(arrays)-1}
        if isinstance(v, dict):
            if '__array__' in v or any(not isinstance(k, str) for k in v):
                raise ValueError('invalid IPC mapping key')
            return {k: pack(x) for k, x in v.items()}
        if isinstance(v, (tuple, list)): return [pack(x) for x in v]
        if v is None or type(v) in (str, int, float, bool): return v
        raise TypeError(f'unsupported IPC value {type(v)}')
    tree = pack(value)
    if sum(a.nbytes for a in arrays) > MAX_BYTES: raise ValueError('IPC byte limit')
    header = json.dumps({'version': 1, 'tree': tree, 'arrays': [
        {'dtype': a.dtype.str, 'shape': list(a.shape)} for a in arrays
    ]}, allow_nan=False).encode()
    if len(header) > MAX_HEADER: raise ValueError('IPC header limit')
    sock.sendall(struct.pack('!I', len(header)))
    sock.sendall(header)
    for a in arrays:
        if a.nbytes: sock.sendall(memoryview(a).cast('B'))


def receive(sock):
    size, = struct.unpack('!I', _read(sock, 4))
    if not 0 < size <= MAX_HEADER: raise ValueError('IPC header limit')
    header = json.loads(_read(sock, size))
    if header['version'] != 1: raise ValueError('unsupported IPC version')
    specs, total = [], 0
    for spec in header['arrays']:
        dtype, shape = np.dtype(spec['dtype']), spec['shape']
        if dtype.kind not in 'biuf' or dtype.itemsize not in (1, 2, 4, 8):
            raise ValueError('invalid IPC dtype')
        if not isinstance(shape, list) or len(shape) > 8 or any(type(n) is not int or n < 0 or n > MAX_BYTES for n in shape):
            raise ValueError('invalid IPC shape')
        size = math.prod(shape) * dtype.itemsize
        total += size
        if total > MAX_BYTES: raise ValueError('IPC byte limit')
        specs.append((dtype, shape, size))
    arrays = [np.frombuffer(_read(sock, n), dtype=d).reshape(s) for d, s, n in specs]
    def unpack(v):
        if isinstance(v, dict):
            if '__array__' in v:
                i = v['__array__']
                if set(v) != {'__array__'} or type(i) is not int or not 0 <= i < len(arrays):
                    raise ValueError('invalid IPC array reference')
                return arrays[i]
            return {k: unpack(x) for k, x in v.items()}
        if isinstance(v, list): return [unpack(x) for x in v]
        return v
    return unpack(header['tree'])


def call(stage, payload, options, timeout=3600):
    path = os.environ.get('SUPRA_TEX_IPC_' + stage.upper())
    if not path: raise RuntimeError('array IPC requires the managed resident workers')
    start = time.perf_counter()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(path)
        send(sock, {'config_sha256': options.digest(), 'inference_options': options.to_dict(), 'payload': payload})
        result = receive(sock)
    if not result['ok']: raise RuntimeError(result['error'])
    return result['result']


def serve(path, handler, lock, options):
    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            sock = self.request
            sock.settimeout(3600)
            try:
                if hasattr(socket, 'SO_PEERCRED'):
                    _, uid, _ = struct.unpack('3i', sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
                    if uid != os.getuid(): raise PermissionError('IPC peer UID mismatch')
                envelope = receive(sock)
                from supratex.service_profiles import validate_registered
                from supratex.inference_options import InferenceOptions
                selected = InferenceOptions.from_dict(envelope['inference_options']) if 'inference_options' in envelope else options
                validate_registered(selected)
                if envelope['config_sha256'] != selected.digest(): raise ValueError('IPC configuration digest mismatch')
                for key in ('options', 'inference_options'):
                    if envelope['payload'].get(key) is not None and InferenceOptions.from_dict(envelope['payload'][key]).digest() != selected.digest():
                        raise ValueError('IPC envelope and payload configurations differ')
                if envelope['payload'].get('operation'):
                    envelope['payload']['options'] = selected.to_dict()
                if not lock.acquire(blocking=False): raise RuntimeError('resident worker busy')
                try: result = handler(envelope['payload'])
                finally: lock.release()
                send(sock, {'ok': True, 'result': result})
            except Exception as exc:
                import traceback
                traceback.print_exc()
                try: send(sock, {'ok': False, 'error': f'{type(exc).__name__}: {exc}'})
                except (OSError, EOFError): pass
    class Server(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True
    server = Server(path, Handler)
    os.chmod(path, 0o600)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
