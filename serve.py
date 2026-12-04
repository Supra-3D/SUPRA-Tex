#!/usr/bin/env python3
"""Start the three-GPU resident SUPRA-Tex service and keep it running.

GPU 1 runs geometry, GPU 2 runs Qwen material prediction, and GPU 3 runs the API with
background removal, camera estimation, material completion, and export. All models load
once; the service then runs one startup warmup per profile and reports ready. Press
Ctrl+C to stop all three processes.

    python serve.py --gpus 0,1,2
    python scripts/call_service.py --image assets/spiny_whelk_shell.png --save-dir outputs/demo --profile 512
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cfg', type=Path, default=ROOT / 'configs/service/profiles.yml',
                        help='profile registry or single inference YAML (default: %(default)s)')
    parser.add_argument('--gpus', default=os.environ.get('SUPRA_TEX_GPUS', '0,1,2'),
                        help='three distinct GPU indices: geometry,qwen,api (default: %(default)s)')
    parser.add_argument('--models', type=Path, default=Path(os.environ.get('SUPRA_TEX_MODELS', ROOT / 'ckpts/ready/models.json')),
                        help='prepared models.json (default: %(default)s)')
    parser.add_argument('--host', default='127.0.0.1', help='API bind address (default: %(default)s)')
    parser.add_argument('--port', type=int, default=21100, help='API port (default: %(default)s)')
    parser.add_argument('--geometry-port', type=int, default=21111)
    parser.add_argument('--qwen-port', type=int, default=21112)
    parser.add_argument('--state-dir', type=Path, default=ROOT / 'outputs/service',
                        help='logs and warmup outputs (default: %(default)s)')
    parser.add_argument('--warmup-image', type=Path, default=ROOT / 'assets/spiny_whelk_shell.png',
                        help='image used for one warmup run per profile before reporting ready')
    parser.add_argument('--no-warmup', action='store_true', help='skip the startup warmup (first requests are slower)')
    parser.add_argument('--startup-timeout', type=int, default=1800, help='seconds to wait for ready')
    parser.add_argument('--allow-busy-gpu', action='store_true',
                        help='start even if a selected GPU already has more than 1 GiB allocated')
    return parser.parse_args(argv)


def gpu_inventory() -> dict[str, tuple[str, int]]:
    try:
        out = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used',
                                       '--format=csv,noheader,nounits'], text=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f'cannot query NVIDIA GPUs ({exc}); serve.py needs three NVIDIA GPUs')
    inventory = {}
    for line in out.splitlines():
        index, uuid, used = (part.strip() for part in line.split(','))
        inventory[index] = (uuid, int(used))
    return inventory


def claim_gpus(ids: list[str], allow_busy: bool) -> list:
    """Hold an exclusive lock per GPU so two services never share one, and refuse busy GPUs."""
    inventory = gpu_inventory()
    locks = []
    for gpu in ids:
        if gpu not in inventory:
            raise SystemExit(f'GPU {gpu} not found; available: {", ".join(inventory)}')
        uuid, used = inventory[gpu]
        handle = open(Path(tempfile.gettempdir()) / f'supratex_gpu_{uuid}.lock', 'a+')
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f'GPU {gpu} is already used by another SUPRA-Tex service')
        locks.append(handle)
        if used > 1024 and not allow_busy:
            raise SystemExit(f'GPU {gpu} already has {used} MiB allocated; free it or pass --allow-busy-gpu')
        print(f'GPU {gpu}: {uuid}, {used} MiB in use', flush=True)
    return locks


def check_ports(host: str, ports: list[int]) -> None:
    for port in ports:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
            except OSError as exc:
                raise SystemExit(f'port {port} is not free: {exc}')


def health(url: str) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=15) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        try:
            return json.load(exc)
        except ValueError:
            return None
    except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError):
        return None


def main(argv=None) -> int:
    args = parse_args(argv)
    from supratex.service_profiles import install_service, load_service

    ids = [gpu.strip() for gpu in args.gpus.split(',') if gpu.strip()]
    if len(ids) != 3 or len(set(ids)) != 3:
        raise SystemExit('--gpus needs three distinct GPU indices: geometry,qwen,api')
    models = args.models.expanduser().resolve()
    if not models.is_file():
        raise SystemExit(f'{models} not found; prepare models first (see docs/quickstart.md)')
    service = load_service(args.cfg)
    install_service(service)  # exported through the environment to every child process
    options = service.options
    state = args.state_dir.expanduser().resolve()
    (state / 'logs').mkdir(parents=True, exist_ok=True)

    locks = claim_gpus(ids, args.allow_busy_gpu)
    check_ports(args.host, [args.port])
    check_ports('127.0.0.1', [args.geometry_port, args.qwen_port])

    env = dict(os.environ,
               SUPRA_TEX_MODELS=str(models),
               SUPRA_TEX_STATE_DIR=str(state),
               SUPRA_TEX_GEOMETRY_URL=f'http://127.0.0.1:{args.geometry_port}',
               SUPRA_TEX_QWEN_URL=f'http://127.0.0.1:{args.qwen_port}',
               SUPRA_TEX_STARTUP_TIMEOUT=str(args.startup_timeout),
               PYTHONUNBUFFERED='1')
    env.pop('SUPRA_TEX_WARMUP_IMAGE', None)
    if not args.no_warmup:
        if not args.warmup_image.is_file():
            raise SystemExit(f'warmup image not found: {args.warmup_image}')
        env['SUPRA_TEX_WARMUP_IMAGE'] = str(args.warmup_image.resolve())
    ipc_dir = None
    if options.runtime.ipc_arrays:
        ipc_dir = tempfile.TemporaryDirectory(prefix='supratex-ipc-')
        os.chmod(ipc_dir.name, 0o700)
        for stage in ('geometry', 'qwen'):
            env['SUPRA_TEX_IPC_' + stage.upper()] = os.path.join(ipc_dir.name, stage + '.sock')

    python = [sys.executable, '-u']
    specs = [
        ('geometry', ids[0], python + ['-m', 'supratex.service.stage_worker', '--stage', 'geometry', '--port', str(args.geometry_port)]),
        ('qwen', ids[1], python + ['-m', 'supratex.service.stage_worker', '--stage', 'qwen', '--port', str(args.qwen_port)]),
        ('api', ids[2], python + ['-m', 'supratex.service.api', '--host', args.host, '--port', str(args.port)]
         + (['--cfg', str(args.cfg.resolve())] if args.cfg else [])),
    ]
    children: list[tuple[str, subprocess.Popen]] = []

    def stop(*_):
        for _name, proc in children:
            if proc.poll() is None:
                proc.terminate()
        for _name, proc in children:
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if ipc_dir is not None:
            ipc_dir.cleanup()
        for lock in locks:
            lock.close()

    def on_signal(*_):
        print('stopping SUPRA-Tex service', flush=True)
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    for name, gpu, cmd in specs:
        log = open(state / 'logs' / f'{name}.log', 'a', buffering=1)
        children.append((name, subprocess.Popen(cmd, cwd=ROOT, env=dict(env, CUDA_VISIBLE_DEVICES=gpu),
                                                stdout=log, stderr=subprocess.STDOUT)))
        print(f'started {name} on GPU {gpu} (log: {log.name})', flush=True)

    url = f'http://{"127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host}:{args.port}/health'
    began = time.monotonic()
    ready = False
    try:
        while True:
            for name, proc in children:
                if proc.poll() is not None:
                    raise RuntimeError(f'{name} exited with code {proc.returncode}; see {state / "logs" / (name + ".log")}')
            if not ready:
                status = health(url)
                if status and status.get('error'):
                    raise RuntimeError(f'API startup failed: {status["error"]}; see {state / "logs"}')
                if status and status.get('ready'):
                    ready = True
                    summary = dict(status='ready', url=url.rsplit('/', 1)[0], startup_seconds=round(time.monotonic() - began, 1),
                                   default_profile=(status.get('service_profiles') or {}).get('default_profile'),
                                   profiles=sorted(((status.get('service_profiles') or {}).get('profiles') or {})),
                                   warmup=status.get('warmup', {}).get('complete'))
                    (state / 'ready.json').write_text(json.dumps(status, indent=2) + '\n')
                    print(json.dumps(summary, indent=2), flush=True)
                elif time.monotonic() - began > args.startup_timeout:
                    raise TimeoutError(f'service not ready after {args.startup_timeout}s; see {state / "logs"}')
            time.sleep(2)
    except BaseException as exc:
        if not isinstance(exc, SystemExit):
            print(f'error: {exc}', file=sys.stderr, flush=True)
        stop()
        return 0 if isinstance(exc, SystemExit) else 1


if __name__ == '__main__':
    raise SystemExit(main())
