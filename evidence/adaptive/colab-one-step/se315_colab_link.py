"""Colab-only launcher. The worker HTTPS client can dial one Tailscale peer and port."""

import base64
import hashlib
import http.client
import ipaddress
import json
import os
from pathlib import Path
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit


ROOT = Path('/content/se315')
RELEASE = 'tailscale_1.104.7_amd64'
SHA256 = 'e56693ff74a64f2591b7e819c280635a100aae1ddfb0ef058fcd052b7cd8d16c'


def tailscale(*args):
    return [str(ROOT / 'tailscale'), f'--socket={ROOT}/tailscaled.sock', *args]


def start_device(name):
    ROOT.mkdir(mode=0o700, exist_ok=True)
    archive = ROOT / 'tailscale.tgz'
    with urllib.request.urlopen(f'https://pkgs.tailscale.com/stable/{RELEASE}.tgz', timeout=30) as source:
        with archive.open('wb') as output:
            shutil.copyfileobj(source, output)
    with archive.open('rb') as file:
        if hashlib.file_digest(file, 'sha256').hexdigest() != SHA256:
            raise RuntimeError('Tailscale archive checksum mismatch')
    with tarfile.open(archive) as file:
        for name_in_archive in ('tailscale', 'tailscaled'):
            target = ROOT / name_in_archive
            with file.extractfile(f'{RELEASE}/{name_in_archive}') as source, target.open('wb') as output:
                shutil.copyfileobj(source, output)
            target.chmod(0o700)
    archive.unlink()
    with (ROOT / 'tailscaled.log').open('wb') as log:
        daemon = subprocess.Popen([ROOT / 'tailscaled', '--tun=userspace-networking',
                                   '--state=mem:', f'--socket={ROOT}/tailscaled.sock', '--port=0'],
                                  start_new_session=True, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    for _ in range(40):
        if daemon.poll() is not None:
            raise RuntimeError('Tailscale daemon exited during initialization')
        if (ROOT / 'tailscaled.sock').exists():
            break
        time.sleep(0.25)
    else:
        raise RuntimeError('Tailscale socket did not appear')
    with (ROOT / 'login.log').open('wb') as log:
        login = subprocess.Popen(tailscale('up', f'--hostname={name}', '--accept-dns=false',
                                           '--accept-routes=false', '--exit-node=', '--timeout=0'),
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    for _ in range(40):
        status = subprocess.check_output(tailscale('status', '--json'), text=True, timeout=8)
        link = json.loads(status).get('AuthURL', '')
        if re.fullmatch(r'https://login\.tailscale\.com/a/[A-Za-z0-9-]+', link):
            (ROOT / 'approve.txt').write_text(link, encoding='utf-8')
            break
        if login.poll() is not None:
            raise RuntimeError(f'Tailscale sign-in ended early (exit {login.returncode})')
        time.sleep(0.5)
    else:
        raise RuntimeError('Tailscale did not provide an approval link')
    print(json.dumps({'daemon_started': True, 'approval_required': True, 'device': name}), flush=True)


def install_coordinator_transport(origin, peer_ip):
    url = urlsplit(origin)
    if (url.scheme != 'https' or not url.hostname or not url.hostname.endswith('.ts.net')
            or url.netloc != url.hostname or url.path not in ('', '/') or url.query or url.fragment
            or ipaddress.IPv4Address(peer_ip) not in ipaddress.IPv4Network('100.64.0.0/10')):
        raise ValueError('Expected the private Tailscale HTTPS coordinator on port 443')

    processes = []

    class CoordinatorConnection(http.client.HTTPSConnection):
        def connect(self):
            if (self.host, self.port) != (url.hostname, 443):
                raise ValueError('Only the configured coordinator may be dialed')
            processes[:] = [process for process in processes if process.poll() is None]
            client, peer = socket.socketpair()
            try:
                with peer:
                    processes.append(subprocess.Popen(tailscale('nc', peer_ip, '443'),
                                                      stdin=peer, stdout=peer, stderr=subprocess.DEVNULL))
                client.settimeout(self.timeout)
                self.sock = self._context.wrap_socket(client, server_hostname=url.hostname)
            except BaseException:
                client.close()
                raise

    class PrivateHTTPS(urllib.request.HTTPSHandler):
        def https_open(self, request):
            if urlsplit(request.full_url).netloc != url.hostname:
                raise ValueError('Request is outside the private coordinator origin')
            return self.do_open(CoordinatorConnection, request, context=self._context)

    class DenyHTTP(urllib.request.HTTPHandler):
        def http_open(self, request):
            raise ValueError('Non-TLS requests are disabled')

    class DenyRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args):
            return None

    urllib.request.install_opener(urllib.request.build_opener(
        urllib.request.ProxyHandler({}), PrivateHTTPS(context=ssl.create_default_context()),
        DenyHTTP(), DenyRedirect()))


def checked_request():
    sys.path.insert(0, str(ROOT))
    import worker
    state = subprocess.run(tailscale('status', '--json'), capture_output=True, text=True, timeout=10)
    if json.loads(state.stdout)['BackendState'] != 'Running':
        raise RuntimeError('The temporary Tailscale device still needs owner approval')
    invite_path = ROOT / 'job.invite'
    encoded = invite_path.read_text().strip().removeprefix('se315:')
    invite = json.loads(base64.urlsafe_b64decode(encoded + '=' * (-len(encoded) % 4)))
    if invite['role'] != 'guest':
        raise ValueError('Colab requires a guest invite')
    origin, token = invite['url'], invite['token']
    install_coordinator_transport(origin, (ROOT / 'peer.txt').read_text().strip())
    try:
        worker.request(origin, '/manifest', 'invalid-preflight-token')
    except urllib.error.HTTPError as error:
        if error.code != 401:
            raise
    else:
        raise RuntimeError('The coordinator permitted an unauthenticated request')
    manifest, _, size = worker.request(origin, '/manifest', token)
    if manifest['job'] != invite['job'] or manifest['image']['id'] != invite['image_id']:
        raise ValueError('Coordinator identity does not match the invite')
    config = manifest['training']
    if (manifest['schema'] != 2 or config['workload'] != 'qwen' or config['precision'] != 'fp32'
            or config['microbatch'] != 1 or config['global_batch'] != 8 or config['policy'] != 'equal'
            or config['prefetch'] or config['workers'] != ['host', 'guest']):
        raise ValueError('Unexpected pilot configuration')
    status, _, _ = worker.request(origin, '/status', token)
    if status['step'] != 0 or status['version'] != 0:
        raise ValueError('Expected a fresh job at version zero')
    assignment, _, _ = worker.request(origin, '/assignment', token)
    if assignment['step'] != 0 or assignment['version'] != 0 or len(assignment['examples']) != 4:
        raise ValueError('Expected four version-zero examples assigned to the guest')
    print(json.dumps({'authenticated': True, 'invalid_token_http_status': 401,
                      'worker_request': 'worker.request', 'manifest_body_bytes': size,
                      'step': status['step'], 'version': status['version'], 'guest_examples': 4}), flush=True)
    return worker, origin, token, manifest


def gpu_worker(smoke_only):
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                      CUBLAS_WORKSPACE_CONFIG=':4096:8')
    worker, origin, token, manifest = checked_request()
    import torch
    from importlib.metadata import version
    from prepare import digest
    if manifest['training']['max_steps'] != 1:
        raise ValueError('GPU verification requires the isolated one-update job')
    if not torch.cuda.is_available() or torch.__version__ != '2.7.1+cu128':
        raise RuntimeError('Expected the pinned PyTorch CUDA runtime and a GPU')
    gpu_info = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                                        '--format=csv,noheader'], text=True).strip()
    report = {'gpu': gpu_info, 'python': sys.version.split()[0], 'torch': torch.__version__,
              'cuda': torch.version.cuda, 'transformers': version('transformers'),
              'peft': version('peft'), 'numpy': version('numpy'), 'safetensors': version('safetensors')}
    print(json.dumps(report), flush=True)
    cache = ROOT / 'cache'
    for item in manifest['files']:
        relative = Path(item['path'])
        if relative.is_absolute() or '..' in relative.parts or relative.parts[0] not in ('model', 'source.json'):
            raise ValueError('Unexpected guest static artifact')
        dest = cache / relative
        if dest.exists() and dest.stat().st_size == item['bytes'] and digest(dest) == item['sha256']:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_suffix(dest.suffix + '.part')
        request = urllib.request.Request(origin + '/artifact/' + relative.as_posix(),
                                         headers={'Authorization': 'Bearer ' + token})
        print(f'Fetching verified {relative.name} ({item["bytes"]} bytes)', flush=True)
        with urllib.request.urlopen(request, timeout=120) as source, temp.open('wb') as output:
            shutil.copyfileobj(source, output, 1 << 20)
        if temp.stat().st_size != item['bytes'] or digest(temp) != item['sha256']:
            temp.unlink()
            raise ValueError('Static artifact checksum mismatch')
        temp.replace(dest)
    result = worker.run(origin, str(cache), 'guest', token, 'cuda', str(ROOT / 'steps.jsonl'),
                        smoke_only=smoke_only)
    if smoke_only:
        (ROOT / 'smoke.json').write_text(json.dumps({'software': report, 'smoke': result}, indent=2) + '\n')


if __name__ == '__main__':
    if sys.argv[1] == 'start':
        start_device(sys.argv[2])
    elif sys.argv[1] in ('smoke', 'train'):
        gpu_worker(smoke_only=sys.argv[1] == 'smoke')
    else:
        checked_request()
