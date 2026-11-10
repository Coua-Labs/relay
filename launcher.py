"""Thin stdlib-only trusted host/guest launcher. Credentials remain in local files."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath
import subprocess
import time
import urllib.request


def run(*cmd, capture=False):
    return subprocess.run(list(cmd), check=True, text=True, capture_output=capture)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(4*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def fetch(url, token, path=None, control=None):
    request = urllib.request.Request(url, headers={'Authorization': 'Bearer ' + token})
    with urllib.request.urlopen(request, timeout=600) as r:
        if path is None:
            raw = r.read()
            if control is not None:
                control['download_bytes'] += len(raw)
            return json.loads(raw)
        with open(path, 'wb') as f:
            import shutil
            shutil.copyfileobj(r, f, length=1024*1024)


def join(a):
    start = time.perf_counter()
    start_unix = time.time()
    token = Path(a.token_file).read_text().strip()
    if not a.url.startswith('https://') and not a.local_test:
        raise ValueError('WAN join requires HTTPS; HTTP is allowed only with --local-test')
    control = {'download_bytes': 0, 'upload_bytes': 0}
    manifest = fetch(a.url.rstrip('/') + '/manifest', token, control=control)
    cache = Path(a.cache).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    content = {'image': 0, 'model': 0, 'tokenizer': 0, 'dataset': 0, 'metadata': 0}
    artifacts = []

    def ensure(item):
        rel = PurePosixPath(item['path'])
        if rel.is_absolute() or '..' in rel.parts or '\\' in str(rel):
            raise ValueError('unsafe manifest path')
        dest = cache.joinpath(*rel.parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_symlink() or cache not in dest.resolve().parents:
            raise ValueError('cache path escaped root')
        begin = time.perf_counter()
        hit = dest.is_file() and dest.stat().st_size == item['bytes'] and digest(dest) == item['sha256']
        if not hit:
            temporary = dest.with_name(dest.name + '.tmp')
            fetch(a.url.rstrip('/') + '/artifact/' + item['path'], token, temporary)
            if temporary.stat().st_size != item['bytes'] or digest(temporary) != item['sha256']:
                temporary.unlink(missing_ok=True)
                raise ValueError('artifact checksum/size mismatch: ' + item['path'])
            os.replace(temporary, dest)
            content[item['kind']] += item['bytes']
        artifacts.append({'path': item['path'], 'cache_hit': hit, 'bytes': 0 if hit else item['bytes'],
                          'seconds': time.perf_counter()-begin})
        return dest

    image = manifest['image']
    if not re.fullmatch(r'sha256:[0-9a-f]{64}', image['id']) or image['platform'] != 'linux/amd64':
        raise ValueError('manifest requires a full linux/amd64 image identity')
    inspected = subprocess.run(['docker', 'image', 'inspect', image['id']], capture_output=True, text=True)
    if inspected.returncode:
        archive = ensure({'path': 'worker.tar.gz', 'sha256': image['archive_sha256'],
                          'bytes': image['archive_bytes'], 'kind': 'image'})
        run('docker', 'image', 'load', '--input', str(archive))
    actual = json.loads(run('docker', 'image', 'inspect', image['id'], capture=True).stdout)[0]
    if actual['Id'] != image['id'] or actual['Os'] + '/' + actual['Architecture'] != image['platform']:
        raise ValueError('image identity/platform mismatch')
    for item in manifest['files']:
        ensure(item)
    # Mount only an env file generated locally; never put bearer secrets in command arguments.
    env_path = Path(a.token_file).resolve().with_suffix('.env')
    env_path.write_text('PILOT_TOKEN=' + token + '\n', encoding='utf-8')
    try:
        os.chmod(env_path, 0o600)
        prefix = ['docker', 'run', '--rm', '--gpus', 'all', '--env-file', str(env_path),
            '--mount', f'type=bind,source={cache},target=/cache', '--shm-size', '1g']
        if a.container_name:
            prefix += ['--name', a.container_name]
        # Real requested workload/microbatch forward+backward inside exact immutable image.
        run(*prefix, image['id'], 'python', 'checks.py', 'smoke', '--cache', '/cache',
            '--workload', manifest['training']['workload'], '--precision', manifest['training']['precision'], '--role', a.role)
        ready_seconds = time.perf_counter() - start
        record = {'job': manifest['job'], 'role': a.role, 'topology': 'one-host-two-clients' if a.local_test else 'guest-network-unverified',
            'content_bytes': content, 'artifact_checks': artifacts, 'ready_seconds': ready_seconds,
            'invite_start_unix': start_unix,
            'launcher_control_json_bytes': control,
            'image_id': image['id'], 'image_already_loaded': inspected.returncode == 0}
        Path(a.log).write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
        if not a.cache_only:
            cmd = prefix + [image['id'], 'python', 'worker.py', '--url', a.worker_url or a.url,
                '--cache', '/cache', '--role', a.role]
            if a.stop_after:
                cmd += ['--stop-after', str(a.stop_after)]
            run(*cmd)
        record['wall_seconds'] = time.perf_counter() - start
        record['final_status'] = fetch(a.url.rstrip('/') + '/status', token, control=control)
        Path(a.log).write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(record))
    finally:
        env_path.unlink(missing_ok=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)
    j = sub.add_parser('join')
    j.add_argument('--url', required=True)
    j.add_argument('--worker-url')
    j.add_argument('--token-file', required=True)
    j.add_argument('--cache', required=True)
    j.add_argument('--role', choices=['host', 'guest'], default='guest')
    j.add_argument('--local-test', action='store_true')
    j.add_argument('--cache-only', action='store_true')
    j.add_argument('--log', default='join.json')
    j.add_argument('--stop-after', type=int)
    j.add_argument('--container-name')
    a = p.parse_args()
    join(a)
