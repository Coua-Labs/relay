"""Run a pinned Qwen LoRA job on this PC using the local Docker Desktop GPU."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def train(args):
    from scheduling import global_rows
    import session

    job = Path('/large/jobs') / ('p3-' + args.name)
    assets = Path('/large') / args.asset_set
    release = read(Path('/release/image.json'))
    model_record = read(Path('/release/manifest.json'))
    pools = {role: read(assets / 'data' / (role + '.json')) for role in ('host', 'guest')}
    if args.batch % 2 or not 2 <= args.batch <= 2 * min(map(len, pools.values())):
        raise ValueError('Batch must be even and fit the pinned training pools.')
    options = dict(policy='equal', global_batch=args.batch, workers=['host'],
                   prefetch=args.prefetch == 'on', data_latency_seconds=0)
    began = time.perf_counter()
    archive_name = release['archive_path'].replace('\\', '/').rsplit('/', 1)[-1]
    session.create(job, assets, Path('/large') / archive_name, release['image_id'],
                   'qwen', 'fp32', args.steps, options=options)
    manifest = read(job / 'manifest.json')
    if manifest['image']['archive_sha256'] != release['archive_sha256']:
        raise ValueError('Worker archive differs from the pinned export.')
    expected_model = {f['path']: f['sha256'] for f in model_record['files'] if f['path'].startswith('model/')}
    actual_model = {f['path']: f['sha256'] for f in manifest['files'] if f['path'].startswith('model/')}
    if actual_model != expected_model:
        raise ValueError('Model files differ from the pinned snapshot.')
    actual_data = {f['path']: f['sha256'] for f in manifest['files'] if f['path'].startswith('data/')
                   or f['path'] == 'source.json'}
    expected_data = {f['path']: f['sha256'] for f in model_record['files'] if f['path'] in actual_data}
    if args.asset_set == 'qwen-2048':
        expanded = read(Path('/release/expanded.json'))['files']
        expected_data = {name: item['sha256'] for name, item in expanded.items()}
    if actual_data != expected_data:
        raise ValueError('Training or validation files differ from the pinned snapshot.')
    for name in ('model', 'source.json'):
        (Path('/cache') / name).symlink_to(assets / name)
    token = read(job / 'secrets.json')['host']
    env = dict(os.environ, PILOT_TOKEN=token)
    base = 'http://127.0.0.1:8765'
    request = urllib.request.Request(base + '/status', headers={'Authorization': 'Bearer ' + token})
    with ExitStack() as cleanup:
        authority = subprocess.Popen([sys.executable, 'session.py', 'resume', '--root', str(job),
                                      '--bind', '127.0.0.1'], stdout=subprocess.DEVNULL)
        cleanup.callback(stop_process, authority)
        wait_ready(request, authority)
        gpu = session.torch.cuda.get_device_name(0)
        print(f'GPU {gpu} | 1 physical GPU | prefetch {args.prefetch} | batch {args.batch}', flush=True)
        worker = subprocess.Popen([sys.executable, '-u', 'worker.py', '--url', base, '--cache', '/cache',
                                    '--role', 'host', '--log', str(job / 'worker.jsonl')], env=env)
        cleanup.callback(stop_process, worker)
        seen = 0
        while True:
            with urllib.request.urlopen(request, timeout=10) as reply:
                seen_now = json.load(reply)['step']
            if seen_now != seen:
                seen = seen_now
                print(f'Committed {seen}/{args.steps} | {time.perf_counter()-began:.2f} s elapsed', flush=True)
            if (code := worker.poll()) is not None:
                if code or seen != args.steps:
                    raise RuntimeError(f'Local worker exited {code} after {seen} commits. Job state is retained.')
                break
            time.sleep(.25)
    rows = [json.loads(line) for line in (job / 'metrics.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows] == list(range(args.steps))
    for step, row in enumerate(rows):
        expected = global_rows(pools, step, args.batch)
        ids = [r['id'] for r in expected]
        count = sum(label != -100 for r in expected for label in r['labels'][1:])
        assert row['version'] == step and row['plan']['assignments'] == {'host': ids}
        assert row['valid_targets'] == count
    print(f'Finished {args.steps} updates. Checkpoint {job / "state.sqlite"}', flush=True)


def stop_process(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def wait_ready(request, authority):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if authority.poll() is not None:
            raise RuntimeError('The local CPU coordinator exited before startup.')
        try:
            with urllib.request.urlopen(request, timeout=1):
                return
        except (OSError, urllib.error.URLError):
            time.sleep(.2)
    raise TimeoutError('The local CPU coordinator did not start within 60 seconds.')


def launch(args):
    release = read(ROOT / 'evidence/adaptive/image.json')
    assets = args.artifacts.resolve()
    archive = assets / Path(release['archive_path']).name
    if not archive.is_file() or not (assets / args.asset_set / 'source.json').is_file():
        raise FileNotFoundError('Use --artifacts to point to the existing pinned artifact directory.')
    examples = args.example_cache.resolve() if args.example_cache else assets / 'p3-cache' / ('pc-' + args.asset_set)
    examples.mkdir(parents=True, exist_ok=True)
    job = assets / 'jobs' / ('p3-' + args.name)
    if job.exists():
        raise FileExistsError(f'Job already exists. Choose a different --name. Checkpoint retained at {job}.')
    print(f'Checkpoint location {job / "state.sqlite"}', flush=True)
    mounts = (
        (assets, '/large', False), (examples, '/cache/examples', False),
        (Path(__file__).resolve(), '/run-feature/train_on_pc.py', True),
        (ROOT / 'evidence/manifest.json', '/release/manifest.json', True),
        (ROOT / 'evidence/adaptive/image.json', '/release/image.json', True),
        (ROOT / 'evidence/adaptive/batch2048/training-manifest.json', '/release/expanded.json', True),
    )
    # Docker reserves this name before startup, so local jobs cannot race on the shared cache.
    command = ['docker', 'run', '--rm', '--pull', 'never', '--gpus', 'all', '--network', 'none',
               '--name', 'se315-train-on-this-pc', '--shm-size', '1g']
    for source, target, readonly in mounts:
        command.extend(['--mount', f'type=bind,source={source},target={target}' + (',readonly' if readonly else '')])
    command.extend(['-e', 'PYTHONPATH=/app', '-e', 'PYTHONUNBUFFERED=1', '-e',
                    'CUBLAS_WORKSPACE_CONFIG=:4096:8', release['image_id'],
                    'python', '/run-feature/train_on_pc.py', '--inside-container',
                    '--name', args.name, '--batch', str(args.batch), '--steps', str(args.steps),
                    '--asset-set', args.asset_set, '--prefetch', args.prefetch])
    subprocess.run(command, check=True)
    print(f'Saved checkpoint {job / "state.sqlite"}', flush=True)


def add_arguments(parser):
    parser.add_argument('--name', default=datetime.now(timezone.utc).strftime('pc-%Y%m%d-%H%M%S-%f'))
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--steps', type=int, default=2)
    parser.add_argument('--prefetch', choices=('on', 'off'), default='on')
    parser.add_argument('--artifacts', type=Path, default=ROOT / 'artifacts')
    parser.add_argument('--asset-set', choices=('qwen', 'qwen-2048'), default='qwen')
    parser.add_argument('--example-cache', type=Path, help='Override the persistent example cache')


def run(args, parser):
    import re

    if not re.fullmatch('[a-z0-9][a-z0-9-]{0,39}', args.name) or args.steps < 1:
        parser.error('Choose a lowercase job name of up to 40 characters and at least one step.')
    try:
        (train if getattr(args, 'inside_container', False) else launch)(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument('--inside-container', action='store_true', help=argparse.SUPPRESS)
    run(parser.parse_args(), parser)
