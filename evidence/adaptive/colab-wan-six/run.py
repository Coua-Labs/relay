"""Orchestrate bounded jobs while reusing the released workers and CPU authority."""

import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import p3_host as host
import scheduling


OUT = Path(__file__).resolve().parent
PRIVATE = ROOT / 'private/p3/colab-wan-six'
GUEST = 'se315-wan-six'
FIRST = 'colab-wan-six'
PORT = 8766
CLI = str(ROOT / 'private/colab-cli-win/Scripts/colab.exe')
HOST_CACHE = ROOT / 'artifacts/p3-cache/host'
HOST_ROUTE = None
HOST_EXTRA_ENV = {}
WATCHDOG = None
FIRST_COMMIT_TIMEOUT = 180
COMMIT_TIMEOUT = 125
GUEST_HEARTBEAT_SECONDS = 0
SOLO_KEEPALIVE_SECONDS = 0
POOLS = {role: json.loads((ROOT / f'artifacts/qwen/data/{role}.json').read_bytes())
         for role in ('host', 'guest')}
host.EVIDENCE = OUT


def command(*args, **kwargs):
    return subprocess.run(args, cwd=ROOT, check=True, timeout=90, **kwargs)


def colab(*args, **kwargs):
    return command(CLI, *args, '-s', GUEST, **kwargs)


def read(path):
    return json.loads(path.read_bytes())


def upload(source, destination):
    colab('upload', str(source), '/content/se315/' + destination,
          stdout=subprocess.DEVNULL)


def stop_job(name):
    c = host.config(name)
    subprocess.run(['docker', 'stop', '--time', '10', c['container']], capture_output=True, timeout=25)
    subprocess.run(['docker', 'rm', '-f', c['container']], capture_output=True, timeout=30)


def sanitize(path, destination):
    text = path.read_text(encoding='utf-8', errors='replace')
    safe = re.sub(r'[A-Za-z0-9.-]+\.ts\.net', '[private-host]', text)
    destination.write_text(safe, encoding='utf-8')


def records(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_bytes().splitlines(keepends=True) if line.endswith(b'\n')]


def check_commit(row, step, cfg):
    planned = scheduling.global_rows(POOLS, step, cfg['global_batch'])
    assert row['step'] == row['version'] == step
    assert row['plan']['global_examples'] == [r['id'] for r in planned]
    targets = {r['id']: sum(t != -100 for t in r['labels'][1:]) for r in planned}
    assignments = row['plan']['assignments']
    assert set(assignments) == set(cfg['workers'])
    assert sorted(w['worker'] for w in row['workers']) == sorted(cfg['workers'])
    seen = []
    for w in row['workers']:
        examples = assignments[w['worker']]
        assert w['step'] == w['version'] == step and w['examples'] == examples
        if cfg['policy'] == 'equal' or step == 0:
            assert len(examples) == cfg['global_batch'] // len(cfg['workers'])
        assert w['count'] == sum(targets[k] for k in examples)
        assert math.isfinite(w['loss_sum'])
        seen.extend(examples)
    assert len(seen) == len(set(seen)) == cfg['global_batch'] and set(seen) == set(targets)
    assert row['valid_targets'] == sum(targets.values())
    assert len({w['adapter_sha256'] for w in row['workers']}) == 1


def run_job(name, directory):
    job = host.job(name)
    cfg = read(job / 'manifest.json')['training']
    startup = host.request(name)
    assert startup['step'] == startup['version'] == 0 and not startup['pending']
    processes = {}
    paths = {}
    done = 0
    try:
        if 'guest' in cfg['workers']:
            source = host.PRIVATE / (FIRST + '.endpoint')
            host.invites(name, source.read_text().strip())
            upload(host.PRIVATE / (name + '-guest.invite'), 'job.invite')
            host.write(PRIVATE / 'expected.json', cfg)
            upload(PRIVATE / 'expected.json', 'expected.json')
        for role in cfg['workers']:
            log = PRIVATE / f'{name}-{role}.log'
            paths[role] = log
            with log.open('wb') as output:
                if role == 'guest':
                    code = (
                        'import os, subprocess, threading, time\n'
                        'os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"\n'
                        'cmd = ["/content/se315/venv/bin/python","-u","/content/se315/native.py",'
                        + repr(name) + ']\n'
                        'p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n'
                        f'heartbeat_seconds = {GUEST_HEARTBEAT_SECONDS}\n'
                        'def heartbeat():\n'
                        '    while p.poll() is None:\n'
                        '        time.sleep(heartbeat_seconds)\n'
                        '        if p.poll() is None: print("Guest process active", flush=True)\n'
                        'if heartbeat_seconds: threading.Thread(target=heartbeat, daemon=True).start()\n'
                        'for line in p.stdout:\n'
                        '    print(line, end="", flush=True)\n'
                        'if p.wait():\n'
                        '    raise subprocess.CalledProcessError(p.returncode, cmd)\n'
                    )
                    processes[role] = subprocess.Popen(
                        [CLI, 'exec', '-s', GUEST, '--timeout', '0'],
                        stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT, cwd=ROOT)
                    processes[role].stdin.write(code.encode())
                    processes[role].stdin.close()
                else:
                    env_path = PRIVATE / (name + '.env')
                    auth = read(job / 'secrets.json')['host']
                    env_path.write_text('PILOT_TOKEN=' + auth + '\n' + ''.join(
                        f'{k}={v}\n' for k,v in HOST_EXTRA_ENV.items()), encoding='ascii')
                    url = HOST_ROUTE(name) if HOST_ROUTE else 'http://host.docker.internal:' + str(host.config(name)['port'])
                    processes[role] = subprocess.Popen(
                        ['docker', 'run', '--rm', '--gpus', 'all', '--name', name + '-worker',
                         '--env-file', str(env_path), '--mount', f'type=bind,source={HOST_CACHE},target=/cache',
                         host.IMAGE['image_id'], 'python', 'worker.py', '--url', url, '--cache', '/cache',
                         '--role', 'host', '--device', 'cuda', '--log', '/cache/' + name + '.jsonl'],
                        stdout=output, stderr=subprocess.STDOUT, cwd=ROOT)

        deadline = time.monotonic() + FIRST_COMMIT_TIMEOUT
        next_keepalive = time.monotonic() + SOLO_KEEPALIVE_SECONDS
        while True:
            if WATCHDOG:
                WATCHDOG()
            if 'guest' not in cfg['workers'] and SOLO_KEEPALIVE_SECONDS and time.monotonic() >= next_keepalive:
                try:
                    colab('exec','--timeout','20',input=b"print('Warm T4 idle check')\n",capture_output=True)
                except subprocess.SubprocessError:
                    print('T4 idle check failed; continuing the RTX-only job',flush=True)
                next_keepalive = time.monotonic() + SOLO_KEEPALIVE_SECONDS
            for role, process in processes.items():
                status = process.poll()
                if status not in (None, 0):
                    raise RuntimeError(f'{name} {role} worker exited {status}')
            for row in records(job / 'metrics.jsonl')[done:]:
                check_commit(row, done, cfg)
                done += 1
                deadline = time.monotonic() + COMMIT_TIMEOUT
                print(f'{name}: verified {done}/{cfg["max_steps"]} commits, split {row["plan"]["split"]}',
                      flush=True)
            if done == cfg['max_steps'] and all(p.poll() == 0 for p in processes.values()):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f'{name} stalled at {done} commits')
            time.sleep(.45)

        status = host.request(name)
        assert status['committed_steps'] == list(range(done)) and status['step'] == status['version'] == done
        assert not status['pending']
        host.write(directory / 'final-status.json', {k: status[k] for k in ('step','version','committed_steps','pending')})
        if 'guest' in cfg['workers']:
            colab('download', '/content/se315/' + name + '.jsonl', str(directory / 'guest.jsonl'),
                  stdout=subprocess.DEVNULL)
        if 'host' in cfg['workers']:
            (directory / 'host.jsonl').write_bytes((HOST_CACHE / (name + '.jsonl')).read_bytes())
        metrics = records(job / 'metrics.jsonl')
        for row in metrics:
            for worker in row['workers']:
                worker.pop('cached_ids', None)
        (directory / 'metrics.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in metrics))
        host.write(directory / 'manifest.json', read(job / 'manifest.json'))
        return metrics
    except Exception as error:
        host.write(directory / 'failure.json', {
            'error': re.sub(r'[A-Za-z0-9.-]+\.ts\.net', '[private-host]', str(error)),
            'error_type': type(error).__name__, 'last_verified_commit': done - 1 if done else None,
            'verified_commit_count': done,
        })
        raise
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.terminate()
        subprocess.run(['docker', 'rm', '-f', name + '-worker'], capture_output=True, timeout=15)
        for role, path in paths.items():
            sanitize(path, directory / (role + '.log'))
        (PRIVATE / (name + '.env')).unlink(missing_ok=True)


def prime(trials):
    # Scope the warm cache to examples authorized by the declared guest-only trials.
    solo = next(trial for trial in trials if trial['mode'] == 'guest-solo')
    rows = {r['id']: r for step in range(solo['warmup'] + solo['measured'])
            for r in scheduling.global_rows(POOLS, step, 32)}
    archive = PRIVATE / 'benchmark-cache.zip'
    import hashlib
    with ZipFile(archive, 'w', ZIP_DEFLATED) as cache:
        for key, row in rows.items():
            assert not row.get('host_only')
            relative = 'examples/' + hashlib.sha256(key.encode()).hexdigest() + '.json'
            data = json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
            path = HOST_CACHE / relative
            path.parent.mkdir(exist_ok=True)
            if path.exists():
                assert path.read_bytes() == data
            else:
                path.write_bytes(data)
            cache.writestr(relative, data)
    upload(archive, 'benchmark-cache.zip')
    colab('exec', '--timeout', '90',
          input=b"from zipfile import ZipFile\nwith ZipFile('/content/se315/benchmark-cache.zip') as z:\n    z.extractall('/content/se315/cache')\n")
    host.write(OUT / 'benchmark-cache.json', {'examples': len(rows), 'zip_bytes': archive.stat().st_size,
               'scope': 'Only example objects in authorized guest-solo training membership, preloaded before timing.'})


def benchmark_suite():
    assert read(OUT / 'six-update-audit.json')['protocol_pass']
    schedule = PRIVATE / 'paired-schedule.json'
    command(sys.executable, 'paired_benchmark.py', '--batch', '32', '--output', str(schedule))
    trials = [t for t in read(schedule)['trials'] if t['mode'] != 'adaptive-prefetch']
    bench = OUT / 'benchmark'
    bench.mkdir(exist_ok=True)
    prime(trials)
    expected = None
    summaries = []
    for trial in trials:
        name = 'wan-' + trial['name']
        directory = bench / name
        directory.mkdir()
        host.create(name, PORT, 35, False, 'adaptive' if trial['mode'] == 'adaptive' else 'equal',
                    32, 'off', ','.join(trial['start_workers']))
        try:
            rows = run_job(name, directory)
        finally:
            stop_job(name)
        signature = [(r['plan']['global_examples'], r['valid_targets']) for r in rows]
        if expected is None:
            expected = signature
        assert signature == expected
        if summaries:
            assert rows[0]['workers'][0]['adapter_sha256'] == summaries[0]['initial_adapter_sha256']
        assert all(not worker['data_files_fetched'] and not worker['data_transfer_bytes']
                   for row in rows for worker in row['workers']), 'benchmark cache was not warm'
        measured = rows[trial['warmup']:]
        measured_targets = sum(r['valid_targets'] for r in measured)
        seconds = sum(r['coordinator_step_seconds'] for r in measured)
        splits = [row['plan']['split'] for row in rows]
        workers = {}
        fields = ('actual_compute_seconds', 'adapter_download_seconds', 'gradient_upload_seconds',
                  'data_ready_wait_seconds', 'peer_wait_seconds', 'coordinator_wait_seconds')
        for role in trial['start_workers']:
            timings = records(directory / (role + '.jsonl'))[trial['warmup']:]
            assert [t['step'] for t in timings] == list(range(trial['warmup'], 35))
            workers[role] = {k: statistics.median(t[k] for t in timings) for k in fields}
        summaries.append({'block': trial['block'], 'mode': trial['mode'], 'elapsed_seconds': seconds,
                          'valid_targets': measured_targets, 'targets_per_second': measured_targets / seconds,
                          'splits': splits, 'last_ten_splits': splits[-10:],
                          'median_worker_seconds': workers,
                          'initial_adapter_sha256': rows[0]['workers'][0]['adapter_sha256']})
        host.write(bench / 'trials.json', summaries)
    modes = {mode: [row['targets_per_second'] for row in summaries if row['mode'] == mode]
             for mode in ('host-solo','guest-solo','equal','adaptive')}
    medians = {mode: statistics.median(values) for mode, values in modes.items()}
    faster = max(('host-solo','guest-solo'), key=medians.get)
    host.write(bench / 'summary.json', {'block_throughput': modes, 'median_throughput': medians,
               'faster_solo': faster, 'adaptive_over_fixed': medians['adaptive'] / medians['equal'],
               'adaptive_over_faster_solo': medians['adaptive'] / medians[faster],
               'paired_adaptive_over_fixed': [a / e for a,e in zip(modes['adaptive'],modes['equal'])],
               'paired_adaptive_over_selected_solo': [a / s for a,s in zip(modes['adaptive'],modes[faster])]})


if __name__ == '__main__':
    if sys.argv[1] == 'six':
        run_job(FIRST, OUT)
    else:
        benchmark_suite()
