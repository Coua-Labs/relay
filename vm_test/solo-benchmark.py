"""Compare solo and two-worker modes using the existing local VM lab harness."""

import argparse
from contextlib import ExitStack
import ctypes
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time


MODES = {
    'a': (False, {'host': 'host'}),
    'b': (True, {'host': 'host'}),
    'c': (True, {'host': 'host', 'guest': 'host'}),
    'd': (True, {'host': 'host', 'guest': 'guest'}),
}


def load_harness(pilot, lab, output, batch):
    sys.path[:0] = [str(pilot), str(lab / 'AppSandbox/headless-api')]
    os.environ['PYTHONPATH'] = os.pathsep.join(sys.path[:2])
    os.chdir(pilot)
    spec = spec_from_file_location('vm_lab', lab / 'run-batch8192.py')
    runner = module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.RUNS, runner.BATCH = output, batch
    return runner


def send(runner, lane, source, target):
    command = f'umask 077; cat > ~/project5/{target}'
    runner.checked(runner.LAB / 'vm-guest.py', runner.VMS[lane], '--send', source, command)


def collect_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
            if line.startswith('{')]


def trial(runner, name, mode):
    out = runner.RUNS
    prefetch, lanes = MODES[mode]
    job = runner.create_job(name, tuple(lanes), prefetch)
    started = None
    children = {}
    try:
        runner.host.start(name)
        for role, lane in lanes.items():
            token = json.loads((job / 'secrets.json').read_bytes())[role]
            with tempfile.NamedTemporaryFile('w', delete=False, dir=Path('private'), newline='\n') as file:
                file.write(f'PILOT_ROLE={role}\nPILOT_TOKEN={token}\nPILOT_URL={runner.URL}\n')
            secret = Path(file.name)
            try:
                send(runner, lane, secret, f'feature1-{role}.env')
            finally:
                secret.unlink()
        trace = out / 'host-relay.jsonl'
        offset = trace.stat().st_size
        started, epoch = time.perf_counter(), time.time()
        for role, lane in lanes.items():
            if role == 'guest':
                runner.first_assignment(trace, offset, children['host'])
            command = f'bash ~/project5/feature1-{role}.sh train {name}-{role}'
            children[role] = runner.spawn(out / f'{name}-{role}.log', runner.guest(lane, command))
        samples = []
        while time.perf_counter() - started < 2700:
            states = [p.poll() for p in children.values()]
            if any(code not in (0, None) for code in states):
                raise RuntimeError('Worker exited unsuccessfully. See the per-worker log.')
            if states == [0] * len(children):
                break
            sample = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
                        '--format=csv,noheader,nounits'], text=True)
            samples.append(int(sample.splitlines()[0]))
            time.sleep(.5)
        else:
            raise TimeoutError('Worker runtime exceeded the historical 45-minute limit.')
        elapsed = time.perf_counter() - started
        metrics = collect_rows(job / 'metrics.jsonl')
        receipt_audit = runner.audit(job, runner.ASSETS)
        worker_steps = {}
        static = ('step', 'count', 'data_ready_wait_seconds', 'actual_compute_seconds',
                  'data_transfer_bytes', 'data_transfer_seconds', 'prefetch_overlap_seconds')
        for role, lane in lanes.items():
            path = out / f'{name}-{role}.jsonl'
            with path.open('wb') as output:
                subprocess.run(runner.guest(lane, f'cat ~/project5/logs/{name}-{role}.jsonl'),
                               stdout=output, check=True)
            worker_steps[role] = [{key: row[key] for key in static} for row in collect_rows(path)]
        return dict(job=name, mode=mode, prefetch=prefetch, physical_gpus=1, roles=lanes,
                    batch=runner.BATCH, whole_job_seconds=elapsed,
                    first_commit_seconds=metrics[0]['commit_recorded_unix'] - epoch,
                    commit_elapsed_seconds=[m['commit_recorded_unix'] - epoch for m in metrics],
                    peak_host_vram_mib=max(samples), workers=worker_steps, receipt_audit=receipt_audit)
    finally:
        for role, process in children.items():
            if process.poll() is None:
                subprocess.run(runner.guest(lanes[role], f'docker stop -t 2 p5-{name}-{role}'),
                               capture_output=True, timeout=35)
                process.terminate()
        runner.host.docker('stop', runner.host.config(name)['container'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('pilot', 'lab', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--prefix', default='f1vm')
    parser.add_argument('--orders', nargs='+', default=['abcd', 'bdac', 'cdba'])
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z0-9-]{1,14}', args.prefix) or any(
            not order or set(order) - MODES.keys() or len(set(order)) != len(order) for order in args.orders):
        parser.error('Use a short lowercase prefix and distinct mode letters a, b, c, d per block.')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    runner = load_harness(args.pilot.resolve(), args.lab.resolve(), out, args.batch)
    lanes = {lane for order in args.orders for mode in order for lane in MODES[mode][1].values()}
    runner.VMS = {lane: vm for lane, vm in runner.VMS.items() if lane in lanes}
    keep_awake = ctypes.windll.kernel32.SetThreadExecutionState
    if not keep_awake(0x80000001):
        raise OSError('Cannot keep the benchmark host awake.')
    with ExitStack() as cleanup:
        cleanup.callback(keep_awake, 0x80000000)
        for role in runner.VMS:
            deadline = time.monotonic() + 90
            while subprocess.run(runner.guest(role, 'true'), capture_output=True, timeout=20).returncode:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'VM lane {role} did not become SSH-ready.')
                time.sleep(2)
        for lane in runner.connect_lanes():
            cleanup.callback(lane.terminate)
        for vm in runner.VMS:
            send(runner, vm, runner.ASSETS / 'source.json', 'expanded-source.json')
        with tempfile.TemporaryDirectory() as tmp:
            template = (runner.LAB / 'guest-worker-8192.sh').read_text()
            for role in ('host', 'guest'):
                script = Path(tmp) / f'feature1-{role}.sh'
                script.write_text(template.replace('vm8192-*', f'{args.prefix}-*')
                                  .replace('worker.env', f'feature1-{role}.env'), newline='\n')
                for vm in runner.VMS:
                    send(runner, vm, script, script.name)
        records = []
        for block, order in enumerate(args.orders, 1):
            for mode in order:
                name = f'{args.prefix}-{block}-{mode}'
                print(f'Block {block}, mode {mode}, batch {args.batch}', flush=True)
                try:
                    row = trial(runner, name, mode)
                except (RuntimeError, TimeoutError, OSError, subprocess.SubprocessError) as error:
                    row = {'job':name, 'mode':mode, 'failure':type(error).__name__}
                records.append(dict(row, block=block))
                runner.host.write(out / 'trials.json', records)
                print(f'Finished {name}: {row.get("whole_job_seconds", row.get("failure"))}', flush=True)


if __name__ == '__main__':
    main()
