"""P2 fault checks over actual HTTP with coordinator process death/restart."""
import argparse
import base64
import copy
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import urllib.error

import session
import train
import worker


def port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def run(root, artifacts, archive, image_id, output, device):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    c = {'workload': 'fixture', 'precision': 'fp64', 'seed': 315, 'optimizer': 'adamw', 'lr': .01}
    model = train.build(c, device=device)
    rows = {r['id']: r for role in ('host', 'guest') for r in json.loads((Path(artifacts)/f'data/{role}.json').read_text())}
    tests = []
    final = {}
    for scenario in ['clean', 'duplicate_stale_conflict', 'guest_interruption', 'restart_pending', 'before_commit', 'after_commit']:
        job = root / scenario
        session.create(job, artifacts, archive, image_id, 'fixture', 'fp64', 3, 'adamw')
        tokens = json.loads((job/'secrets.json').read_text())
        address = 'http://127.0.0.1:' + str(port())
        server = None
        server_log = open(job/'server.log', 'w')

        def start(crash=None):
            nonlocal server
            env = dict(os.environ)
            if crash:
                env['PILOT_CRASH'] = crash
            server = subprocess.Popen([sys.executable, 'session.py', 'serve', '--root', str(job),
                '--bind', '127.0.0.1', '--port', address.rsplit(':', 1)[1]], env=env, stdout=server_log, stderr=server_log)
            deadline = time.monotonic()+60
            while time.monotonic() < deadline:
                try:
                    worker.request(address, '/status', tokens['host'])
                    return
                except Exception:
                    if server.poll() is not None:
                        raise RuntimeError((job/'server.log').read_text())
                    time.sleep(.1)
            raise TimeoutError('coordinator startup')

        def stop():
            server.terminate()
            server.wait(timeout=10)

        def status():
            return worker.request(address, '/status', tokens['host'])[0]

        def rejection(payload, reason):
            try:
                worker.request(address, '/result', tokens['guest'], payload)
                raise AssertionError('unexpected acceptance: '+reason)
            except urllib.error.HTTPError as e:
                message = json.load(e)['error']
                assert e.code == 409 and reason in message, message
                return message

        start(scenario if scenario in ('before_commit', 'after_commit') else None)
        events = []
        try:
            for step in range(3):
                assignments = {r: worker.request(address, '/assignment', tokens[r])[0] for r in ('host','guest')}
                payloads = {r: worker.result(model, [rows[k] for k in assignments[r]['examples']], assignments[r], 1)
                            for r in ('host', 'guest')}
                worker.request(address, '/result', tokens['host'], payloads['host'])
                assert status()['step'] == step
                if step == 0:
                    if scenario == 'duplicate_stale_conflict':
                        # Reject stale versions, wrong counts, nonfinite gradients before accepting guest.
                        bad = copy.deepcopy(payloads['guest']); bad['version'] += 1
                        events.append(rejection(bad, 'stale'))
                        bad = copy.deepcopy(payloads['guest']); bad['count'] += 1
                        events.append(rejection(bad, 'count'))
                        bad = copy.deepcopy(payloads['guest'])
                        g = train.unpack(base64.b64decode(bad['gradients']))
                        next(iter(g.values())).view(-1)[0] = float('nan')
                        bad['gradients'] = base64.b64encode(train.pack(g)).decode()
                        events.append(rejection(bad, 'invalid gradient'))
                        reply = worker.request(address, '/result', tokens['host'], payloads['host'])[0]
                        assert reply['duplicate'] and reply['step'] == 0
                    if scenario == 'guest_interruption':
                        cache = job/'guest-cache'; cache.mkdir()
                        (cache/'data').mkdir()
                        shutil.copyfile(Path(artifacts)/'data/guest.json', cache/'data/guest.json')
                        # Worker verifies every assigned file, so copy its permitted metadata too.
                        shutil.copyfile(Path(artifacts)/'source.json', cache/'source.json')
                        marker = job/'interrupted.marker'
                        env = dict(os.environ, PILOT_TOKEN=tokens['guest'], PILOT_INTERRUPT_MARKER=str(marker))
                        child = subprocess.Popen([sys.executable, 'worker.py', '--url', address, '--cache', str(cache),
                            '--role', 'guest', '--device', device, '--log', str(job/'worker.jsonl')], env=env,
                            stdout=server_log, stderr=server_log)
                        deadline=time.monotonic()+60
                        while not marker.exists() and time.monotonic()<deadline and child.poll() is None:
                            time.sleep(.1)
                        assert marker.exists(), (job/'server.log').read_text()
                        child.kill(); child.wait(timeout=10)
                        assert status()['pending'] == ['host'] and status()['step'] == 0
                        events.append({'killed_after': marker.read_text(), 'status': status()})
                    if scenario == 'restart_pending':
                        before = status(); stop(); start()
                        assert status() == before
                        events.append({'before_restart': before, 'after_restart': status()})
                try:
                    worker.request(address, '/result', tokens['guest'], payloads['guest'])
                except Exception:
                    if not (step == 0 and scenario in ('before_commit','after_commit')):
                        raise
                    server.wait(timeout=10)
                    assert server.returncode == (71 if scenario == 'before_commit' else 72)
                    start()
                    after = status()
                    expected = 0 if scenario == 'before_commit' else 1
                    assert after['step'] == expected, after
                    replay = worker.request(address, '/result', tokens['guest'], payloads['guest'])[0]
                    assert replay['duplicate'] and replay['step'] == 1
                    events.append({'restart_status': after, 'replayed_result': replay})
                assert status()['committed_steps'] == list(range(step+1)), status()
                if step == 0 and scenario == 'duplicate_stale_conflict':
                    reply = worker.request(address, '/result', tokens['guest'], payloads['guest'])[0]
                    assert reply['duplicate'] and reply['committed_steps'] == [0]
                    bad = copy.deepcopy(payloads['guest']); bad['loss_sum'] += 1
                    events.append(rejection(bad, 'conflicting duplicate'))
            authority = session.Authority(job)
            final[scenario] = authority.state
            comparison = train.compare(final['clean']['adapter'], final[scenario]['adapter'], 0, 0)
            assert comparison['pass'], comparison
            for index, state in final['clean']['optimizer']['state'].items():
                for k, v in state.items():
                    assert train.torch.equal(v, final[scenario]['optimizer']['state'][index][k]), k
            assert final[scenario]['cursor'] == final['clean']['cursor'] == 12
            authority.db.close()
            tests.append({'scenario': scenario, 'pass': True, 'committed_steps': status()['committed_steps'],
                          'final_parameters': comparison, 'optimizer_state_exact_match': True, 'events': events})
        finally:
            stop(); server_log.close()
    # Denominator and zero-count edge gate.
    reference = train.build(c, device=device)
    opt = train.optimizer(train.params(reference).values(), c)
    pools = {r: json.loads((Path(artifacts)/f'data/{r}.json').read_text()) for r in ('host','guest')}
    for step in range(3):
        batch = [pool[(4*step+i)%len(pool)] for pool in pools.values() for i in range(4)]
        gradients,n,_,_ = train.gradients(reference,batch,8)
        for k,p in train.params(reference).items():
            p.grad = (gradients[k]/n).to(p.device)
        opt.step()
    reference_comparison = train.compare(train.snapshot(reference),final['clean']['adapter'],1e-10,1e-8)
    assert reference_comparison['pass'], reference_comparison
    z = {k: v*0 for k,v in final['clean']['adapter'].items()}
    assert all((v == 0).all() for v in train.aggregate([(z,0),(z,3)]).values())
    try:
        train.aggregate([(z,0),(z,0)])
        raise AssertionError('empty global batch accepted')
    except ValueError:
        pass
    out = {'pass': True, 'topology': 'one-host HTTP; separate coordinator and interrupted guest process',
        'device': device, 'precision': 'fp64', 'tests': tests,
        'optimizer': 'adamw', 'concatenated_reference': reference_comparison,
        'edge_checks': ['zero-count contribution', 'empty global count rejected']}
    Path(output).write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(out))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True)
    p.add_argument('--artifacts',required=True)
    p.add_argument('--archive',required=True)
    p.add_argument('--image-id',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    run(a.root,a.artifacts,a.archive,a.image_id,a.output,a.device)
