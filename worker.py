"""Pull assignments and return only trainable gradient sums; never step an optimizer."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

import train


def request(url, route, token, payload=None):
    raw = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode() if payload is not None else None
    req = urllib.request.Request(url.rstrip('/') + route, data=raw,
        headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    return json.loads(data), len(raw or b''), len(data)


def result(model, rows, assignment, microbatch, *, tuning=None, profile=None):
    profile = profile or train.CAUSAL_V1
    blob = base64.b64decode(assignment['adapter'])
    assert hashlib.sha256(blob).hexdigest() == assignment['adapter_sha256']
    profile.restore(model, profile.decode(blob))
    grads, count, loss, seconds = (tuning.gradients(model, rows) if tuning
                                  else profile.gradients(model, rows, microbatch))
    gradient_blob = profile.encode(grads)
    payload = {k: assignment[k] for k in ('job', 'step', 'version', 'assignment', 'worker', 'adapter_sha256')}
    payload.update(count=count, loss_sum=loss, compute_seconds=seconds,
                   gradients=base64.b64encode(gradient_blob).decode())
    if tuning:
        payload.update(tuning.telemetry())
    return payload


def run(url, cache, role, token, device, log, stop_after=None, smoke_only=False):
    manifest, _, manifest_bytes = request(url, '/manifest', token)
    if manifest['schema']>=2:
        from adaptive_worker import run as adaptive_run
        return adaptive_run(url,cache,role,token,device,log,manifest,smoke_only,manifest_bytes)
    config = manifest['training']
    cache = Path(cache)
    # Verify again inside the exact runtime before reading model/data.
    from prepare import digest
    for f in manifest['files']:
        assert digest(cache / f['path']) == f['sha256'], f['path']
    rows = {r['id']: r for r in json.loads((cache / f'data/{role}.json').read_text())}
    profile = train.workload_profile(config)
    model = profile.build(config, str(cache / 'model'), device)
    pending = None
    completed = set()
    traffic = {'adapter_bytes': 0, 'gradient_bytes': 0, 'control_json_bytes': manifest_bytes,
               'http_body_upload_bytes': 0, 'http_body_download_bytes': manifest_bytes}
    while True:
        try:
            assignment, up, down = request(url, '/assignment', token)
            traffic['http_body_download_bytes'] += down
            traffic['control_json_bytes'] += down - len(assignment.get('adapter', ''))
            if assignment.get('done'):
                break
            if assignment.get('waiting'):
                time.sleep(.1)
                continue
            step = assignment['step']
            if step in completed:
                time.sleep(.1)
                continue
            if pending is None or pending['step'] != step:
                traffic['adapter_bytes'] += len(base64.b64decode(assignment['adapter']))
                pending = result(model, [rows[k] for k in assignment['examples']], assignment, config['microbatch'], profile=profile)
                traffic['gradient_bytes'] += len(base64.b64decode(pending['gradients']))
            reply, up, down = request(url, '/result', token, pending)
            traffic['http_body_upload_bytes'] += up
            traffic['http_body_download_bytes'] += down
            traffic['control_json_bytes'] += up - len(pending['gradients']) + down
            event = {k: v for k, v in pending.items() if k != 'gradients'}
            event.update(reply=reply, traffic=dict(traffic), gpu=train.torch.cuda.get_device_name() if device == 'cuda' else None)
            with open(log, 'a', encoding='utf-8') as f:
                f.write(json.dumps(event) + '\n')
            completed.add(step)
            pending = None
            if stop_after is not None and len(completed) >= stop_after:
                break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            # Resend the identical payload after a lost acknowledgement.
            if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 409):
                raise
            time.sleep(1)
    print(json.dumps({'worker': role, 'completed_submissions': sorted(completed), 'traffic': traffic}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--url', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--role', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--log', default='/cache/worker.jsonl')
    p.add_argument('--stop-after', type=int)
    p.add_argument('--smoke-only',action='store_true')
    a = p.parse_args()
    run(a.url, a.cache, a.role, os.environ['PILOT_TOKEN'], a.device, a.log, a.stop_after,a.smoke_only)
