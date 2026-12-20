"""Single-job CPU authority and authenticated pull protocol. Trusted two-person pilot."""
import argparse
import base64
import hashlib
import hmac
import io
import json
import os
import re
from pathlib import Path
import secrets
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
import train
from prepare import digest, write


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(x):
    return hashlib.sha256(x).hexdigest()


def serialize(x):
    out = io.BytesIO()
    torch.save(x, out)
    return out.getvalue()


def deserialize(x):
    return torch.load(io.BytesIO(x), map_location='cpu', weights_only=True)


class Authority:
    def __init__(self, directory):
        self.root = Path(directory)
        self.manifest = json.loads((self.root / 'manifest.json').read_text())
        self.locations = json.loads((self.root / 'locations.json').read_text())
        self.artifacts = Path(self.locations['artifacts'])
        self.config = self.manifest['training']
        self.profile = train.workload_profile(self.config)
        self.db = sqlite3.connect(self.root / 'state.sqlite', check_same_thread=False)
        if os.environ.get("SE315_ROLLBACK_JOURNAL") == "1":
            self.db.execute("PRAGMA journal_mode=DELETE")
        else:
            self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute('PRAGMA synchronous=FULL')
        self.lock = threading.RLock()
        self.rows = self.profile.prepare_pools(self.artifacts)
        self.byid = {r['id']: r for rows in self.rows.values() for r in rows}
        blob = self.db.execute('SELECT blob FROM state WHERE id=1').fetchone()[0]
        self.state = deserialize(blob)
        self.p = {k: torch.nn.Parameter(v.clone()) for k, v in self.state['adapter'].items()}
        self.restore_optimizer()
        self.evaluation_replica = None
        self.clients_live = {}  # Heartbeats are observability, not optimizer state.

    def restore_optimizer(self):
        self.opt = self.profile.optimizer(self.p.values(), self.config)
        self.scheduler = self.profile.scheduler(self.opt, self.config)
        self.opt.load_state_dict(self.state['optimizer'])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(self.state['scheduler'])

    def advance_optimizer(self):
        self.profile.before_optimizer(self.p.values())
        self.opt.step()
        if self.scheduler is not None:
            self.scheduler.step()

    def optimizer_checkpoint(self):
        state = {'optimizer': self.opt.state_dict()}
        if self.scheduler is not None:
            state['scheduler'] = self.scheduler.state_dict()
        return state

    def workload_metrics(self, entries):
        result = {self.profile.weight_metric: sum(entry[2] for entry in entries)}
        if 'workload_contract' in self.config:
            result.update(work_units=sum(json.loads(entry[3])['_work_units'] for entry in entries),
                          work_unit=self.profile.work_unit)
        if self.config.get('reduction') == 'sum':
            result['loss_reduction'] = 'sum'
        return result

    def interval_evaluation(self, state):
        interval = self.config.get('evaluation_interval', 0)
        if not interval or state['step'] % interval:
            return {}
        if self.evaluation_replica is None:
            self.evaluation_replica = self.profile.build(self.config, self.artifacts / 'model')
        self.profile.restore(self.evaluation_replica, state['adapter'])
        metrics = self.profile.evaluate(self.evaluation_replica, self.artifacts)
        return {'evaluation': {name: value for name, value in metrics.items()
                               if name not in ('example', 'examples')}}

    def keep_checkpoint(self, step, blob):
        interval = self.config.get('checkpoint_interval', 0)
        if interval and step % interval == 0:
            self.db.execute('INSERT INTO checkpoint_history VALUES(?,?)', (step, blob))

    def assignment(self, role):
        n = self.config['global_batch'] // 2
        offset = self.state['cursor']
        pool = self.rows[role]
        ids = [pool[(offset + i) % len(pool)]['id'] for i in range(n)]
        key = {'job': self.manifest['job'], 'step': self.state['step'],
               'version': self.state['version'], 'assignment': sha(canonical([role, ids]))}
        adapter = self.profile.encode(self.state['adapter'])
        return dict(key, worker=role, examples=ids, adapter_sha256=sha(adapter),
                    adapter=base64.b64encode(adapter).decode())

    def status(self):
        last = self.db.execute('SELECT metadata FROM commits ORDER BY step DESC LIMIT 1').fetchone()
        commit = json.loads(last[0]) if last else {}
        result = {'job': self.manifest['job'], 'step': self.state['step'],
            'version': self.state['version'], 'cursor': self.state['cursor'],
            'committed_steps': [x[0] for x in self.db.execute('SELECT step FROM commits ORDER BY step')],
            'pending': [x[0] for x in self.db.execute('SELECT worker FROM receipts WHERE step=?', (self.state['step'],))],
            'last_commit_recorded_unix': commit.get('commit_recorded_unix'),
            'last_allocation': {role: len(rows) for role, rows in commit.get('plan', {}).get('assignments', {}).items()}}
        if self.db.execute("SELECT 1 FROM sqlite_master WHERE name='clients'").fetchone():
            result['clients'] = {r: json.loads(blob) for r, blob in self.db.execute('SELECT worker,metadata FROM clients')}
            result['clients'].update(self.clients_live)
        return result

    def current_receipts(self):
        return self.db.execute('SELECT worker,blob,count,metadata FROM receipts WHERE step=? ORDER BY worker',
                               (self.state['step'],)).fetchall()

    def ready_to_commit(self, entries):
        expected = self.config.get('workers', ['host', 'guest'])
        return bool(expected) and {row[0] for row in entries} == set(expected)

    def submit(self, role, payload, receive_seconds=0):
        if any(key.startswith('_') for key in payload):
            raise ValueError('reserved receipt metadata field')
        if payload.get('worker') != role:
            raise ValueError('worker mismatch')
        key = {k: payload[k] for k in ('job', 'step', 'version', 'assignment')}
        keytext = canonical(key).decode()
        raw = base64.b64decode(payload['gradients'], validate=True)
        metadata = {k: v for k, v in payload.items() if k != 'gradients'}
        payload_digest = sha(canonical(metadata) + raw)
        old = self.db.execute('SELECT digest FROM receipts WHERE key=?', (keytext,)).fetchone()
        if old:
            if old[0] != payload_digest:
                raise ValueError('conflicting duplicate')
            entries = self.current_receipts()
            if self.ready_to_commit(entries):
                self.commit(entries)
            return dict(self.status(), duplicate=True)
        if self.config.get('elastic') and role not in self.workers:
            raise ValueError('inactive worker')
        assignment = self.assignment(role)
        if assignment.get('waiting') or key != {k: assignment[k] for k in key}:
            raise ValueError('stale or incorrect assignment/version')
        if payload['adapter_sha256'] != assignment['adapter_sha256']:
            raise ValueError('adapter digest mismatch')
        rows = [self.byid[k] for k in assignment['examples']]
        if 'policy' in self.config and payload.get('examples') != assignment['examples']:
            raise ValueError('example list does not match checkpointed assignment')
        if payload['count'] != self.profile.gradient_weight(rows):
            raise ValueError('gradient weight mismatch' if 'workload_contract' in self.config
                             else 'shifted target count mismatch')
        gradients = self.profile.decode(raw)
        if gradients.keys() != self.p.keys():
            raise ValueError('gradient schema mismatch')
        for k, v in gradients.items():
            if v.shape != self.p[k].shape or v.dtype != self.p[k].dtype or not torch.isfinite(v).all():
                raise ValueError('invalid gradient tensor ' + k)
        stored_metadata=dict(metadata)
        if 'workload_contract' in self.config:
            stored_metadata.update(_work_units=self.profile.work(rows))
        if 'policy' in self.config:
            stored_metadata.update(_receive_seconds=receive_seconds,
                _arrival_elapsed_seconds=time.perf_counter()-self.step_started)
        with self.db:
            self.db.execute('INSERT INTO receipts VALUES(?,?,?,?,?,?,?)',
                (keytext, payload_digest, key['step'], role, raw, payload['count'], canonical(stored_metadata)))
        entries = self.current_receipts()
        if self.ready_to_commit(entries):
            self.commit(entries)
        return dict(self.status(), duplicate=False)

    def commit(self, entries):
        parts = [(self.profile.decode(x[1]), x[2]) for x in entries]
        mean = self.profile.reduce(parts)
        for k, p in self.p.items():
            p.grad = mean[k]
        start = time.perf_counter()
        self.advance_optimizer()
        step = self.state['step']
        state = {'step': step + 1, 'version': self.state['version'] + 1,
            'cursor': self.state['cursor'] + self.config['global_batch'] // 2,
            'adapter': {k: v.detach().clone() for k, v in self.p.items()},
            **self.optimizer_checkpoint()}
        details = {'step': step, **self.workload_metrics(entries),
            'commit_recorded_unix': time.time(),
            'gradient_bytes': sum(len(x[1]) for x in entries),
            'adapter_bytes': len(self.profile.encode(state['adapter'])),
            'workers': [json.loads(x[3]) for x in entries]}
        # Fault hooks are used only by isolated integration tests. Crash before COMMIT rolls back.
        with self.db:
            self.db.execute('UPDATE state SET blob=? WHERE id=1', (serialize(state),))
            self.db.execute('INSERT INTO commits VALUES(?,?)', (step, canonical(details)))
            if os.environ.get('PILOT_CRASH') == 'before_commit':
                os._exit(71)
        self.state = state
        if os.environ.get('PILOT_CRASH') == 'after_commit':
            os._exit(72)
        details['optimizer_commit_seconds'] = time.perf_counter() - start
        details['commit_ack_unix'] = time.time()
        with open(self.root / 'metrics.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(details) + '\n')


def create(root, artifacts, archive, image_id, workload, precision, steps, optimizer_name=None, options=None,
           submitted=None, loaded_archive=None, runtime_spec=None):
    root, artifacts = Path(root), Path(artifacts)
    root.mkdir(parents=True, exist_ok=False)
    # Local-only location record avoids symlink privileges and large source copies.
    write(root / 'locations.json', {'artifacts': str(artifacts.resolve()), 'archive': str(Path(archive).resolve())})
    config = {'workload': workload, 'precision': precision, 'seed': 315, 'global_batch': 8,
        'microbatch': 1, 'optimizer': 'sgd' if workload == 'fixture' else 'adamw',
        'lr': .01 if workload == 'fixture' else .0001, 'weight_decay': 0, 'max_steps': steps,
        'window': 128, 'lora_rank': 4, 'lora_alpha': 8, 'lora_dropout': 0,
        'batch_policy': 'fixed even/odd pools, cyclic full batches, no shuffle, drop source tail',
        'tf32': False, 'stochastic_operations': False}
    if optimizer_name:
        config['optimizer'] = optimizer_name
    if options:
        config.update(options)
        active = config.get('workers', ['host', 'guest'])
        batch = config['global_batch']
        if batch < len(active) or (config.get('workload_contract', 'causal-lora-v1') == 'causal-lora-v1' and batch % 2):
            raise ValueError('global batch must accommodate all active workers and be even for legacy jobs')
        if not active or len(set(active))!=len(active):
            raise ValueError('active workers must be nonempty and distinct')
        if not all(re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,31}',w) for w in active):
            raise ValueError('unsafe worker identifier')
    profile = train.workload_profile(config)
    pools = profile.prepare_pools(artifacts)
    if config.get("worker_optimization") and config.get('workload_contract') != 'torch-supervised-v1':
        config["tuning_window"] = max(profile.input_size(row) for pool in pools.values() for row in pool)
    files = []
    for path in sorted(artifacts.rglob('*')):
        if not path.is_file() or '.cache' in path.parts or 'source' in path.parts:
            continue
        rel = path.relative_to(artifacts).as_posix()
        if rel.startswith('model/') or (not submitted and (rel.startswith('data/') or rel == 'source.json')):
            kind = 'dataset' if rel.startswith('data/') else 'model' if rel.startswith('model/') else 'metadata'
            if kind == 'model' and any(x in path.name for x in ('tokenizer', 'vocab', 'merges')):
                kind = 'tokenizer'
            roles = config.get('workers', ['host', 'guest'])
            if rel.startswith('data/'):
                roles = ['guest'] if rel == 'data/guest.json' else ['host']
            files.append({'path': rel, 'sha256': digest(path), 'bytes': path.stat().st_size,
                          'kind': kind, 'roles': roles})
    image = {'id': image_id, 'platform': 'linux/amd64'}
    if runtime_spec:
        if not submitted or loaded_archive or not re.fullmatch(r"[a-f0-9]{64}", runtime_spec):
            raise ValueError("A staged project and valid runtime specification are required.")
        image.update(archive_kind="upstream-runtime-v1", runtime_spec_sha256=runtime_spec)
    else:
        if loaded_archive:
            if not submitted or config.get("workers") != ["host"]:
                raise ValueError("A local-only notebook job is required to use an already loaded runtime.")
            archive_bytes, archive_sha256 = loaded_archive
        else:
            archive_bytes, archive_sha256 = Path(archive).stat().st_size, digest(archive)
        image.update(archive_sha256=archive_sha256, archive_bytes=archive_bytes, archive_path="worker.tar.gz")
    manifest = {'schema': 2 if 'policy' in config else 1, 'job': secrets.token_hex(12), 'image': image,
        'source': json.loads((artifacts / 'source.json').read_text()), 'files': files, 'training': config}
    write(root / 'manifest.json', manifest)
    write(root / 'secrets.json', {role: secrets.token_urlsafe(32) for role in dict.fromkeys(['host',*config.get('workers',['host','guest'])])})
    model = profile.build(config, str(artifacts / 'model'))
    adapter = profile.snapshot(model)
    if config.get('workload_contract') in ('causal-lora-v2', 'torch-supervised-v1'):
        config['trainable_parameters'] = sum(value.numel() for value in adapter.values())
        config['parameter_bytes'] = sum(value.numel() * value.element_size() for value in model.parameters())
        if config.get('workload_contract') == 'causal-lora-v2':
            config['tuning_window'] = max(profile.input_size(row) for pool in pools.values() for row in pool)
    if submitted:
        adapter, initial = profile.submitted_initial(model, artifacts, submitted)
        manifest['submission'] = dict(submitted, initial_adapter_sha256=sha(initial))
        write(root / 'manifest.json', manifest)
    parameters = [torch.nn.Parameter(v) for v in adapter.values()]
    opt = profile.optimizer(parameters, config)
    scheduler = profile.scheduler(opt, config)
    state = {'step': 0, 'version': 0, 'cursor': 0, 'adapter': adapter, 'optimizer': opt.state_dict()}
    if scheduler is not None:
        state['scheduler'] = scheduler.state_dict()
    db = sqlite3.connect(root / 'state.sqlite')
    with db:
        db.execute('CREATE TABLE state(id INTEGER PRIMARY KEY, blob BLOB NOT NULL)')
        db.execute('CREATE TABLE receipts(key TEXT PRIMARY KEY,digest TEXT,step INTEGER,worker TEXT,blob BLOB,count INTEGER,metadata BLOB,UNIQUE(step,worker))')
        db.execute('CREATE TABLE commits(step INTEGER PRIMARY KEY, metadata BLOB)')
        db.execute('INSERT INTO state VALUES(1,?)', (serialize(state),))
        if config.get('checkpoint_interval'):
            db.execute('CREATE TABLE checkpoint_history(step INTEGER PRIMARY KEY,blob BLOB NOT NULL)')
    db.close()
    print(json.dumps({'created': manifest['job'], 'trainable_parameters': sum(v.numel() for v in adapter.values()),
                      'adapter_bytes': len(profile.encode(adapter))}))


def serve(root, bind, port, launcher_events=False):
    if 'policy' in json.loads((Path(root)/'manifest.json').read_text())['training']:
        from adaptive import AdaptiveAuthority
        authority=AdaptiveAuthority(root)
    else:
        authority = Authority(root)
    secrets_ = json.loads((Path(root) / 'secrets.json').read_text())
    selection = getattr(authority, 'selection', None)
    elastic = selection if authority.config.get('elastic') else None
    paired_path = Path(root) / 'pairing-host.json'
    enrollment = None
    if paired_path.is_file():
        from pairing import Enrollment, EnrollmentError, Roster
        enrollment = Roster(authority.db, selection.roles[1:]) if selection else Enrollment(authority.db)
        pairing_host = json.loads(paired_path.read_text())['host']
        guest_enrolled = enrollment.status()['state'] == 'enrolled'
    if launcher_events:
        with authority.db:
            authority.db.execute('CREATE TABLE IF NOT EXISTS clients(worker TEXT PRIMARY KEY,metadata BLOB)')
    trace_path = Path(root) / 'coordinator-events.jsonl'
    tracing = authority.config.get('trace_coordinator', False)
    trace_lock = threading.Lock()

    def trace(event, role, step, stamp, **fields):
        if tracing:
            with trace_lock, trace_path.open('ab') as stream:
                stream.write(canonical(dict(event=event, worker=role, step=step,
                                            monotonic_seconds=stamp, **fields)) + b'\n')

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # No credentials, network addresses or request bodies in logs.

        def role(self):
            supplied = self.headers.get('Authorization', '').removeprefix('Bearer ')
            if selection:
                role = next((r for r, token in secrets_.items() if hmac.compare_digest(token, supplied)), None)
                with authority.lock:
                    return role if role == 'host' or role and enrollment and enrollment.enrolled(role) and (
                        not elastic or elastic.lifecycle(role) != 'revoked') else None
            if enrollment is not None and not guest_enrolled:
                return 'host' if hmac.compare_digest(secrets_['host'], supplied) else None
            return next((r for r, token in secrets_.items() if hmac.compare_digest(token, supplied)), None)

        def send(self, code, value, binary=False):
            raw = value if binary else canonical(value)
            self.send_response(code)
            self.send_header('Content-Type', 'application/octet-stream' if binary else 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            if self.path.startswith('/pairing/'):
                self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def pairing(self, method):
            nonlocal guest_enrolled
            path = self.path
            if enrollment is None:
                return self.send(404, {'error': 'This job does not use pairing links.'})
            credential = self.headers.get('Authorization', '').removeprefix('Bearer ')
            credential, _, device = credential.partition('.')
            try:
                action = None
                if method == 'POST' and path == '/pairing/manage':
                    if self.role() != 'host':
                        return self.send(403, {'error': 'Only the host can manage pairing.'})
                    try:
                        length = int(self.headers.get('Content-Length', '0'))
                        if not 0 < length <= 2048:
                            raise ValueError
                        action = json.loads(self.rfile.read(length))['action']
                    except (ValueError, TypeError, KeyError):
                        return self.send(400, {'error': 'Invalid pairing action.'})
                with authority.lock:
                    if action is not None:
                        if selection and selection.plan and not elastic and action != 'status':
                            return self.send(409, {'error': 'The worker group is already selected.'})
                        reply = enrollment.manage(action)
                    elif method == 'POST' and path == '/pairing/redeem':
                        slot = enrollment.authorize(credential, device, redeem=True) or 'guest'
                        guest_enrolled = True
                        if elastic and slot not in elastic.leases:
                            elastic.remember(slot, 'enrolled')
                        if elastic and elastic.lifecycle(slot) == 'revoked':
                            raise EnrollmentError(410, 'This enrollment was revoked.')
                        reply = {'job': authority.manifest['job'], 'token': secrets_[slot], 'role': slot}
                    elif method == 'GET' and path == '/pairing/preview':
                        slot = enrollment.authorize(credential, device) or 'guest'
                        reply = {'manifest': authority.manifest_for(slot), 'host': pairing_host,
                                 'step': authority.state['step'], 'expires': enrollment.status()['expires'],
                                 'execution': bool(selection)}
                    elif method == 'GET' and path.startswith('/pairing/artifact/'):
                        if selection:
                            return self.send(403, {'error': 'Enroll and wait for worker selection.'})
                        enrollment.authorize(credential, device)
                        return True
                    else:
                        return self.send(404, {'error': 'Unknown pairing route.'})
            except EnrollmentError as error:
                return self.send(error.status, {'error': str(error)})
            self.send(200, reply)

        def do_GET(self):
            pairing_asset = self.path.startswith('/pairing/') and self.pairing('GET')
            if self.path.startswith('/pairing/') and not pairing_asset:
                return
            role = 'guest' if pairing_asset else self.role()
            if not role:
                return self.send(401, {'error': 'authentication required'})
            if selection:
                if self.path == '/execution/status':
                    with authority.lock:
                        return self.send(200, selection.status(role))
                if self.path == '/execution/history' and role == 'host':
                    with authority.lock:
                        return self.send(200, selection.history())
                if self.path == '/execution/probe':
                    from execution import PROBE_BYTES
                    return self.send(200, b'\0' * PROBE_BYTES, binary=True)
                if self.path not in (('/status', '/manifest', '/assignment') if elastic else ('/status', '/manifest')) and (
                        not selection.plan or role not in authority.workers):
                    return self.send(403, {'error': 'This device has no training assignment.'})
            if launcher_events and self.path == '/probe':
                return self.send(200, b'\0' * 1094464, binary=True)
            if hasattr(authority,'next_assignment') and self.path=='/next':
                with authority.lock:
                    return self.send(200,authority.next_assignment(role))
            if hasattr(authority,'input_bundle_rows') and self.path.startswith('/input-bundle/'):
                plan_id, _, query = self.path.removeprefix('/input-bundle/').partition('?')
                with authority.lock:
                    rows = authority.input_bundle_rows(role, plan_id)
                if rows is None:
                    return self.send(403, {'error': 'bundle is not authorized for this role and plan'})
                if query:
                    if not authority.config.get('bundle_subset') or not re.fullmatch(r'missing=\d{1,5}(,\d{1,5})*', query):
                        return self.send(400, {'error': 'invalid bundle subset'})
                    selected = [int(value) for value in query.removeprefix('missing=').split(',')]
                    if selected != sorted(set(selected)) or selected[-1] >= len(rows):
                        return self.send(400, {'error': 'subset must use ordered indexes in the authorized plan'})
                    rows = [rows[i] for i in selected]
                return self.send(200, rows)
            if hasattr(authority,'input_path') and self.path.startswith('/examples/'):
                with authority.lock:
                    path=authority.input_path(role,self.path[1:])
                if path is None:
                    return self.send(403,{'error':'example is not in the current or one-batch tentative assignment'})
                time.sleep(authority.config.get('data_latency_seconds',0))
                return self.send(200,path.read_bytes(),binary=True)
            # Static transfers must not hold the optimizer/status lock on a slow WAN.
            artifact = self.path.removeprefix('/pairing') if pairing_asset else self.path
            if artifact.startswith('/artifact/'):
                rel = artifact[len('/artifact/'):]
                allowed = {f['path'] for f in (authority.manifest_for(role) if hasattr(authority,'manifest_for') else authority.manifest)['files'] if role in f['roles']}
                if rel == 'worker.tar.gz' and authority.manifest['image'].get('archive_kind') != 'upstream-runtime-v1':
                    path = Path(authority.locations['archive'])
                elif rel in allowed:
                    path = authority.artifacts / rel
                else:
                    return self.send(403, {'error': 'artifact not assigned'})
                sent = 0
                begin = time.perf_counter()
                try:
                    with path.open('rb') as f:
                        size = path.stat().st_size
                        start = 0
                        requested = self.headers.get('Range')
                        if requested is not None:
                            match = re.fullmatch(r'bytes=(\d{1,19})-', requested)
                            if not match or int(match[1]) >= size:
                                self.send_response(416)
                                self.send_header('Content-Range', f'bytes */{size}')
                                self.send_header('Content-Length', '0')
                                self.end_headers()
                                return
                            start = int(match[1])
                        self.send_response(206 if requested is not None else 200)
                        if requested is not None:
                            self.send_header('Content-Range', f'bytes {start}-{size - 1}/{size}')
                        self.send_header('Accept-Ranges', 'bytes')
                        self.send_header('Content-Length', str(size - start))
                        self.end_headers()
                        f.seek(start)
                        remaining = size - start
                        while remaining and (chunk := f.read(min(remaining, 1024 * 1024))):
                            self.wfile.write(chunk)
                            sent += len(chunk)
                            remaining -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # Interrupted downloads must not print the peer's private address.
                finally:
                    if launcher_events and sent and (rel.startswith("model/") or rel == "worker.tar.gz"):
                        event = {"worker": role, "kind": "runtime" if rel == "worker.tar.gz" else "model",
                                 "bytes_sent": sent, "seconds": time.perf_counter() - begin}
                        with trace_lock, (authority.root / "asset-transfers.jsonl").open("ab") as stream:
                            stream.write(canonical(event) + b"\n")
                return
            if self.path == '/assignment':
                queued=time.perf_counter()
                with authority.lock:
                    acquired=time.perf_counter()
                    if elastic:
                        elastic.tick()
                    elif role in authority.status()['pending']:
                        entries = authority.current_receipts()
                        if authority.ready_to_commit(entries):
                            authority.commit(entries)
                    if authority.state['step']>=authority.config['max_steps']:
                        value={'done':True,**authority.status()}
                    elif (elastic and (not elastic.plan or role not in authority.workers)) or role in authority.status()['pending']:
                        value={'waiting':True,**authority.status()}
                    else:
                        value=authority.assignment(role)
                        if elastic and not value.get('waiting'):
                            elastic.dispatched(role, value)
                    if 'policy' in authority.config:
                        value['_coordinator_queue_seconds']=acquired-queued
                        value['_coordinator_service_seconds']=time.perf_counter()-acquired
                if elastic and role != 'host':
                    value.pop('plan', None)
                assigned = 'adapter' in value
                if assigned:
                    trace('dispatch_begin', role, value['step'], time.perf_counter())
                self.send(200,value)  # A slow adapter receiver must not hold the optimizer lock.
                if assigned:
                    trace('dispatch_write_end', role, value['step'], time.perf_counter())
                return
            with authority.lock:
                if self.path == '/manifest':
                    if hasattr(authority,'manifest_for'):
                        return self.send(200,authority.manifest_for(role))
                    manifest = dict(authority.manifest)
                    manifest['files'] = [f for f in manifest['files'] if role in f['roles']]
                    return self.send(200, manifest)
                if self.path == '/status':
                    status = authority.status()
                    if selection:
                        status['execution_planning'] = True
                        if role == 'host':
                            status['execution'] = selection.status(role)
                        elif elastic:
                            status.pop('plan', None)
                            status['elastic_guest'] = elastic.status(role)
                    if enrollment is not None and role == 'host':
                        status['pairing'] = enrollment.status()
                    return self.send(200, status)
            self.send(404, {'error': 'unknown route'})

        def do_POST(self):
            if self.path.startswith('/pairing/'):
                return self.pairing('POST')
            role = self.role()
            if not role:
                return self.send(401, {'error': 'authentication required'})
            if selection and self.path.startswith('/execution/'):
                try:
                    from execution import PROBE_BYTES
                    size = int(self.headers.get('Content-Length', '0'))
                    if not 0 < size <= PROBE_BYTES:
                        raise ValueError('Invalid planning request size.')
                    raw = self.rfile.read(size)
                    if self.path == '/execution/probe':
                        return self.send(200, {'bytes': len(raw)})
                    value = json.loads(raw)
                    with authority.lock:
                        if elastic and self.path == '/execution/heartbeat':
                            return self.send(200, elastic.heartbeat(role, value))
                        if elastic and role == 'host' and self.path == '/execution/control':
                            if value.get('action') == 'revoke':
                                elastic.revoke(value['role'])
                            elif value.get('action') == 'allow':
                                elastic.allow(value['role'], value['allowed'])
                            else:
                                raise ValueError('Unknown device action.')
                            return self.send(200, elastic.status(role))
                        if self.path == '/execution/device':
                            selection.offer(role, value)
                            if elastic:
                                elastic.tick()
                            return self.send(200, selection.status(role))
                        if self.path == '/execution/start' and role == 'host':
                            return self.send(200, selection.start(value))
                    return self.send(403, {'error': 'Only the host can select the worker group.'})
                except (ValueError, TypeError, KeyError, AttributeError) as error:
                    return self.send(409, {'error': str(error)})
            if selection and (not selection.plan or role not in authority.workers) and (not elastic or self.path != '/result'):
                return self.send(403, {'error': 'This device has no training assignment.'})
            if launcher_events and self.path in ('/client', '/probe'):
                try:
                    size = int(self.headers.get('Content-Length', 0))
                    limit = 8192 if self.path == '/client' else 1094464
                    if not 0 < size <= limit:
                        raise ValueError('payload size limit')
                    begin = time.perf_counter()
                    raw = self.rfile.read(size)
                    if len(raw) != size:
                        raise ValueError('incomplete body')
                    if self.path == '/probe':
                        return self.send(200, {'bytes': len(raw), 'sha256': sha(raw),
                            'server_receive_seconds': time.perf_counter() - begin})
                    value = json.loads(raw)
                    allowed = {'phase', 'gpu_name', 'gpu_uuid', 'driver', 'free_vram_mib', 'image_id', 'cache_condition',
                        'ready_seconds', 'static_bytes', 'error_code', 'precision', 'microbatch',
                        'prefetch_step', 'prefetch_inputs', 'sampled_unix', 'utilization', 'total_vram_mib'}
                    if not isinstance(value, dict) or value.keys() - allowed:
                        raise ValueError('unsupported client fields')
                    if value.get('phase') not in ('preflight', 'downloading', 'verifying', 'Ready', 'running', 'left', 'error', 'complete'):
                        raise ValueError('invalid client phase')
                    for field, maximum in (('sampled_unix', 10**11), ('utilization', 100), ('total_vram_mib', 2**31)):
                        if field in value and value[field] is not None:
                            sample = value[field]
                            if type(sample) not in (int, float) or not 0 <= sample <= maximum:
                                raise ValueError('invalid GPU telemetry')
                    value['observed_unix'] = time.time()
                    with authority.lock:
                        previous = authority.db.execute('SELECT metadata FROM clients WHERE worker=?', (role,)).fetchone()
                        prior=authority.clients_live.get(role,json.loads(previous[0]) if previous else {})
                        combined = dict(prior)
                        combined.update(value)
                        if value['phase'] == 'Ready':
                            combined['ready_observed_unix'] = value['observed_unix']
                        authority.clients_live[role]=combined
                        if any(prior.get(k)!=v for k,v in value.items() if k!='observed_unix'):
                            with authority.db:
                                authority.db.execute('INSERT OR REPLACE INTO clients VALUES(?,?)', (role, canonical(combined)))
                    return self.send(200, {'observed': True})
                except (ValueError, TypeError) as e:
                    return self.send(409, {'error': str(e)})
            if self.path != '/result':
                if self.path=='/telemetry' and hasattr(authority,'next_assignment'):
                    raw=json.loads(self.rfile.read(int(self.headers.get('Content-Length',0))))
                    if set(raw)-{'step','worker','adapter_download_seconds','gradient_upload_seconds','upload_rpc_seconds','coordinator_service_inside_rpc_seconds','coordinator_wait_seconds','data_ready_wait_seconds','peer_wait_seconds','compute_seconds','data_transfer_bytes','data_transfer_seconds','prefetch_overlap_seconds','client_step_seconds'} or raw.get('worker')!=role:
                        return self.send(409,{'error':'telemetry schema'})
                    # Timing receipts must not add one FULL-synchronous optimizer-DB commit
                    # per worker and delay the next adapter. Critical receipts/state remain
                    # in SQLite; this post-commit observability log is flushed, not fsynced.
                    with authority.lock:
                        with open(authority.root/'telemetry.jsonl','a',encoding='utf-8') as f:
                            f.write(canonical(raw).decode()+'\n')
                    return self.send(200,{'observed':True})
                return self.send(404, {'error': 'unknown route'})
            try:
                size = int(self.headers.get('Content-Length', 0))
                if not 0 < size <= 32 * 1024 * 1024:
                    raise ValueError('payload size limit')
                began=time.perf_counter()
                headers_at=began
                payload = json.loads(self.rfile.read(size))
                began=time.perf_counter()
                received=began-headers_at
                with authority.lock:
                    if elastic:
                        elastic.tick()
                    result = authority.submit(role, payload, received)
                if elastic and role != 'host':
                    result.pop('plan', None)
                submitted_at=time.perf_counter()
                result['coordinator_service_seconds']=submitted_at-began
                result['server_receive_seconds']=received
                if tracing:
                    trace('result_headers', role, payload['step'], headers_at, body_bytes=size)
                    trace('receipt_body_ready', role, payload['step'], began)
                    trace('result_accepted', role, payload['step'], submitted_at,
                          committed_version=result['version'], duplicate=result['duplicate'])
                self.send(200, result)
            except (ValueError, KeyError, RuntimeError, sqlite3.IntegrityError) as e:
                self.send(409, {'error': str(e)})

    print(json.dumps({'serving': True, 'port': port}), flush=True)
    with ThreadingHTTPServer((bind, port), Handler) as server:
        if elastic:
            def monitor():
                while True:
                    time.sleep(1)
                    with authority.lock:
                        elastic.tick()
            threading.Thread(target=monitor, daemon=True).start()
        server.serve_forever()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)
    c = sub.add_parser('create')
    c.add_argument('--root', required=True)
    c.add_argument('--artifacts', required=True)
    c.add_argument('--archive', required=True)
    c.add_argument('--image-id', required=True)
    c.add_argument('--workload', choices=['fixture', 'qwen'], default='fixture')
    c.add_argument('--precision', choices=['fp32', 'fp64'], default='fp32')
    c.add_argument('--steps', type=int, default=5)
    c.add_argument('--optimizer', choices=['sgd', 'adamw'])
    c.add_argument('--policy', choices=['equal','adaptive'])
    c.add_argument('--global-batch',type=int,default=8)
    c.add_argument('--workers',default='host,guest')
    c.add_argument('--prefetch',choices=['off','on'],default='off')
    c.add_argument('--data-latency',type=float,default=0)
    c.add_argument('--input-delivery', choices=['bundle','individual'])
    c.add_argument('--robust-scheduler', action='store_true')
    c.add_argument('--submitted', type=Path)
    c.add_argument('--worker-program')
    c.add_argument('--workload-contract', choices=train.WORKLOAD_CONTRACTS)
    c.add_argument('--worker-optimization', choices=("fp32", "bf16", "fp16", "auto"))
    c.add_argument('--runtime-spec')
    c.add_argument('--loaded-archive-bytes', type=int)
    c.add_argument('--loaded-archive-sha256')
    c.add_argument('--execution-selection', choices=('auto', 'manual'))
    c.add_argument('--elastic', action='store_true')
    for name in ('serve', 'resume', 'status'):
        x = sub.add_parser(name)
        x.add_argument('--root', required=True)
        if name != 'status':
            x.add_argument('--bind', default='0.0.0.0')
            x.add_argument('--port', type=int, default=8765)
            x.add_argument('--launcher-events', action='store_true')
    a = p.parse_args()
    if a.command == 'create':
        options={'policy':a.policy,'global_batch':a.global_batch,'workers':a.workers.split(','),'prefetch':a.prefetch=='on','data_latency_seconds':a.data_latency} if a.policy else None
        if options is not None and a.input_delivery:
            bundled = a.input_delivery == 'bundle'
            options.update(input_bundle=bundled, allow_input_bundle=bundled, bundle_subset=bundled,
                           robust_scheduler=a.robust_scheduler, release_smoke=True)
        submitted = json.loads(a.submitted.read_bytes()) if a.submitted else None
        if submitted:
            options.update(lr=submitted['learning_rate'], seed=submitted.get('seed', 315),
                           batch_policy='submitted sequential full batches')
            if a.worker_program:
                if not re.fullmatch(r"[a-f0-9]{64}", a.worker_program):
                    raise ValueError("Invalid worker program pin.")
                options["worker_program"] = a.worker_program
            if a.worker_optimization:
                options.update(worker_optimization=a.worker_optimization, model_revision=submitted["model_revision"])
        if a.workload_contract:
            options = dict(options or {}, workload_contract=a.workload_contract)
        if a.workload_contract == 'causal-lora-v2':
            if not submitted or not a.policy:
                raise ValueError('A staged generic Hugging Face project and execution policy are required.')
            keys = ('window', 'lora_rank', 'lora_alpha', 'lora_dropout', 'lora_bias', 'lora_targets',
                    'microbatch', 'worker_microbatches', 'lora_modules_to_save', 'lr_schedule', 'warmup_steps', 'evaluation_interval',
                    'checkpoint_interval', 'model_revision', 'model_content_sha256')
            options.update((key, submitted[key]) for key in keys)
            if a.steps != submitted['steps'] or a.global_batch != submitted['batch']:
                raise ValueError('Launcher update count or batch size differs from the staged recipe.')
            options.update(workload='causal-lm', stochastic_operations=bool(submitted['lora_dropout']))
        if a.workload_contract == 'torch-supervised-v1':
            from torch_recipe import recipe as supervised_recipe

            if not submitted or not a.policy:
                raise ValueError('A staged PyTorch project and execution policy are required.')
            config = supervised_recipe(submitted)
            if a.steps != config['steps'] or a.global_batch != config['batch']:
                raise ValueError('Launcher update count or batch size differs from the staged recipe.')
            options.update(config, lr=config['learning_rate'], partial_batches=True,
                           runtime_image=a.image_id, workload='pytorch-supervised',
                           model_revision=submitted['model_revision'],
                           model_content_sha256=submitted['model_content_sha256'])
            if submitted.get('custom_project_sha256'):
                options['custom_project_sha256'] = submitted['custom_project_sha256']
        if a.execution_selection:
            options['execution_selection'] = a.execution_selection
            if a.elastic:
                options['elastic'] = True
        loaded_archive = None
        if a.loaded_archive_bytes is not None or a.loaded_archive_sha256 is not None:
            if not a.loaded_archive_bytes or a.loaded_archive_bytes < 0 or not re.fullmatch(
                    r"[a-f0-9]{64}", a.loaded_archive_sha256 or ""):
                raise ValueError("Invalid loaded archive pin.")
            loaded_archive = (a.loaded_archive_bytes, a.loaded_archive_sha256)
        create(a.root, a.artifacts, a.archive, a.image_id, a.workload, a.precision, a.steps, a.optimizer,
               options, submitted, loaded_archive, a.runtime_spec)
    elif a.command == 'status':
        print(json.dumps(Authority(a.root).status()))
    else:
        serve(a.root, a.bind, a.port, a.launcher_events)
