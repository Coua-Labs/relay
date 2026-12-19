"""Bounded, durable host-side WAN experiment. Run from the pilot repository."""

import collections
from decimal import Decimal
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import runpy
import sqlite3
import statistics
import subprocess
import sys
import time
import uuid

import p3_host as host
import p3_network as network
import scheduling


OUT = Path('evidence/adaptive/overnight')
PRIVATE = Path('private/p3/overnight-wan')
RUNTIME = 'se315-wan-overnight'
NODE = 'se315-colab-overnight'
TS = 'C:/Program Files/Tailscale/tailscale.exe'
PROBE = 'on-probe'
PORT = 8866
CLI = 'private/colab-cli-win/Scripts/colab.exe'
WARMUP = 3
MEASURED = 7
CANDIDATES = {32: (32, 31, 30, 28, 24, 16), 64: (64, 63, 60, 56, 48, 32),
              128: (128, 127, 124, 112, 96, 64)}
PLAN = {
    'candidates_rtx_examples': CANDIDATES, 'calibration_warmup': 2, 'calibration_measured': 4,
    'selection': 'Fastest two-worker calibration TPS, with ties choosing the larger RTX share.',
    'paired_blocks': 3, 'warmup': WARMUP, 'measured': MEASURED,
    'block_order': 'Rotate RTX-only, equal, selected fixed, robust adaptive.',
    'priority': '32 calibration, 128 calibration and pairs, 32 pairs, 64 calibration and pairs, changing load.',
    'delay_phases': [6, 8, 6], 'delay_scope': 'controlled post-backward delay on RTX, steps 6-13',
    'delay_per_target': 0.00015, 'delay_multiplier': 85, 'max_hours': 8, 'max_account_debit': 10,
}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def append(path, value):
    with path.open('a', encoding='utf-8') as file:
        file.write(json.dumps(value, allow_nan=False) + '\n')
        file.flush()
        os.fsync(file.fileno())


def cli(*args, **kwargs):
    return subprocess.run([CLI, *args], check=True, timeout=90, **kwargs)


def usage():
    result = cli('usage', capture_output=True, text=True).stdout
    match = re.search(r'Current balance:\s*([\d,.]+)', result)
    rate = re.search(r'Usage rate:\s*([\d.]+)/hr', result)
    if not match or not rate:
        raise RuntimeError('Colab did not report account balance and current burn rate')
    return float(Decimal(match[1].replace(',', ''))), float(rate[1])


def approved_ip():
    d = json.loads(subprocess.check_output([TS, 'status', '--json'], text=True, timeout=10))
    if any(p.get('HostName') == NODE and p.get('Online') for p in d.get('Peer', {}).values()):
        return next(v for v in d['Self']['TailscaleIPs'] if ipaddress.ip_address(v).version == 4)
    return None


def budget(label, steps, wan=True):
    global BUDGET_DEADLINE
    balance, rate = usage()
    hours = (time.time() - START) / 3600
    projected = (steps * (65 if wan else 8) + 150) / 3600
    spent = START_BALANCE - balance
    BUDGET_DEADLINE = min(START + 7.95*3600, time.time() + 3600*(9.95-spent)/max(rate,.001))
    append(OUT / 'budget.jsonl', {'label': label, 'elapsed_hours': hours, 'balance': balance,
           'account_debit': spent, 'burn_per_hour': rate, 'conservative_projected_hours': projected,
           'conservative_projected_units': rate * projected})
    if hours + projected > 7.9 or spent + rate * projected > 9.8:
        raise RuntimeError(f'Budget gate blocked {label}')


def enforce_deadline():
    if time.time() >= BUDGET_DEADLINE:
        raise RuntimeError('Stopped at the overnight elapsed-time or burn-rate limit')


def fresh(name, batch, steps, n_host, mode, start=None, trace_coordinator=False,
          expanded_manifest=None, prefetch=False, input_bundle=False, allow_input_bundle=False):
    root = host.job(name)
    root.mkdir()
    source = host.job('adaptive-final')
    original = host.request('adaptive-final')
    assert original['step'] == original['version'] == 0 and not original['pending']
    manifest = read(source/'manifest.json')
    cfg = manifest['training']
    workers = ['host'] if n_host == batch else ['guest'] if n_host == 0 else ['host', 'guest']
    cfg.update(global_batch=batch, max_steps=steps, policy='adaptive' if mode=='adaptive' else 'equal',
               workers=workers, prefetch=prefetch)
    if trace_coordinator:
        cfg['trace_coordinator'] = True
    if input_bundle or allow_input_bundle:
        cfg['allow_input_bundle'] = True
        cfg['input_bundle'] = input_bundle
    if mode == 'adaptive':
        cfg['robust_scheduler'] = True
        if start is not None:
            cfg['initial_split'] = {'host': start, 'guest': batch-start}
    elif len(workers)==2 and n_host != batch//2:
        cfg['fixed_split'] = {'host': n_host, 'guest': batch-n_host}
    manifest['job'] = uuid.uuid4().hex
    locations=read(source/'locations.json')
    if expanded_manifest:
        manifest['source']=expanded_manifest['source']
        for item in manifest['files']:
            if item['path'] in expanded_manifest['files']:
                item.update(expanded_manifest['files'][item['path']])
        manifest['training_manifest_sha256']=host.sha(OUT/'training-manifest.json')
        locations['artifacts']='/large/qwen-2048'
    manifest['experiment_module_sha256'] = {f:host.sha(Path(f)) for f in ('session.py','adaptive.py','scheduling.py')}
    for entry in manifest['files']:
        if not entry['path'].startswith('data/'):
            entry['roles'] = workers
    host.write(root/'manifest.json',manifest)
    host.write(root/'locations.json',locations)
    import secrets
    host.write(root/'secrets.json',{role:secrets.token_urlsafe(32) for role in dict.fromkeys(['host',*workers])})
    with sqlite3.connect(f'file:{source.joinpath("state.sqlite").as_posix()}?mode=ro',uri=True) as old:
        state,=old.execute('SELECT blob FROM state WHERE id=1').fetchone()
        schema=[sql for table,sql in old.execute("SELECT name,sql FROM sqlite_master WHERE type='table'")
                if table in {'state','receipts','commits'}]
    assert len(schema)==3
    with sqlite3.connect(root/'state.sqlite') as new:
        for sql in schema:
            new.execute(sql)
        new.execute('INSERT INTO state VALUES (1,?)',(state,))
    container = 'se315-'+name
    host.write(root/'host.json',{'container':container,'port':PORT,'image_id':host.IMAGE['image_id']})
    mounts = [arg for module in ('session.py','adaptive.py','scheduling.py') for arg in
              ('--mount',f'type=bind,source={Path(module).resolve()},target=/app/{module},readonly')]
    host.docker('run','-d','--name',container,'--label','se315.overnight=true','-p',f'127.0.0.1:{PORT}:8765',
                '--mount',f'type=bind,source={host.ARTIFACTS},target=/large',*mounts,
                host.IMAGE['image_id'],'python','session.py','resume','--root','/large/jobs/'+root.name,
                '--launcher-events')
    for _ in range(90):
        try:
            host.request(name)
            return cfg
        except OSError:
            time.sleep(.4)
    raise TimeoutError(f'authority did not start for {name}')


def host_route(name):
    d = json.loads(host.docker('inspect', host.config(name)['container']))[0]
    address = d['NetworkSettings']['Networks']['bridge']['IPAddress']
    assert ipaddress.ip_address(address).is_private
    return 'http://' + address + ':8765'


def verifier(row, step, cfg):
    expected = scheduling.global_rows(G['POOLS'],step,cfg['global_batch'])
    targets={r['id']:sum(v!=-100 for v in r['labels'][1:]) for r in expected}
    assert row['step']==row['version']==step
    assert row['plan']['global_examples']==[r['id'] for r in expected]
    items=row['workers']
    assert sorted(w['worker'] for w in items)==sorted(cfg['workers'])
    assert len(set(w['adapter_sha256'] for w in items))==1
    assert row['valid_targets']==sum(targets.values())==sum(w['count'] for w in items)
    assigned=[]
    for w in items:
        role=w['worker']
        assert w['step']==w['version']==step and math.isfinite(w['loss_sum'])
        assert w['examples']==row['plan']['assignments'][role]
        assert w['count']==sum(targets[key] for key in w['examples'])
        if 'fixed_split' in cfg:
            assert len(w['examples'])==cfg['fixed_split'][role]
        assigned.extend(w['examples'])
    assert len(assigned)==len(set(assigned))==len(targets) and set(assigned)==set(targets)


G = runpy.run_path('evidence/adaptive/colab-wan-six/run.py')['run_job'].__globals__
G.update(OUT=OUT, PRIVATE=PRIVATE, CLI=CLI, GUEST=RUNTIME, FIRST=PROBE, HOST_ROUTE=host_route,
         check_commit=verifier, WATCHDOG=enforce_deadline)
BASELINE = None


def unused_name(base):
    n=1
    name=base
    while host.job(name).exists() or (OUT/name).exists():
        n+=1
        name=f'{base}-r{n}'
    return name


def case(name, batch, mode, share, warmup, measured, delay=False, block=None):
    global BASELINE
    records=OUT/'completed.jsonl'
    if records.is_file():
        for line in records.read_text().splitlines():
            found=json.loads(line)
            if found['name']==name:
                return found
    budget(name,warmup+measured,share!=batch)
    label=name
    name=unused_name(label)
    directory=OUT/name
    directory.mkdir()
    G['HOST_EXTRA_ENV'] = ({'PILOT_DELAY_PER_TARGET':str(PLAN['delay_per_target']), 'PILOT_SLOW_BEGIN':'6',
                            'PILOT_SLOW_END':'14','PILOT_SLOW_MULTIPLIER':str(PLAN['delay_multiplier'])}
                           if delay else {})
    started=time.perf_counter()
    try:
        cfg=fresh(name,batch,warmup+measured,share,mode,start=share if delay else None)
        rows=G['run_job'](name,directory)
        wall=time.perf_counter()-started
    finally:
        if (host.job(name)/'host.json').is_file():
            G['stop_job'](name)
    adapter=rows[0]['workers'][0]['adapter_sha256']
    if BASELINE is None:
        BASELINE=adapter
    assert adapter==BASELINE
    assert all(not w['data_files_fetched'] and not w['data_transfer_bytes'] for row in rows for w in row['workers'])
    selection=rows[warmup:]
    targets=sum(row['valid_targets'] for row in selection)
    elapsed=sum(row['coordinator_step_seconds'] for row in selection)
    timing=sum(row['coordinator_step_seconds'] for row in rows[1:])
    report={'name':label,'job':name,'block':block,'mode':mode,'batch':batch,'share':share,'optimizer':cfg['optimizer'],
            'delay':delay,'warmup':warmup,'measured':measured,'initial_adapter_sha256':adapter,
            'adapter_bytes':rows[-1]['adapter_bytes_per_worker'],
            'gradient_bytes_per_worker':rows[-1]['gradient_bytes']//len(cfg['workers']),
            'measured_seconds':elapsed,'whole_job_wall_seconds':wall,
            'steady_commit_seconds_including_later_warmups':timing,'targets':targets,'tps':targets/elapsed,
            'splits':[row['plan']['split'] for row in rows],
            'worker_median':{role:{k:statistics.median(w[k] for row in selection for w in row['workers']
                if w['worker']==role) for k in ('actual_compute_seconds','_arrival_elapsed_seconds')}
                for role in cfg['workers']}}
    for role in cfg['workers']:
        timings=G['records'](directory/f'{role}.jsonl')[warmup:]
        for field in ('adapter_download_seconds','gradient_upload_seconds','peer_wait_seconds'):
            report['worker_median'][role][field]=statistics.median(r[field] for r in timings)
    append(records,report)
    print(json.dumps(report),flush=True)
    return report


def calibration(batch):
    trials=[case(f'on-cal-{batch}-{n}',batch,'solo' if n==batch else 'fixed',n,2,4)
            for n in CANDIDATES[batch]]
    result=max(trials[1:],key=lambda x:(x['tps'],x['share']))
    host.write(OUT/f'calibration-{batch}.json',{'calibration':trials,'selected':result['share']})
    return result['share']


def pairs(batch, share):
    modes=(('solo',batch),('equal',batch//2),('fixed',share),('adaptive',batch//2))
    results=[]
    budget(f'batch-{batch}-three-blocks',3*len(modes)*(MEASURED+WARMUP))
    for block in range(3):
        trials=[]
        for offset in range(len(modes)):
            mode,n=modes[(block+offset)%len(modes)]
            trials.append(case(f'on-b{batch}-{block}-{mode}',batch,mode,n,WARMUP,MEASURED,block=block))
        t={r['mode']:r['tps'] for r in trials}
        results.append({'block':block,'trials':trials,'ratios':{
            mode:{'over_solo':val/t['solo'],'over_equal':val/t['equal']} for mode,val in t.items()}})
        host.write(OUT/f'pairs-{batch}.json',results)


def setup(prime=True):
    global PROBE
    for _ in range(160):
        address=approved_ip()
        if address:
            break
        time.sleep(3)
    else:
        raise RuntimeError('Temporary T4 approval was not observed. Release and repeat owner approval.')
    PROBE=unused_name(PROBE)
    G['FIRST']=PROBE
    (PRIVATE/'peer.txt').write_text(address)
    G['upload'](PRIVATE/'peer.txt','peer.txt')
    G['upload'](Path('evidence/adaptive/colab-wan-six/native.py'),'native.py')
    cfg=fresh(PROBE,8,1,4,'equal')
    try:
        if network.stage(PROBE):
            raise RuntimeError('Windows or worker image did not pass private HTTPS')
        G['upload'](host.PRIVATE/(PROBE+'-guest.invite'),'job.invite')
        host.write(PRIVATE/'expected.json',cfg)
        G['upload'](PRIVATE/'expected.json','expected.json')
        code=(b'import subprocess\np=subprocess.run(["/content/se315/venv/bin/python",'
              b'"/content/se315/native.py","probe"], text=True,capture_output=True)\n'
              b'print(p.stdout)\nif p.returncode: raise RuntimeError(p.stderr)\n')
        proof=G['colab']('exec','--timeout','60',input=code,capture_output=True).stdout.decode()
        assert '"authenticated": true' in proof and '"invalid_auth_status": 401' in proof
        (OUT/'t4-https.log').write_text(proof)
        if prime:
            G['prime']([{'mode':'guest-solo','warmup':5,'measured':30}])
    finally:
        G['stop_job'](PROBE)


def main():
    host.write(OUT/'plan.json',PLAN)
    try:
        setup()
        selected32=calibration(32)
        selected128=calibration(128)
        pairs(128,selected128)
        pairs(32,selected32)
        # Changing-load comparison is measured at batch 32 with both actual GPUs.
        budget('changing-load-pair',40)
        case('on-delay-fixed',32,'fixed',selected32,0,20,delay=True)
        case('on-delay-adaptive',32,'adaptive',selected32,0,20,delay=True)
        selected64=calibration(64)
        pairs(64,selected64)
        host.write(OUT/'finished.json',{'complete':True})
    except Exception as error:
        host.write(OUT/'failure.json',{'type':type(error).__name__,
            'error':re.sub(r'[A-Za-z0-9.-]+\.ts\.net','[private-host]',str(error))})
        raise
    finally:
        try:
            stop=cli('stop','-s',RUNTIME,capture_output=True,text=True)
            (OUT/'t4-cleanup.log').write_text(stop.stdout)
            bal,rate=usage()
            host.write(OUT/'usage-final.json',{'account_start':START_BALANCE,'account_end':bal,
                       'account_debit':round(START_BALANCE-bal,2),'post_stop_rate':rate,
                       'elapsed_hours':(time.time()-START)/3600})
        finally:
            host.EVIDENCE=PRIVATE
            network.stage('adaptive-final')


if __name__ == '__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    usage_before=PRIVATE/'usage-before.log'
    START=usage_before.stat().st_mtime
    START_BALANCE=float(re.search(r'Current balance:\s*([\d.]+)',
                                usage_before.read_text(encoding='utf-8-sig'))[1])
    main()
