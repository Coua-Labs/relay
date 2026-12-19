"""Run the full-speed fixed-work crossover on the approved RTX/T4 pair."""

import json
import math
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time

import overnight as run


OUT=Path('evidence/adaptive/fullspeed')
PRIVATE=Path('private/p3/fullspeed-crossover')
CANDIDATES={256:(0,1,16),512:(0,24,48,72),1024:(0,96,168,224)}
CAL_WARM,CAL_N=1,2
WARM,N=2,4


def verification(row, step, cfg):
    run.verifier(row,step,cfg)
    assert row['adapter_bytes_per_worker']==1_094_464
    assert row['gradient_bytes']==1_094_464*len(cfg['workers'])
    assert all(w.get('injected_compute_delay_seconds',0)==0 for w in row['workers'])


def run_case(label, batch, guest, warm, measured, adaptive=False):
    ledger=OUT/'completed.jsonl'
    if ledger.exists():
        for row in run.G['records'](ledger):
            if row['label']==label:
                return row
    run.budget(label,(warm+measured)*math.ceil(batch/256),bool(guest))
    name=run.unused_name(label)
    out=OUT/name
    out.mkdir()
    run.G['HOST_EXTRA_ENV']={}
    start=time.perf_counter()
    try:
        cfg=run.fresh(name,batch,warm+measured,batch-guest,'adaptive' if adaptive else 'equal',
                      trace_coordinator=True)
        rows=run.G['run_job'](name,out)
        wall=time.perf_counter()-start
        shutil.copyfile(run.host.job(name)/'coordinator-events.jsonl',out/'coordinator-events.jsonl')
    finally:
        if (run.host.job(name)/'host.json').exists():
            run.G['stop_job'](name)
    assert all(not w['data_files_fetched'] and not w['data_transfer_bytes'] for r in rows for w in r['workers'])
    measured_rows=rows[warm:]
    seconds=sum(r['coordinator_step_seconds'] for r in measured_rows)
    targets=sum(r['valid_targets'] for r in measured_rows)
    timings={role:run.G['records'](out/f'{role}.jsonl') for role in cfg['workers']}
    assert all([r['step'] for r in tim]==list(range(warm+measured)) for tim in timings.values())
    events=run.G['records'](out/'coordinator-events.jsonl')
    trace=[]
    role_fields=('actual_compute_seconds','adapter_download_seconds','gradient_upload_seconds','peer_wait_seconds')
    for r in measured_rows:
        step=r['step']
        step_events=[x for x in events if x['step']==step]
        dispatch={role:min(x['monotonic_seconds'] for x in step_events if x['worker']==role and
                           x['event']=='dispatch_begin') for role in timings}
        origin=min(dispatch.values())
        marks={}
        for role in timings:
            entries=[x for x in step_events if x['worker']==role]
            marks[role]={event:min(x['monotonic_seconds'] for x in entries if x['event']==event)-origin
                         for event in ('dispatch_begin','dispatch_write_end','result_headers','receipt_body_ready')}
            marks[role].update({k:timings[role][step][k] for k in role_fields})
        commits=[x['monotonic_seconds'] for x in step_events if x['event']=='result_accepted'
                 and x['committed_version']==step+1 and not x['duplicate']]
        assert len(commits)==1
        from_first=commits[0]-origin
        compute_total=sum(t['actual_compute_seconds'] for t in marks.values())
        trace.append({'step':step,'split':r['plan']['split'],'workers':marks,'commit_s':from_first,
                      'compute_overlap_lower_bound_s':max(0,compute_total-from_first),
                      'cpu_aggregation_optimizer_checkpoint_s':r['aggregation_optimizer_checkpoint_seconds'],
                      'from_previous_commit_seconds':r['coordinator_step_seconds']})
    result={'label':label,'job':name,'batch':batch,'guest_examples_requested':guest,
            'adaptive':adaptive,'warmup':warm,'measured':measured,'targets':targets,'warm_seconds':seconds,
            'whole_job_seconds':wall,'targets_per_second':targets/seconds,
            'update_window_seconds':sum(r['coordinator_step_seconds'] for r in rows[1:]),
            'initial_adapter_sha256':rows[0]['workers'][0]['adapter_sha256'],
            'adapter_and_gradient_bytes_per_worker':[1_094_464,1_094_464],
            'trace':trace,'all_splits':[r['plan']['split'] for r in rows]}
    run.append(ledger,result)
    print(label,round(result['targets_per_second'],2),round(result['whole_job_seconds'],2),flush=True)
    return result


def pair(solo, duo):
    assert solo['batch']==duo['batch'] and solo['measured']==duo['measured'] and solo['warmup']==duo['warmup']
    assert solo['initial_adapter_sha256']==duo['initial_adapter_sha256'] and solo['targets']==duo['targets']
    def membership(r):
        return [(v['plan']['global_examples'],v['valid_targets']) for v in
                run.G['records'](OUT/r['job']/'metrics.jsonl')]
    assert membership(solo)==membership(duo)
    host_compute=lambda r:statistics.median(t['workers']['host']['actual_compute_seconds'] for t in r['trace'])
    return {'solo':solo,'two_gpu':duo,'warm_speedup':solo['warm_seconds']/duo['warm_seconds'],
            'whole_job_speedup':solo['whole_job_seconds']/duo['whole_job_seconds'],
            'rtx_compute_saved_seconds_per_step':host_compute(solo)-host_compute(duo),
            'commit_time_saved_seconds_per_step':(solo['warm_seconds']-duo['warm_seconds'])/solo['measured']}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    baseline=PRIVATE/'usage-before.log'
    run.OUT,run.PRIVATE,run.RUNTIME,run.NODE,run.PROBE,run.PORT=(
        OUT,PRIVATE,'se315-fullspeed-t4','se315-colab-fullspeed','fs-probe',8867)
    run.START=baseline.stat().st_mtime
    run.START_BALANCE=float(re.search(r'Current balance:\s*([\d.]+)',baseline.read_text(encoding='utf-8-sig'))[1])
    run.G.update(OUT=OUT,PRIVATE=PRIVATE,GUEST=run.RUNTIME,FIRST=run.PROBE,check_commit=verification)
    run.host.EVIDENCE=OUT
    run.host.write(OUT/'plan.json',{'candidates_guest_examples':CANDIDATES,'calibration':[CAL_WARM,CAL_N],
       'confirmation':[WARM,N], 'selection':'Highest calibrated same-batch warm speedup, confirm three fresh paired blocks',
       'adaptive_condition':'Run only if fixed wins warm in all three fresh pairs. Record search updates.',
       'primary':'full-speed RTX, no contention and no injected delay'})
    try:
        run.setup()
        # Start with the midrange diagnostic so serialized execution can gate a larger sweep.
        solo512=run_case('fs-cal-512-0',512,0,CAL_WARM,CAL_N)
        diag=run_case('fs-cal-512-48',512,48,CAL_WARM,CAL_N)
        overlap=pair(solo512,diag)
        run.host.write(OUT/'overlap-diagnostic.json',overlap)
        assert all(
            max(w['dispatch_begin'] for w in t['workers'].values()) <
            min(w['receipt_body_ready'] for w in t['workers'].values())
            for t in diag['trace']
        ), '512 diagnostic dispatched one worker only after the other receipt; investigate before sweeping'
        candidates=[]
        for batch, shares in CANDIDATES.items():
            solo=run_case(f'fs-cal-{batch}-0',batch,0,CAL_WARM,CAL_N)
            for guest in shares[1:]:
                result=run_case(f'fs-cal-{batch}-{guest}',batch,guest,CAL_WARM,CAL_N)
                candidates.append(pair(solo,result))
                run.host.write(OUT/'calibration.json',candidates)
        best=max(candidates,key=lambda row:row['warm_speedup'])
        batch=best['solo']['batch']
        guest=best['two_gpu']['guest_examples_requested']
        run.host.write(OUT/'selection.json',{'batch':batch,'guest_examples':guest,
            'reason':'Highest same-batch measured calibration warm speedup. The predeclared candidates were retained.',
            'calibration_warm_speedup':best['warm_speedup']})
        confirmed=[]
        for block in range(3):
            order=(guest,0) if block%2==0 else (0,guest)
            rows={n:run_case(f'fs-b{block}-{batch}-{n}',batch,n,WARM,N) for n in order}
            confirmed.append(pair(rows[0],rows[guest]))
            run.host.write(OUT/'confirmation.json',confirmed)
        if all(r['warm_speedup']>1 for r in confirmed):
            reference=run_case(f'fs-final-fixed-{batch}-{guest}',batch,guest,WARM,8)
            adaptive=run_case(f'fs-final-adaptive-{batch}',batch,batch//2,WARM,8,adaptive=True)
            run.host.write(OUT/'adaptive.json',{'fixed':reference,'adaptive':adaptive,
                'adaptive_over_fixed_warm':reference['warm_seconds']/adaptive['warm_seconds'],
                'adaptive_over_fixed_wall':reference['whole_job_seconds']/adaptive['whole_job_seconds']})
        run.host.write(OUT/'finished.json',{'complete':True})
    except BaseException as error:
        run.host.write(OUT/'failure.json',{'type':type(error).__name__,
            'error':re.sub(r'[A-Za-z0-9.-]+\.ts\.net','[private-host]',str(error))})
        raise
    finally:
        try:
            result=run.cli('stop','-s',run.RUNTIME,capture_output=True,text=True)
            (OUT/'t4-cleanup.log').write_text(result.stdout)
            balance,burn=run.usage()
            run.host.write(OUT/'usage-final.json',{'account_start':run.START_BALANCE,'account_end':balance,
                'account_debit':round(run.START_BALANCE-balance,2),'post_stop_rate':burn,
                'hours':(time.time()-run.START)/3600})
        finally:
            run.host.EVIDENCE=PRIVATE
            run.network.stage('adaptive-final')


if __name__=='__main__':
    main()
