"""Run the batch-2048 startup, allocation, and fresh-input comparisons."""
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import time
from zipfile import ZIP_DEFLATED, ZipFile

import overnight as run
import scheduling


OUT=Path('evidence/adaptive/batch2048')
PRIVATE=Path('private/p3/batch2048')
DATA=Path('artifacts/qwen-2048')
BATCH=2048
FRESH_STEPS=3
INCLUDE_TEARDOWN=False
FIXED_CANDIDATES=(320,416,512)
MODES=('solo','equal-start','automatic','fixed')


def colab_code(code):
    return run.G['colab']('exec','--timeout','90',input=code.encode(),
                          capture_output=True).stdout.decode()


def prepare_cache():
    G=run.G
    directory=run.host.ROOT/'artifacts/p3-cache/host-b2048'
    shutil.copytree(DATA/'model',directory/'model',dirs_exist_ok=True,copy_function=lambda a,b: __import__('os').link(a,b) if not Path(b).exists() else b)
    shutil.copyfile(DATA/'source.json',directory/'source.json')
    G['HOST_CACHE']=directory
    G['upload'](DATA/'source.json','expanded-source.json')
    colab_code("from pathlib import Path\nimport shutil\nr=Path('/content/se315')\n"
               "shutil.copyfile(r/'expanded-source.json',r/'cache/source.json')\n"
               "(r/'cache/examples').mkdir(parents=True,exist_ok=True)\n")
    examples=directory/'examples'
    examples.mkdir(exist_ok=True)
    archive=PRIVATE/'warm-chunk.zip'
    bytes_uploaded=0
    for start in range(0,STEPS,3):
        with ZipFile(archive,'w',ZIP_DEFLATED) as bundle:
            for step in range(start,min(start+3,STEPS)):
                rows=scheduling.global_rows(POOLS,step,BATCH)
                for i,row in enumerate(rows):
                    name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json'
                    data=json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
                    (examples/name).write_bytes(data)
                    if i>=BATCH//2:
                        bundle.writestr('examples/'+name,data)
        bytes_uploaded+=archive.stat().st_size
        G['upload'](archive,'warm-chunk.zip')
        colab_code("from zipfile import ZipFile\nwith ZipFile('/content/se315/warm-chunk.zip') as z:\n"
                   "    z.extractall('/content/se315/cache')\n")
    run.host.write(OUT/'warm-cache.json',{'guest_candidate_tail_per_batch':BATCH//2,
       'batches':STEPS,'compressed_preload_bytes':bytes_uploaded,'scope':'Only the possible guest tail of each benchmark batch, preloaded outside timed jobs. Measured trials assert zero cache misses.'})


def clear_guest_examples():
    colab_code("from pathlib import Path\nimport shutil\np=Path('/content/se315/cache/examples')\n"
               "if p.exists(): shutil.rmtree(p)\np.mkdir(parents=True)\nassert not list(p.iterdir())\n")


def verify(row, step, cfg):
    run.verifier(row,step,cfg)
    counts=row['workers']
    assert row['adapter_bytes_per_worker']==1_094_464 and row['gradient_bytes']==len(counts)*1_094_464
    assert all(w['injected_compute_delay_seconds']==0 for w in counts)
    if cfg['global_batch']==BATCH:
        ids=row['plan']['global_examples']
        h=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
        assert h==BATCHES['ordered_id_sha256'][step]


def case(label,batch,steps,guest,mode,*,seed=None,prefetch=False,cached=True,input_bundle=False):
    ledger=OUT/'completed.jsonl'
    for row in run.G['records'](ledger):
        if row['label']==label:
            return row
    run.budget(label,steps*(3 if batch==BATCH else 1),bool(guest))
    name=run.unused_name(label)
    out=OUT/name
    out.mkdir()
    start=time.perf_counter()
    try:
        cfg=run.fresh(name,batch,steps,batch-guest,'adaptive' if mode in ('automatic','equal-start') else 'equal',
                      start=batch-seed if seed is not None else None,expanded_manifest=MANIFEST,
                      prefetch=prefetch,input_bundle=input_bundle)
        records=run.G['run_job'](name,out)
        wall=time.perf_counter()-start
    finally:
        if (run.host.job(name)/'host.json').exists():
            run.G['stop_job'](name)
    if INCLUDE_TEARDOWN:
        wall=time.perf_counter()-start
    if cached:
        assert all(w['data_files_fetched']==w['data_transfer_bytes']==0
                   for row in records for w in row['workers']), 'required cached inputs missing'
    guest_log=run.G['records'](out/'guest.jsonl')
    guest_bytes=0
    guest_requests=None
    if guest:
        summary=[json.loads(line) for line in (out/'guest.log').read_text().splitlines() if line.startswith('{')]
        finished=next(s for s in summary if s.get('done') and s.get('worker')=='guest')
        guest_bytes=finished['input_bytes']
        guest_requests=finished.get('input_requests')
    targets=sum(r['valid_targets'] for r in records)
    elapsed=sum(r['coordinator_step_seconds'] for r in records[1:])
    timing={role:run.G['records'](out/f'{role}.jsonl')[-1] for role in cfg['workers']}
    phase={role:{k:t[k] for k in ('count','actual_compute_seconds','adapter_download_seconds','gradient_upload_seconds')}
           for role,t in timing.items()}
    item={'label':label,'job':name,'mode':mode,'steps':steps,'batch':batch,'prefetch':prefetch,
          'initial_adapter_sha256':records[0]['workers'][0]['adapter_sha256'],
          'guest_input_bytes':guest_bytes,
          'guest_input_requests':guest_requests,'input_bundle':input_bundle,
          'guest_data_wait_seconds':[r['data_ready_wait_seconds'] for r in guest_log],
          'guest_prefetch_overlap_seconds':[r['prefetch_overlap_seconds'] for r in guest_log],
          'guest_prefetch_invalidated':[r['prefetch_plan_invalidated'] for r in guest_log],
          'whole_job_seconds':wall,'work_targets':targets,'step_seconds':[r['coordinator_step_seconds'] for r in records],
          'warm_targets_per_second':sum(r['valid_targets'] for r in records[1:])/elapsed if elapsed else None,
          'last_worker_timing':phase,'splits':[r['plan']['split'] for r in records]}
    run.append(ledger,item)
    print(label,round(wall,2),item['splits'],flush=True)
    return item


def measured_start(probe):
    rates={}
    for role,v in probe['last_worker_timing'].items():
        rates[role]={'seconds_per_example':v['actual_compute_seconds']/(v['count']/127),
                     'exchange_seconds':v['adapter_download_seconds']+v['gradient_upload_seconds']}
    def finish(n):
        return max(rates['host']['exchange_seconds']+(BATCH-n)*rates['host']['seconds_per_example'],
                   rates['guest']['exchange_seconds']+n*rates['guest']['seconds_per_example'])
    guest=min(range(1,BATCH),key=lambda n:(finish(n),n))
    return guest,rates,finish(guest)


def auto(label,steps,*,cached,prefetch=False,input_bundle=False,cache_already_empty=False):
    summary=OUT/f'{label}-automatic.json'
    if summary.exists():
        return run.read(summary)
    started=time.perf_counter()
    if not cached and not cache_already_empty:
        clear_guest_examples()
    probe=case(label+'-probe',64,2,32,'probe',cached=cached,input_bundle=input_bundle)
    guest,rates,predicted=measured_start(probe)
    if not cached:
        clear_guest_examples()  # Probe examples must not leak into the measured input cache.
    job=case(label,BATCH,steps,guest,'automatic',seed=guest,prefetch=prefetch,cached=cached,input_bundle=input_bundle)
    assert job['initial_adapter_sha256']==probe['initial_adapter_sha256']
    result=dict(job,probe=probe,seed_guest=guest,probe_rates=rates,predicted_finish_seconds=predicted,
                probe_inclusive_seconds=max(time.perf_counter()-started,probe['whole_job_seconds']+job['whole_job_seconds']))
    run.host.write(summary,result)
    return result


def primary():
    # Independent calibration excludes setup and step zero. These cases use no auto probe results.
    calibration=[case(f'b48-cal-{g}',BATCH,2,g,'fixed') for g in FIXED_CANDIDATES]
    fixed=max(calibration,key=lambda r:r['warm_targets_per_second'])['splits'][0]['guest']
    run.host.write(OUT/'fixed-calibration.json',{'trials':calibration,'selected_guest':fixed,
                'total_whole_job_seconds':sum(t['whole_job_seconds'] for t in calibration)})
    blocks=[]
    for b in range(3):
        cases={}
        order=[MODES[(b+i)%len(MODES)] for i in range(len(MODES))]
        for mode in order:
            label=f'b48-b{b}-{mode}'
            if b==0 and mode=='solo' and (PRIVATE/'phone-approval.txt').exists():
                # Keep the first session's completed solo as evidence. Pair against a fresh solo.
                label+='-pair'
            if mode=='automatic':
                cases[mode]=auto(label,STEPS,cached=True)
            else:
                guest={'solo':0,'equal-start':1024,'fixed':fixed}[mode]
                cases[mode]=case(label,BATCH,STEPS,guest,mode)
        assert len({r['initial_adapter_sha256'] for r in cases.values()})==1
        assert len({r['work_targets'] for r in cases.values()})==1
        blocks.append({'block':b+1,'order':order,'modes':cases,
                       'automatic_over_solo_whole_job':cases['solo']['whole_job_seconds']/cases['automatic']['probe_inclusive_seconds']})
        run.host.write(OUT/'primary.json',blocks)


def fresh():
    steps=min(STEPS,FRESH_STEPS)
    solo=case('b48-fresh-solo',BATCH,steps,0,'solo')
    off=auto('b48-fresh-off',steps,cached=False)
    assert off['work_targets']==solo['work_targets'] and off['initial_adapter_sha256']==solo['initial_adapter_sha256']
    material=sum(off['guest_data_wait_seconds']) >= .05*off['probe_inclusive_seconds']
    data={'solo':solo,'off':off,'material_input_wait':material,
          'off_over_solo_whole_job':solo['whole_job_seconds']/off['probe_inclusive_seconds']}
    run.host.write(OUT/'fresh.json',data)
    if material:
        on=auto('b48-fresh-on',steps,cached=False,prefetch=True)
        assert on['work_targets']==off['work_targets'] and on['initial_adapter_sha256']==off['initial_adapter_sha256']
        data.update(on=on,on_over_off_whole_job=off['probe_inclusive_seconds']/on['probe_inclusive_seconds'],
                    on_over_solo_whole_job=solo['whole_job_seconds']/on['probe_inclusive_seconds'])
        run.host.write(OUT/'fresh.json',data)


def main():
    global MANIFEST,BATCHES,STEPS,POOLS
    MANIFEST=run.read(OUT/'training-manifest.json')
    BATCHES=MANIFEST['source']['batch_sequence']
    STEPS=BATCHES['full_distinct_batches']
    POOLS={role:run.read(DATA/'data'/f'{role}.json') for role in ('host','guest')}
    run.OUT,run.PRIVATE,run.RUNTIME,run.NODE,run.PROBE,run.PORT=(
        OUT,PRIVATE,'se315-batch2048','se315-colab-batch2048','b48-probe',8868)
    baseline=PRIVATE/'usage-before.log'
    approval_files=('approve-private.txt','retry-approval.txt','phone-approval.txt')
    run.START=max([baseline.stat().st_mtime]+[(PRIVATE/name).stat().st_mtime for name in approval_files
                                             if (PRIVATE/name).is_file()])
    run.START_BALANCE=float(re.search(r'Current balance:\s*([\d.]+)',baseline.read_text(encoding='utf-8-sig'))[1])
    run.G.update(OUT=OUT,PRIVATE=PRIVATE,GUEST=run.RUNTIME,POOLS=POOLS,check_commit=verify,
                 FIRST_COMMIT_TIMEOUT=900,COMMIT_TIMEOUT=900,GUEST_HEARTBEAT_SECONDS=20,
                 SOLO_KEEPALIVE_SECONDS=180)
    run.host.EVIDENCE=OUT
    run.host.write(OUT/'plan.json',{'primary_batches':STEPS,'blocks':3,'modes':MODES,
       'primary_metric':'RTX-only whole job / automatic whole job including fresh per-job two-update 32+32 startup probe',
       'fixed_guest_candidates':FIXED_CANDIDATES,'fixed_calibration_rule':'Fastest second update, independently measured',
       'fresh_batches':min(FRESH_STEPS,STEPS),'prefetch_trigger':'Guest data-ready wait at least 5% of whole-job time',
       'recovery':'Keep the first session solo evidence; repeat the paired solo when resuming on the phone-approved replacement.'})
    if (OUT/'failure.json').exists():
        history=OUT/f'failure-attempt-{time.time_ns()}.json'
        (OUT/'failure.json').replace(history)
    try:
        run.setup(prime=False)
        prepare_cache()
        primary()
        fresh()
        run.host.write(OUT/'finished.json',{'complete':True})
    except BaseException as error:
        run.host.write(OUT/'failure.json',{'type':type(error).__name__,
            'error':re.sub(r'[A-Za-z0-9.-]+\.ts\.net','[private-host]',str(error))})
        raise
    finally:
        try:
            result=__import__('subprocess').run([run.CLI,'stop','-s',run.RUNTIME],capture_output=True,
                                               text=True,timeout=90)
            message=result.stdout if result.returncode==0 else f'Colab stop returned exit {result.returncode}; check account status.\n'
            (OUT/'t4-cleanup.log').write_text(message)
            balance,burn=run.usage()
            run.host.write(OUT/'usage-final.json',{'account_start':run.START_BALANCE,'account_end':balance,
                'account_debit':round(run.START_BALANCE-balance,2),'post_stop_rate':burn,
                'hours':(time.time()-run.START)/3600})
        finally:
            run.host.EVIDENCE=PRIVATE
            run.network.stage('adaptive-final')


if __name__=='__main__':
    main()
