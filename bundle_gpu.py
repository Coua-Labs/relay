"""Run matched fresh-data delivery comparisons on an approved Colab GPU."""
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import batch2048 as bench
import overnight as run


OUT=Path('evidence/adaptive/input-bundle')
SCHEDULER_OUT=Path('evidence/adaptive/bundle-scheduler')
PRIVATE=Path('private/p3/input-bundle')
MANIFEST=Path('evidence/adaptive/batch2048/training-manifest.json')
STEPS=3
T4_GUEST=420


def configure(kind):
    node=(PRIVATE/f'{kind}-node.txt').read_text().strip()
    run.OUT,run.PRIVATE,run.RUNTIME,run.NODE,run.PROBE,run.PORT=(
        OUT,PRIVATE,f'se315-bundle-{kind}',node,f'bun-{kind}-probe',8870)
    run.START=time.time()
    usage=PRIVATE/f'{kind}-usage-before.log'
    if usage.exists():
        raw=usage.read_text(encoding='utf-8-sig')
        run.START_BALANCE=float(re.search(r'Current balance:\s*([\d.]+)',raw)[1])
    else:
        run.START_BALANCE=run.usage()[0]
    bench.OUT,bench.PRIVATE,bench.INCLUDE_TEARDOWN=OUT,PRIVATE,True
    bench.MANIFEST=run.read(MANIFEST)
    bench.BATCHES=bench.MANIFEST['source']['batch_sequence']
    bench.POOLS={role:run.read(bench.DATA/'data'/f'{role}.json') for role in ('host','guest')}
    assert bench.BATCHES['full_distinct_batches']>=STEPS
    (OUT/MANIFEST.name).write_bytes(MANIFEST.read_bytes())
    run.G.update(OUT=OUT,PRIVATE=PRIVATE,GUEST=run.RUNTIME,POOLS=bench.POOLS,check_commit=bench.verify,
                 HOST_CACHE=run.host.ROOT/'artifacts/p3-cache/host-b2048',
                 FIRST_COMMIT_TIMEOUT=900,COMMIT_TIMEOUT=900,GUEST_HEARTBEAT_SECONDS=20,
                 SOLO_KEEPALIVE_SECONDS=180)
    run.host.EVIDENCE=OUT


def membership(result):
    p=OUT/result['job']/'metrics.jsonl'
    return [row['plan']['global_examples'] for row in run.G['records'](p)]


def assignments(result):
    p=OUT/result['job']/'metrics.jsonl'
    return [row['plan']['assignments'] for row in run.G['records'](p)]


def t4():
    results={}
    bench.clear_guest_examples()
    results['rtx-only']=bench.case('bun-t4-rtx',2048,STEPS,0,'solo')
    for mode,bundle,prefetch in (('individual-off',False,False),('bundle-off',True,False),('bundle-on',True,True)):
        bench.clear_guest_examples()
        row=bench.case('bun-t4-'+mode,2048,STEPS,T4_GUEST,'fixed',input_bundle=bundle,
                       prefetch=prefetch,cached=False)
        assert membership(row)==membership(results['rtx-only'])
        assert row['work_targets']==results['rtx-only']['work_targets']
        assert row['initial_adapter_sha256']==results['rtx-only']['initial_adapter_sha256']
        if 'individual-off' in results:
            assert assignments(row)==assignments(results['individual-off'])
        assert row['guest_input_requests']==(STEPS if bundle else STEPS*T4_GUEST)
        results[mode]=row
        run.host.write(OUT/'t4-comparison.json',results)
    return results


def a100():
    results={}
    for mode in ('rtx-only','a100-only','automatic'):
        bench.clear_guest_examples()
        if mode=='automatic':
            row=bench.auto('bun-a100-auto',STEPS,cached=False,input_bundle=True,cache_already_empty=True)
        else:
            row=bench.case('bun-a100-'+mode,2048,STEPS,2048 if mode=='a100-only' else 0,
                           'solo',input_bundle=mode=='a100-only',cached=False)
        assert membership(row)==membership(results.get('rtx-only',row))
        assert row['initial_adapter_sha256']==results.get('rtx-only',row)['initial_adapter_sha256']
        results[mode]=row
        run.host.write(OUT/'a100-comparison.json',results)
    return results


def scheduler_comparison(suite):
    fallback=suite=='t4-matched'
    modes=('rtx-only','fixed','automatic') if fallback else ('rtx-only','l4-only','automatic')
    blocks=[]
    reference=None
    for block in range(3 if fallback else 1):
        order=modes[block:]+modes[:block]
        trials={}
        blocks.append({'block':block+1,'order':order,'trials':trials})
        for mode in order:
            label=f'{suite}-b{block+1}-{mode}'
            bench.clear_guest_examples()
            if mode=='automatic':
                row=bench.auto(label,STEPS,cached=False,input_bundle=True,prefetch=fallback,
                               cache_already_empty=True)
            else:
                guest=0 if mode=='rtx-only' else T4_GUEST if mode=='fixed' else 2048
                row=bench.case(label,2048,STEPS,guest,'fixed' if mode=='fixed' else 'solo',
                               cached=False,input_bundle=True,prefetch=fallback)
            observed=(membership(row),row['initial_adapter_sha256'],row['work_targets'])
            if reference is None:
                reference=observed
            assert observed==reference, 'Unmatched inputs, initial adapter, or valid target count'
            trials[mode]=row
            run.host.write(OUT/f'{suite}-comparison.json',blocks)
    return blocks


def wait_for_delivery_results():
    deadline=time.monotonic()+4200
    while not (OUT/'t4-endpoint-restored.json').is_file():
        if (OUT/'t4-failure.json').is_file():
            raise RuntimeError('T4 comparison failed; A100 comparison skipped')
        if time.monotonic()>=deadline:
            raise TimeoutError('Timed out waiting for the T4 comparison; A100 comparison skipped')
        time.sleep(10)
    cpu=run.read(OUT/'cpu-comparison.json')
    t4_results=run.read(OUT/'t4-comparison.json')
    before=sum(t4_results['individual-off']['guest_data_wait_seconds'])
    after=sum(t4_results['bundle-off']['guest_data_wait_seconds'])
    if cpu['bundle']['seconds']>0.5*cpu['individual']['seconds'] or before-after<10 or after>0.5*before:
        raise RuntimeError('Bundle did not meet the predeclared delivery improvement; A100 comparison skipped')


def main(suite):
    global OUT
    kind='t4' if suite=='t4-matched' else suite
    scheduler_suite=suite in ('l4','t4-matched')
    if scheduler_suite:
        OUT=SCHEDULER_OUT
        OUT.mkdir(parents=True,exist_ok=True)
    owns_endpoint=False
    try:
        configure(kind)
        if suite=='t4':
            deadline=time.monotonic()+1500
            while not (OUT/'cpu-cleanup.json').exists() and time.monotonic()<deadline:
                time.sleep(5)
            assert (OUT/'cpu-comparison.json').is_file() and (OUT/'cpu-cleanup.json').is_file(), 'CPU comparison incomplete'
        if kind=='a100':
            wait_for_delivery_results()
        owns_endpoint=True
        run.setup(prime=False)
        proof=(OUT/'t4-https.log').read_text()
        expected_gpu={'a100':'A100','l4':'NVIDIA L4','t4':'Tesla T4'}[kind]
        assert expected_gpu in proof, f'Authenticated worker did not report {expected_gpu}'
        (OUT/f'{kind}-authenticated-probe.log').write_text(proof)
        run.G['upload'](bench.DATA/'source.json','expanded-source.json')
        run.G['upload'](Path('adaptive_worker.py'),'adaptive_worker.py')
        run.G['upload'](Path('input_bundle.py'),'input_bundle.py')
        bench.colab_code("from pathlib import Path\nimport shutil\nr=Path('/content/se315')\n"
                        "shutil.copyfile(r/'expanded-source.json',r/'cache/source.json')\n")
        if scheduler_suite:
            blocks=scheduler_comparison(suite)
            result={'blocks':len(blocks),'modes':list(blocks[0]['trials'])}
        else:
            result={'modes':list(t4() if suite=='t4' else a100())}
        run.host.write(OUT/f'{suite}-complete.json',dict(result,steps_per_mode=STEPS))
    except BaseException as error:
        run.host.write(OUT/f'{suite}-failure.json',{'type':type(error).__name__,
            'error':re.sub(r'[A-Za-z0-9.-]+\.ts\.net','[private-host]',str(error))})
        raise
    finally:
        try:
            result=subprocess.run([run.CLI,'stop','-s',f'se315-bundle-{kind}'],capture_output=True,text=True,timeout=90)
            account,burn=run.usage()
            run.host.write(OUT/f'{suite}-cleanup.json',{'stop_exit':result.returncode,'balance_before':run.START_BALANCE,
               'balance_after':account,'account_debit':round(run.START_BALANCE-account,2),'post_stop_rate':burn})
        finally:
            run.host.EVIDENCE=PRIVATE
            if owns_endpoint:
                restored=run.network.stage('adaptive-final')==0
                if restored:
                    run.host.write(OUT/f'{suite}-endpoint-restored.json',{'restored':True})
            if scheduler_suite:
                from bundle_report import render_scheduler
                render_scheduler(OUT)
            else:
                from bundle_report import render
                render()


if __name__=='__main__':
    assert sys.argv[1] in ('t4','a100','l4','t4-matched')
    main(sys.argv[1])
