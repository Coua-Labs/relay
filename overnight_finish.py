"""Validate completed checkpoints, render evidence, and publish the private branch."""

import json
from pathlib import Path
import re
import subprocess
import sys

import p3_host as host


OUT=Path('evidence/adaptive/overnight')
BRANCH='experiment/wan-scheduler-crossover'
REPO='crankysmh47/distributed-gpu-finetuning'


def call(*args, **kw):
    return subprocess.run(args,check=True,timeout=kw.pop('timeout',90),**kw)


def validation():
    ledger=OUT/'completed.jsonl'
    if not ledger.is_file():
        return
    rows=[json.loads(line) for line in ledger.read_bytes().splitlines()]
    distributed=[r for r in rows if r['share']<r['batch'] and not r['delay']]
    jobs=[]
    if distributed:
        paired_batches=[b for b in (32,64,128) if (OUT/f'pairs-{b}.json').exists()]
        batch=max(paired_batches) if paired_batches else max(r['batch'] for r in distributed)
        candidates=[r for r in distributed if r['batch']==batch and r['mode']=='fixed']
        if candidates:
            representative=max(candidates,key=lambda r:r['tps'])
            jobs.append(representative.get('job',representative['name']))
            ref=next((r for r in rows if r['batch']==batch and r['mode']=='solo' and r['block']==representative['block']),None)
            if ref:
                jobs.append(ref.get('job',ref['name']))
            adaptive=next((r for r in distributed if r['batch']==batch and r['mode']=='adaptive'
                           and r['block']==representative['block']),None)
            if adaptive:
                jobs.append(adaptive.get('job',adaptive['name']))
        adaptive=next((r for r in distributed if r['mode']=='adaptive'),None)
        if adaptive and not any('adaptive' in name for name in jobs):
            jobs.append(adaptive.get('job',adaptive['name']))
    if not jobs:
        jobs=[rows[0].get('job',rows[0]['name'])] if rows else []
    if not jobs:
        return
    script=Path('overnight_validate.py').resolve()
    with (OUT/'receipt-validation.log').open('wb') as output:
        call('docker','run','--rm','--gpus','all',
             '--mount',f'type=bind,source={host.ARTIFACTS},target=/large,readonly',
             '--mount',f'type=bind,source={OUT.resolve()},target=/evidence',
             '--mount',f'type=bind,source={script},target=/app/overnight_validate.py,readonly',
             host.IMAGE['image_id'],'python','/app/overnight_validate.py','/evidence/receipt-validation.json',
             *jobs,stdout=output,stderr=subprocess.STDOUT,timeout=420)


def publish():
    repo=json.loads(call('gh','repo','view',REPO,'--json','isPrivate,defaultBranchRef',capture_output=True).stdout)
    assert repo['isPrivate'] and repo['defaultBranchRef']['name']=='main'
    branch=call('git','branch','--show-current',capture_output=True,text=True).stdout.strip()
    assert branch==BRANCH, 'Checkout changed after the run. Results were preserved locally.'
    call('git','diff','--cached','--quiet')
    paths=[Path('OVERNIGHT_WAN_RESULTS.md')]
    keys=('plan.json','completed.jsonl','usage-final.json','t4-https.log','t4-cleanup.log',
          'receipt-validation.json','allocation.png','throughput.png')
    paths.extend(OUT/key for key in keys if (OUT/key).is_file())
    for pattern in ('pairs-*.json','calibration-*.json'):
        paths.extend(OUT.glob(pattern))
    for path in paths:
        raw=path.read_bytes()
        assert not re.search(rb'https://login\.tailscale\.com/a/|se315:[A-Za-z0-9_-]{100,}|'
                             rb'[A-Za-z0-9.-]+\.ts\.net|Bearer [A-Za-z0-9_-]{30,}',raw),path
    call('git','add','--',*[str(p) for p in paths])
    changed=subprocess.run(['git','diff','--cached','--quiet']).returncode
    if changed==1:
        call('git','commit','-m','Record overnight WAN crossover and changing-load results')
    elif changed:
        raise RuntimeError('git could not verify the staged results')
    call('git','push','origin',BRANCH)


if __name__=='__main__':
    try:
        validation()
    except (AssertionError, subprocess.SubprocessError) as error:
        (OUT/'validation-failure.json').write_text(json.dumps({'error':str(error)})+'\n')
    call(sys.executable,'overnight_report.py')
    publish()
