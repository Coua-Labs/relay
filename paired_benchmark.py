"""Write a three-block two-host schedule; execution waits for the real guest."""
import argparse
import json
from pathlib import Path

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--batch',type=int,choices=[8,32,64],default=32)
    p.add_argument('--output',type=Path,default=Path('evidence/adaptive/two-host-plan.json'));a=p.parse_args()
    modes=[('host-solo','host','equal','off'),('guest-solo','guest','equal','off'),
        ('equal','host,guest','equal','off'),('adaptive','host,guest','adaptive','off'),
        ('adaptive-prefetch','host,guest','adaptive','on')]
    trials=[]
    for block in range(3):
        for offset in range(len(modes)):
            label,workers,policy,prefetch=modes[(block+offset)%len(modes)]
            name=f'pair-b{block}-n{a.batch}-{label}'
            trials.append({'block':block,'mode':label,'name':name,'warmup':5,'measured':30,
                'command':['python','p3_host.py','create','--name',name,'--steps','35','--global-batch',str(a.batch),
                    '--workers',workers,'--policy',policy,'--prefetch',prefetch],
                'start_workers':workers.split(','),'cache_condition':'record actual; prime equal data coverage before a warm comparison'})
    result={'status':'proposed; second physical GPU/network deferred','batch':a.batch,'precision':'fp32','microbatch':1,
        'seed':315,'optimizer':'CPU-authoritative AdamW 1e-4/zero decay',
        'global_membership':'same canonical host-half then guest-half source sequence in every mode',
        'validation':'same 64 held-out windows, evaluated on host; never sent to guest',
        'solo_scope':'single active compute worker with the same durable host CPU authority; guest-only includes its host link',
        'manual_actions':'one invite per bounded job; record every action; multi-job unattended orchestration is not implemented',
        'reference':'select faster solo by median across its three matched blocks; retain both solo measurements',
        'cold_start':'measure separately; never clear the friend Docker data; USB/LAN is preloaded',
        'warm_priming':'Use separate authorized host-only and guest-only compute jobs over the same global IDs, outside measured blocks; each solo assignment authorizes its inputs. Reset adapters for every measured trial. Never preload validation or host_only records to guest.',
        'trials':trials}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print('Wrote proposed 15-job matrix; no guest job executed.')
