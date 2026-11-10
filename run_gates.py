"""Execute P0/P1/P2 in the immutable worker image before starting any benchmark."""
import argparse
import json
from pathlib import Path
import subprocess
import time

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--image',required=True)
    p.add_argument('--root',default='C:/sem5/Cloud/Project5/pilot/artifacts')
    p.add_argument('--fault-root',default='image-faults-v1')
    a=p.parse_args()
    evidence=Path('evidence').resolve()
    prefix=['docker','run','--rm','--mount',f'type=bind,source={Path(a.root).resolve()},target=/large',
        '--mount',f'type=bind,source={evidence},target=/evidence']
    cases=[('image-smoke',True,['checks.py','smoke','--cache','/large/qwen','--workload','qwen','--output','/evidence/image-smoke.json']),
        ('cpu-parity',False,['checks.py','parity','--cache','/large/fixture','--precision','fp64','--device','cpu','--output','/evidence/cpu-parity.json']),
        ('gpu-parity',True,['checks.py','parity','--cache','/large/fixture','--precision','fp32','--device','cuda','--output','/evidence/gpu-parity.json']),
        ('qwen-parity',True,['checks.py','parity','--cache','/large/qwen','--workload','qwen','--precision','fp32','--device','cuda','--reference-microbatch','1','--output','/evidence/qwen-parity.json']),
        ('integration',False,['integration.py','--root','/large/'+a.fault_root,'--artifacts','/large/fixture',
            '--archive','/app/train.py','--image-id',a.image,'--output','/evidence/integration.json'])]
    # Fault suite tests coordination, not artifact distribution: its isolated manifest uses
    # a small source-file placeholder archive, explicitly distinct from the real job manifest.
    with open(evidence/'gate-commands.jsonl','a',encoding='utf-8') as records:
        for name,gpu,cmd in cases:
            command=prefix+(['--gpus','all'] if gpu else [])+[a.image,'python']+cmd
            start=time.perf_counter()
            with open(evidence/(name+'.log'),'w',encoding='utf-8') as log:
                result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
            record={'gate':name,'command':command,'seconds':time.perf_counter()-start,'exit_code':result.returncode}
            records.write(json.dumps(record)+'\n');records.flush()
            print(json.dumps(record),flush=True)
            if result.returncode:
                raise SystemExit(result.returncode)
