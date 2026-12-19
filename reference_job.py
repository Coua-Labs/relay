"""Replay committed membership on a single GPU with a CPU authoritative optimizer."""
import argparse
import json
from pathlib import Path
import torch
import train
import session

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--job',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    authority=session.Authority(a.job)
    c=authority.config
    model=train.build(c,str(authority.artifacts/'model'),'cuda')
    initial=train.snapshot(model)
    params={k:torch.nn.Parameter(v.clone()) for k,v in initial.items()}
    opt=train.optimizer(params.values(),c)
    losses=[]
    for step in range(authority.state['step']):
        half=c['global_batch']//2
        batch=[pool[(half*step+i)%len(pool)] for pool in authority.rows.values() for i in range(half)]
        gradients,n,loss,seconds=train.gradients(model,batch,1)
        for k,p in params.items():
            p.grad=gradients[k]/n
        opt.step()
        train.put(model,{k:p.detach() for k,p in params.items()})
        losses.append({'step':step,'targets':n,'loss_sum':loss,'compute_seconds':seconds})
    atol,rtol=(1e-10,1e-8) if c['precision']=='fp64' else (1e-5,1e-4)
    result=train.compare({k:p.detach() for k,p in params.items()},authority.state['adapter'],atol,rtol)
    output={'pass':result['pass'],'scope':'real one-host two-container trajectory versus single-worker microbatch1 reference',
        'committed_steps':authority.status()['committed_steps'],'comparison':result,'steps':losses}
    Path(a.output).write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({k:v for k,v in output.items() if k not in ('comparison','steps')}))
    if not result['pass']:
        raise SystemExit(1)
