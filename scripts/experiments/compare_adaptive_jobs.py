"""Independent sequential GPU replay of durable receipts, gradients and adapter deltas."""
import argparse
import json
from pathlib import Path

import adaptive
import train

def run(roots,output):
    cases=[];model=None
    for root in map(Path,roots):
        for job in sorted(root.glob('b*')):
            if not (job/'state.sqlite').exists():continue
            a=adaptive.AdaptiveAuthority(job)
            if model is None:model=train.build(a.config,str(a.artifacts/'model'),'cuda');initial=train.snapshot(model)
            train.put(model,initial)
            params={k:train.torch.nn.Parameter(v.clone()) for k,v in initial.items()}
            opt=train.optimizer(params.values(),a.config);steps=[]
            for step,blob in a.db.execute('SELECT step,metadata FROM commits ORDER BY step'):
                record=json.loads(blob);rows=[a.byid[k] for k in record['plan']['global_examples']]
                reference,n,_,_=train.gradients(model,rows,1)
                reference={k:v/n for k,v in reference.items()}
                entries=a.db.execute('SELECT blob,count FROM receipts WHERE step=? ORDER BY worker',(step,)).fetchall()
                actual=train.aggregate([(train.unpack(b),c) for b,c in entries])
                gradients=train.compare(reference,actual,1e-5,1e-4)
                assert gradients['pass'],(job,step,gradients)
                for k,p in params.items():p.grad=reference[k]
                opt.step();train.put(model,{k:p.detach() for k,p in params.items()})
                steps.append({'step':step,'valid_targets':n,'gradient_comparison':gradients})
            final={k:p.detach() for k,p in params.items()}
            parameters=train.compare(final,a.state['adapter'],1e-5,1e-4)
            deltas=train.compare({k:v-initial[k] for k,v in final.items()},
                {k:v-initial[k] for k,v in a.state['adapter'].items()},1e-5,1e-4)
            assert parameters['pass'] and deltas['pass'],(job,parameters,deltas)
            cases.append({'job':job.name,'global_batch':a.config['global_batch'],'policy':a.config['policy'],
                'prefetch':a.config['prefetch'],'steps':steps,'parameters':parameters,'adapter_deltas':deltas})
            a.db.close()
            print(json.dumps({'job':job.name,'pass':True}),flush=True)
    value={'pass':True,'scope':'one actual RTX 5060 Ti; sequential microbatch-1 reference; CPU AdamW; original FP32 tolerances',
        'note':'Step zero starts from identical weights; later gradient comparisons include any prior floating-point trajectory difference.',
        'cases':cases}
    Path(output).write_text(json.dumps(value,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',nargs='+',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    run(a.roots,a.output)
