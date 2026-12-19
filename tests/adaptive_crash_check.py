"""Process death on either side of the adaptive SQLite commit; mount into release image."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import adaptive
import prepare
import session
import train
import worker

def run(root,output):
    root=Path(root);root.mkdir(parents=True,exist_ok=False)
    source=root/'fixture';source.mkdir();prepare.fixture(source,128)
    archive=root/'placeholder';archive.write_bytes(b'commit test only')
    finals={};results=[]
    for scenario in ['clean','before_commit','after_commit']:
        path=root/scenario
        session.create(path,source,archive,'commit-check-placeholder','fixture','fp64',3,'adamw',
            {'policy':'adaptive','global_batch':8,'workers':['host','guest'],'prefetch':True})
        a=adaptive.AdaptiveAuthority(path);model=train.build(a.config);event={}
        for step in range(3):
            assignments={w:a.assignment(w) for w in a.workers}
            payloads={}
            for w,x in assignments.items():
                p=worker.result(model,[a.byid[k] for k in x['examples']],x,1)
                p.update(examples=x['examples'],compute_seconds=.01*p['count']*(4 if w=='guest' else 1))
                payloads[w]=p
            a.submit('host',payloads['host'])
            if step==0 and scenario!='clean':
                (path/'retry.json').write_text(json.dumps(payloads['guest']))
                expected_plan=a.assignment('guest');a.db.close()
                code="import json,sys; from pathlib import Path; import adaptive; p=Path(sys.argv[1]); a=adaptive.AdaptiveAuthority(p); a.submit('guest',json.loads((p/'retry.json').read_text()))"
                proc=subprocess.run([sys.executable,'-c',code,str(path)],env=dict(os.environ,PILOT_CRASH=scenario),capture_output=True,text=True)
                assert proc.returncode==({'before_commit':71,'after_commit':72}[scenario]),proc.stderr
                a=adaptive.AdaptiveAuthority(path)
                event={'process_exit':proc.returncode,'steps_on_restart':a.status()['committed_steps'],'version_on_restart':a.state['version']}
                assert a.state['step']==(0 if scenario=='before_commit' else 1)
                if scenario=='before_commit':assert a.assignment('guest')==expected_plan
                a.submit('guest',payloads['guest'])
                assert a.status()['committed_steps']==[0]
            else:a.submit('guest',payloads['guest'])
            # Identical accepted payload never commits twice, even after restart.
            a.submit('guest',payloads['guest'])
            assert a.status()['committed_steps']==list(range(step+1))
        finals[scenario]=a.state
        comparison=train.compare(finals['clean']['adapter'],a.state['adapter'],0,0)
        assert comparison['pass']
        for k,state in finals['clean']['optimizer']['state'].items():
            assert all(train.torch.equal(v,a.state['optimizer']['state'][k][name]) for name,v in state.items())
        results.append({'scenario':scenario,'pass':True,'event':event,'committed_steps':a.status()['committed_steps'],
            'parameters':comparison,'optimizer_moments_exact_match':True})
        a.db.close()
    clean=adaptive.AdaptiveAuthority(root/'clean')
    retry=adaptive.AdaptiveAuthority(root/'before_commit')
    assert [json.loads(r[0])['global_examples'] for r in clean.db.execute('SELECT metadata FROM plans ORDER BY step')]==[json.loads(r[0])['global_examples'] for r in retry.db.execute('SELECT metadata FROM plans ORDER BY step')]
    clean.db.close();retry.db.close()
    value={'pass':True,'scope':'CPU FP64 fixture; real coordinator process death at transaction hooks', 'tests':results}
    Path(output).write_text(json.dumps(value,indent=2)+'\n');print(json.dumps({'pass':True,'scenarios':len(results)}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    run(a.root,a.output)
