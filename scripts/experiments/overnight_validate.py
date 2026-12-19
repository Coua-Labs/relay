"""Read-only receipt replay and held-out evaluation in the pinned GPU image."""

import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import benchmark
import scheduling
import session
import train


def validate(name):
    root=Path('/large/jobs')/('p3-'+name)
    manifest=json.loads((root/'manifest.json').read_bytes())
    cfg=manifest['training']
    qwen=Path(json.loads((root/'locations.json').read_bytes())['artifacts'])
    pools={role:json.loads((qwen/'data'/f'{role}.json').read_bytes()) for role in ('host','guest')}
    val=json.loads((qwen/'data/validation.json').read_bytes())
    m=train.build(cfg,str(qwen/'model'),'cuda')
    initial=train.snapshot(m)
    params={k:train.torch.nn.Parameter(v.clone()) for k,v in initial.items()}
    opt=train.optimizer(params.values(),cfg)
    initial_loss=benchmark.evaluate(m,val)
    rows=[]
    db=sqlite3.connect(f'file:{root/"state.sqlite"}?mode=ro',uri=True)
    commits=db.execute('SELECT step,metadata FROM commits ORDER BY step').fetchall()
    assert [step for step,_ in commits]==list(range(cfg['max_steps']))
    for step,raw in commits:
        commit=json.loads(raw)
        picked=scheduling.global_rows(pools,step,cfg['global_batch'])
        expected={r['id']:r for r in picked}
        assert [r['id'] for r in picked]==commit['plan']['global_examples']
        adapter_sha=hashlib.sha256(train.pack(params)).hexdigest()
        receipts=db.execute('SELECT worker,blob,count,metadata,key,digest FROM receipts WHERE step=? ORDER BY worker',(step,)).fetchall()
        assert [w[0] for w in receipts]==sorted(cfg['workers'])
        seen=[];parts=[]
        for role,blob,targets,raw,key,sha in receipts:
            meta=json.loads(raw)
            ids=commit['plan']['assignments'][role]
            assert ids==meta['examples'] and meta['step']==meta['version']==step
            assert meta['adapter_sha256']==adapter_sha
            assert targets==train.count([expected[i] for i in ids])
            assert session.sha(session.canonical({k:v for k,v in meta.items() if not k.startswith('_')})+blob)==sha
            decoded=json.loads(key)
            assert decoded['assignment']==session.sha(session.canonical([commit['plan']['plan_id'],role,ids]))
            gradient=train.unpack(blob)
            assert all(train.torch.isfinite(v).all() for v in gradient.values())
            parts.append((gradient,targets))
            seen.extend(ids)
        assert len(seen)==len(set(seen))==len(expected) and set(seen)==set(expected)
        total=sum(targets for _,targets in parts)
        assert total==commit['valid_targets']
        for k,p in params.items():
            p.grad=sum(g[k] for g,_ in parts)/total
        opt.step()
        assert all(train.torch.isfinite(p).all() for p in params.values())
        rows.append({'step':step,'version':step,'valid_targets':total,'split':commit['plan']['split']})
    state=session.deserialize(db.execute('SELECT blob FROM state WHERE id=1').fetchone()[0])
    assert state['version']==state['step']==len(commits)
    assert all(train.torch.equal(v,state['adapter'][k]) for k,v in params.items())
    train.put(m,state['adapter'])
    return {'job':name,'bitwise_checkpoint_replay':True,'steps':rows,
            'held_out_initial':initial_loss,'held_out_final':benchmark.evaluate(m,val),
            'validation_targets':train.count(val),'atol':1e-5,'rtol':1e-4,
            'scope':'receipt weighting and exact CPU updates; cross-GPU reference parity is separate'}


if __name__=='__main__':
    out=Path(sys.argv[1])
    results=[]
    for name in sys.argv[2:]:
        results.append(validate(name))
        out.write_text(json.dumps(results,indent=2)+'\n')
