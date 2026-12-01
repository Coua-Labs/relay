"""Short durable-plan, sample-isolation and numerical/replay checks."""
import argparse
import base64
import copy
import json
from pathlib import Path

import adaptive
import prepare
import session
import train
import worker


def run(root,output):
    root=Path(root);root.mkdir(parents=True,exist_ok=False)
    source=root/'source';source.mkdir();prepare.fixture(source,2048)
    # A deliberately host-only training example must never be authorized to any guest.
    h=json.loads((source/'data/host.json').read_text());h[0]['host_only']=True
    prepare.write(source/'data/host.json',h)
    archive=root/'fixture-archive';archive.write_bytes(b'unit protocol checks, not a deployable image')
    tests=[]
    for n in (2,3):
        workers=['host','guest','guest2'][:n]
        job=root/('workers-'+str(n))
        options={'policy':'adaptive','global_batch':8,'workers':workers,'prefetch':True,
                 'data_latency_seconds':0,'allow_input_bundle':True}
        session.create(job,source,archive,'fixture-image-check-only','fixture','fp64',6,'adamw',options)
        authority=adaptive.AdaptiveAuthority(job)
        model=train.build(authority.config)
        reference=train.build(authority.config);opt=train.optimizer(train.params(reference).values(),authority.config)
        duplicate=None;events=[]
        for step in range(6):
            plan=authority._plan(step);ids=plan['global_examples']
            actual=[k for subset in plan['assignments'].values() for k in subset]
            assert len(actual)==len(set(actual))==8 and set(actual)==set(ids)
            if h[0]['id'] in ids:
                assert h[0]['id'] in plan['assignments']['host']
            assignments={w:authority.assignment(w) for w in workers}
            if step==0:assert authority.input_path('guest',authority.files[h[0]['id']]['path']) is None
            bundle_id=plan['plan_id']
            assert authority.input_bundle_rows('host',bundle_id) is None
            assert authority.input_bundle_rows('guest','0'*64) is None
            for role in workers[1:]:
                rows=authority.input_bundle_rows(role,bundle_id)
                assert [r['id'] for r in rows]==assignments[role]['examples']
                assert [session.sha(session.canonical(r)) for r in rows]==[x['sha256'] for x in assignments[role]['inputs']]
                if step+1<authority.config['max_steps']:
                    provisional=authority.next_assignment(role)
                    preview=authority.input_bundle_rows(role,provisional['plan_id'])
                    assert [r['id'] for r in preview]==provisional['examples']
            payloads={w:worker.result(model,[authority.byid[k] for k in a['examples']],a,1) for w,a in assignments.items()}
            for w,payload in payloads.items():
                payload.update(examples=assignments[w]['examples'],adapter_download_seconds=.001,
                    compute_seconds=.01*payload['count']*(4 if w=='guest' and 1<=step<4 else 1),
                    data_transfer_bytes=0,data_transfer_seconds=0,data_files_fetched=0,cached_ids=assignments[w]['examples'])
            # Reopening with a partially received plan must retain the exact assignment.
            authority.submit(workers[0],payloads[workers[0]])
            if step==1:
                authority.db.close();authority=adaptive.AdaptiveAuthority(job)
                assert authority.assignment(workers[-1])==assignments[workers[-1]]
                events.append('restart with pending adaptive receipt retained exact plan/version')
            if step==2:
                same=authority.submit(workers[0],payloads[workers[0]])
                assert same['duplicate'] and same['step']==step
                bad=copy.deepcopy(payloads[workers[0]]);bad['loss_sum']+=1
                try:authority.submit(workers[0],bad);raise AssertionError('conflict accepted')
                except ValueError as e:assert 'conflicting' in str(e)
                events.append('identical replay accepted; conflicting duplicate rejected')
            for w in workers[1:]:
                if step==3 and w==workers[-1]:
                    build=authority._build
                    def fail_once(next_step):
                        authority._build=build
                        raise RuntimeError('injected planner failure before durable commit')
                    authority._build=fail_once
                    old=train.pack(authority.state['adapter'])
                    try:authority.submit(w,payloads[w]);raise AssertionError('failure not injected')
                    except RuntimeError:pass
                    assert authority.state['step']==step and train.pack(authority.state['adapter'])==old
                    events.append('failed next-plan transaction restored optimizer/adapter and retried once')
                authority.submit(w,payloads[w])
            before=authority.state['step'];authority.submit(workers[-1],payloads[workers[-1]])
            assert authority.state['step']==before==step+1
            assert authority.input_bundle_rows('guest',bundle_id) is None
            batch=[authority.byid[k] for k in ids]
            grads,count,_,_=train.gradients(reference,batch,1)
            for k,p in train.params(reference).items():p.grad=grads[k]/count
            opt.step()
            comparison=train.compare(train.snapshot(reference),authority.state['adapter'],1e-10,1e-8)
            assert comparison['pass'],comparison
            tests.append({'workers':n,'step':step,'split':plan['split'],'global_examples':ids,
                'valid_targets':{w:payloads[w]['count'] for w in workers},'comparison':comparison})
        assert authority.status()['committed_steps']==list(range(6))
        # Old cached objects lose eligibility when neither current nor tentative plan assigns them.
        obsolete=authority.files[ids[0]]['path']
        assert authority.input_path('guest',obsolete) is None
        authority.db.close()
    public=root/'public';public.mkdir();prepare.fixture(public,128)
    import scheduling
    rows=scheduling.global_rows({'host':h,'guest':json.loads((source/'data/guest.json').read_text())},0,32)
    observed={'host':{'tokens_per_second':100},'guest':{'tokens_per_second':10000}}
    noisy=scheduling.choose({'workers':['host','guest'],'policy':'adaptive'},rows,observed,
        {r['id']:{'bytes':100} for r in rows},{'host':18,'guest':14})
    assert noisy['split']['host']>=16
    events.append('single rate outlier cannot reverse allocation across equal in one step')
    for only in ('host','guest'):
        path=root/('solo-'+only)
        session.create(path,public,archive,'fixture-image-check-only','fixture','fp64',1,'adamw',
            {'policy':'equal','global_batch':8,'workers':[only],'prefetch':False})
        authority=adaptive.AdaptiveAuthority(path);a=authority.assignment(only)
        model=train.build(authority.config)
        payload=worker.result(model,[authority.byid[k] for k in a['examples']],a,1)
        payload['examples']=a['examples']
        authority.submit(only,payload)
        assert authority.status()['committed_steps']==[0] and payload['count']>0
        authority.db.close()
        events.append('single active '+only+' accepted full global batch with host-resident authority')
    result={'pass':True,'scope':'CPU FP64 AdamW fixture; two and three logical workers; injected reported compute cost',
        'events':events+['bundle hashes, exact role assignment, authorized tentative plan and stale-plan rejection kept intact'],
        'tests':tests}
    Path(output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'pass':True,'tests':len(tests),'events':events}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();run(a.root,a.output)
