"""Paired HTTP experiments. CPU/delay runs are scheduling evidence, never two-GPU speedup."""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

import adaptive
import prepare
import session
import train


def port():
    with socket.socket() as s:s.bind(('127.0.0.1',0));return s.getsockname()[1]


def one(root,source,policy,prefetch,batch,steps,device,latency=0,slow=False,interrupt=False):
    root=Path(root);workers=['host','guest']
    session.create(root,source,Path(__file__),'experiment-runtime-source-placeholder','fixture' if device=='cpu' else 'qwen',
        'fp64' if device=='cpu' else 'fp32',steps,'adamw',
        {'policy':policy,'global_batch':batch,'workers':workers,'prefetch':prefetch,'data_latency_seconds':latency})
    address='http://127.0.0.1:'+str(port());tokens=json.loads((root/'secrets.json').read_text())
    server_log=open(root/'server.log','w');processes=[]
    server=subprocess.Popen([sys.executable,'session.py','serve','--root',str(root),'--bind','127.0.0.1','--port',address.rsplit(':',1)[1]],stdout=server_log,stderr=server_log)
    streams=[];commands={};environments={};fault=None
    try:
        import worker
        deadline=time.monotonic()+60
        while True:
            try:worker.request(address,'/status',tokens['host']);break
            except Exception:
                if time.monotonic()>deadline:raise
                time.sleep(.1)
        for w in workers:
            cache=root/(w+'-cache');cache.mkdir()
            # Immutable static snapshot cache is preloaded; only input-example misses vary.
            for name in ['model','source.json']:
                p=Path(source)/name
                if p.is_dir():(cache/name).symlink_to(p.resolve(),target_is_directory=True)
                elif p.exists():shutil.copyfile(p,cache/name)
            if latency==0:
                authority=adaptive.AdaptiveAuthority(root)
                (cache/'examples').mkdir()
                warm_ids={r['id'] for step in range(steps) for r in __import__('scheduling').global_rows(authority.rows,step,batch)}
                for key in warm_ids:(cache/authority.files[key]['path']).write_bytes(session.canonical(authority.byid[key]))
                authority.db.close()
            env=dict(os.environ,PILOT_TOKEN=tokens[w])
            if interrupt and w=='guest':env['PILOT_INTERRUPT_MARKER']=str(root/'interrupted.marker')
            if device=='cpu':
                env['PILOT_DELAY_PER_TARGET']='0.002'
                if w=='guest' and slow:
                    env.update(PILOT_SLOW_BEGIN='4',PILOT_SLOW_END='12',PILOT_SLOW_MULTIPLIER='4')
            stream=open(root/(w+'.log'),'w');streams.append(stream)
            command=[sys.executable,'worker.py','--url',address,'--cache',str(cache),
                '--role',w,'--device',device,'--log',str(root/(w+'.jsonl'))]
            commands[w]=command;environments[w]=env
            processes.append(subprocess.Popen(command,env=env,stdout=stream,stderr=stream))
        if interrupt:
            marker=root/'interrupted.marker';deadline=time.monotonic()+60
            while not marker.exists():
                if time.monotonic()>deadline:raise TimeoutError('interruption marker')
                time.sleep(.02)
            authority=adaptive.AdaptiveAuthority(root);before=authority.assignment('guest');authority.db.close()
            processes[1].kill();processes[1].wait(timeout=10)
            stopped=worker.request(address,'/status',tokens['host'])[0]
            assert stopped['committed_steps']==[] and stopped['version']==0
            authority=adaptive.AdaptiveAuthority(root);after=authority.assignment('guest');authority.db.close()
            assert before==after
            env=dict(environments['guest']);env.pop('PILOT_INTERRUPT_MARKER')
            processes[1]=subprocess.Popen(commands['guest'],env=env,stdout=streams[1],stderr=streams[1])
            fault={'kind':'CPU guest killed after first microbatch backward, before result',
                'step_ids_when_stopped':stopped['committed_steps'],'version_when_stopped':stopped['version'],
                'plan_reused':before['plan_id']==after['plan_id'],'examples_reused':before['examples']==after['examples']}
        for p in processes:
            if p.wait(timeout=900):raise RuntimeError('worker failed; inspect '+str(root))
        authority=adaptive.AdaptiveAuthority(root)
        records=[json.loads(x) for x in (root/'metrics.jsonl').read_text().splitlines()]
        assert [r['step'] for r in records]==[x[0] for x in authority.db.execute('SELECT step FROM commits ORDER BY step')]
        telemetry=list({(v['step'],v['worker']):v for v in map(json.loads,(root/'telemetry.jsonl').read_text().splitlines())}.values())
        initial_config=authority.config
        model=train.build(initial_config,str(Path(source)/'model'),device)
        from benchmark import evaluate
        initial_val=evaluate(model,json.loads((Path(source)/'data/validation.json').read_text()))
        initial_hash=session.sha(train.pack(train.snapshot(model)))
        reference_params={k:train.torch.nn.Parameter(v.clone()) for k,v in train.snapshot(model).items()}
        opt=train.optimizer(reference_params.values(),initial_config)
        for record in records:
            batch_rows=[authority.byid[k] for k in record['plan']['global_examples']]
            g,n,_,_=train.gradients(model,batch_rows,1)
            for k,p in reference_params.items():p.grad=g[k]/n
            opt.step()
            train.put(model,{k:p.detach() for k,p in reference_params.items()})
        atol,rtol=(1e-10,1e-8) if device=='cpu' else (1e-5,1e-4)
        comparison=train.compare(train.snapshot(model),authority.state['adapter'],atol,rtol)
        assert comparison['pass'],comparison
        train.put(model,authority.state['adapter'])
        final_val=evaluate(model,json.loads((Path(source)/'data/validation.json').read_text()))
        authority.db.close()
        return {'policy':policy,'prefetch':prefetch,'global_batch':batch,'steps':steps,'device':device,
            'scope':'two CPU worker processes with injected delay' if device=='cpu' else 'two worker processes sharing one physical RTX 5060 Ti',
            'data_case':'warm example cache' if latency==0 else 'missing examples; injected per-file HTTP latency '+str(latency),
            'injected_slowdown':{'worker':'guest','begin':4,'end':12,'multiplier':4} if slow else None,
            'initial_adapter_sha256':initial_hash,'initial_validation_loss':initial_val,'final_validation_loss':final_val,
            'comparison':comparison,'commits':records,'worker_timings':telemetry,'fault':fault}
    finally:
        for p in processes:
            if p.poll() is None:p.kill();p.wait()
        server.terminate();server.wait(timeout=10);server_log.close()
        for s in streams:s.close()


def main(a):
    root=Path(a.root);root.mkdir(parents=True,exist_ok=False);output=Path(a.output);output.mkdir(parents=True,exist_ok=True)
    if a.device=='cpu':
        source=root/'fixture';source.mkdir();prepare.fixture(source,2048)
    else:source=Path(a.source)
    results=[]
    if a.fault_check:
        clean=one(root/'clean',source,'adaptive',True,8,6,'cpu')
        retry=one(root/'retry',source,'adaptive',True,8,6,'cpu',interrupt=True)
        for label,value in [('clean',clean),('retry',retry)]:
            (output/(label+'.json')).write_text(json.dumps(value,indent=2)+'\n')
        assert [x['plan']['global_examples'] for x in clean['commits']]==[x['plan']['global_examples'] for x in retry['commits']]
        print(json.dumps({'pass':True,'fault':retry['fault'],'committed_steps':[x['step'] for x in retry['commits']]}));return
    cases=[('equal',False),('adaptive',False),('adaptive',True)]
    for block in range(a.blocks):
        for batch in a.batches:
            for latency in ([0,.02] if a.missing else [0]):
                for index in range(3):
                    policy,prefetch=cases[(index+block)%3]
                    tag=f'b{block}-n{batch}-l{latency}-{policy}-p{int(prefetch)}'
                    value=one(root/tag,source,policy,prefetch,batch,a.steps,a.device,latency,a.slow)
                    value['block']=block
                    (output/(tag+'.json')).write_text(json.dumps(value,indent=2)+'\n')
                    results.append(value)
                    print(json.dumps({'case':tag,'pass':value['comparison']['pass']}),flush=True)
    (output/'index.json').write_text(json.dumps([{'file':p.name} for p in output.glob('b*.json')],indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--source');p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--blocks',type=int,default=3);p.add_argument('--steps',type=int,default=18)
    p.add_argument('--batches',type=int,nargs='+',default=[32]);p.add_argument('--missing',action='store_true');p.add_argument('--slow',action='store_true')
    p.add_argument('--fault-check',action='store_true')
    main(p.parse_args())
