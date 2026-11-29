"""Replay the three archived scheduler traces and a labeled controlled-delay model."""

import copy
import json
from pathlib import Path
import statistics
import sys

import scheduling


ARCHIVE = Path('evidence/adaptive/colab-wan-six/benchmark')
OUT = Path('evidence/adaptive/overnight')


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def write(path, result):
    path.write_text(json.dumps(result, indent=2) + '\n')


def row_inputs():
    pools={r:read(Path(f'artifacts/qwen/data/{r}.json')) for r in ('host','guest')}
    files={r['id']:{'bytes':len(json.dumps(r,sort_keys=True,separators=(',',':')).encode())}
           for pool in pools.values() for r in pool}
    return pools,files


def replay(pools,files):
    trials=[]
    for block,example in enumerate((4,5,5)):
        path=ARCHIVE/f'wan-pair-b{block}-n32-adaptive'
        cfg=read(path/'manifest.json')['training']
        records=lines(path/'metrics.jsonl')
        workers={role:{r['step']:r for r in lines(path/(role+'.jsonl'))} for role in cfg['workers']}
        observed,robust={},{}
        exact,trace=[],[]
        previous=None
        for step,record in enumerate(records):
            rows=scheduling.global_rows(pools,step,32)
            plan=scheduling.choose(cfg,rows,observed,files,previous)
            assert plan['assignments']==record['plan']['assignments']
            assert plan['split']==record['plan']['split']
            physical={}
            for w in record['workers']:
                role=w['worker']
                worker=workers[role][step]
                assert w['examples']==worker['examples']==plan['assignments'][role]
                assert w['version']==worker['version']==step and w['adapter_sha256']==worker['adapter_sha256']
                assert w['count']==worker['count'] and not w['data_files_fetched']
                physical[role]={k:w[k] for k in ('count','actual_compute_seconds','compute_service_wall_seconds',
                                'adapter_request_seconds','adapter_download_seconds','upload_previous_seconds',
                                '_receive_seconds','_arrival_elapsed_seconds')}
                physical[role].update({k:worker[k] for k in ('gradient_upload_seconds','peer_wait_seconds',
                                                        'coordinator_wait_seconds','client_step_seconds')})
                scheduling.update(observed,role,w,plan['assignments'][role])
                scheduling.update(robust,role,w,plan['assignments'][role],robust=True)
            previous=plan['split']
            exact.append(previous)
            if step+1<len(records):
                next_rows=scheduling.global_rows(pools,step+1,32)
                outcome=scheduling.choose(cfg,next_rows,observed,files,previous)
                alternative=scheduling.choose(dict(cfg,robust_scheduler=True),next_rows,robust,files,previous)
                assert outcome['split']==records[step+1]['plan']['split']
                trace.append({'observed_step':step,'measured':physical,'old_split':previous,
                              'next_split':outcome['split'],'old_projected_finish':outcome['predicted_previous_max_seconds'],
                              'selected_projected_finish':outcome['predicted_finish_seconds'],
                              'original_ema':outcome['observations'],
                              'robust_counterfactual_split':alternative['split'],
                              'robust_counterfactual_inputs':alternative['observations']})
        trials.append({'block':block+1,'worked_transition':trace[example],'first_measured_split':exact[5],
                       'first_measured_decision':trace[4],
                       'matching_steps':len(exact),'all_splits':exact,'all_transitions':trace,
                       'mapping':{'host':'released Docker RTX worker','guest':next(
                           s['gpu'] for line in (path/'guest.log').read_text().splitlines()
                           if line.startswith('{') and (s:=json.loads(line)).get('authenticated'))}})
    return trials


def synthetic(pools,files):
    """Replay specified rates and fixed costs. No GPU or network was timed here."""
    host_rates=[2150]*6+[110]*8+[2150]*12
    result={}
    for mode in ('fixed','adaptive'):
        cfg={'workers':['host','guest'],'policy':'adaptive' if mode=='adaptive' else 'equal',
             'robust_scheduler':mode=='adaptive','initial_split':{'host':31,'guest':1}}
        if mode=='fixed':
            cfg['fixed_split']={'host':31,'guest':1}
        previous,observed,trace=None,{},[]
        for step,rate in enumerate(host_rates):
            rows=scheduling.global_rows(pools,step,32)
            plan=scheduling.choose(cfg,rows,observed,files,previous)
            counts=plan['split']
            assert sum(counts.values())==32
            phases={'host': (rate,.08,.02),'guest':(730,2.7,13.35)}
            times={}
            for role,(speed,down,up) in phases.items():
                count=counts[role]*127
                compute=count/speed
                item={'compute_seconds':compute,'actual_compute_seconds':compute,'count':count,
                      'adapter_download_seconds':down,'_receive_seconds':up}
                scheduling.update(observed,role,item,plan['assignments'][role],robust=mode=='adaptive')
                times[role]=compute+down+up
            trace.append({'step':step,'split':counts,'predicted_step_seconds':max(times.values())})
            previous=counts
        result[mode]={'predicted_seconds':sum(r['predicted_step_seconds'] for r in trace),'trace':trace}
    return {'scope':'Synthetic planning replay with trace-informed service rates; no measured speedup',
            'phase_lengths':[6,8,12], 'host_targets_per_second':host_rates, 'results':result}


def regression(trials,pools,files):
    for t in trials:
        assert t['matching_steps']==35
        w=t['worked_transition']
        assert w['next_split']['guest']>w['old_split']['guest']
        assert w['measured']['host']['adapter_download_seconds']>60
    rows=scheduling.global_rows(pools,6,32)
    cfg={'workers':['host','guest'],'policy':'adaptive','robust_scheduler':True}
    history={}
    for spike in (.1,.1,.1,68,.1):
        for role,rate,down,up in (('host',2000,spike,.01),('guest',720,2.7,13.3)):
            report={'count':127,'actual_compute_seconds':127/rate,'compute_seconds':127/rate,
                    'adapter_download_seconds':down,'_receive_seconds':up}
            scheduling.update(history,role,report,[],robust=True)
    assert abs(history['host']['transfer_seconds']-.11)<1e-10
    assert scheduling.choose(cfg,rows,history,files,{'host':31,'guest':1})['split']=={'host':31,'guest':1}


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    pools,files=row_inputs()
    results=replay(pools,files)
    regression(results,pools,files)
    write(OUT/'historical-replay.json',results)
    write(OUT/'controlled-model-replay.json',synthetic(pools,files))
    for t in results:
        selected=t['worked_transition']
        print('block',t['block'],'step',selected['observed_step'],selected['old_split'],'->',
              selected['next_split'],'robust replay',selected['robust_counterfactual_split'])
