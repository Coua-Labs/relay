"""Summarize measured cases without converting local emulation into WAN evidence."""
import hashlib
import json
from pathlib import Path
import statistics as S

ROOT=Path(__file__).resolve().parent
E=ROOT/'evidence/adaptive'

def median(xs):return S.median(xs) if xs else None

def load_cases(folder):
    return [(p,json.loads(p.read_text())) for p in (E/folder).glob('b*.json')]

def summarize_case(d,begin=1,end=None):
    commits=[c for c in d['commits'] if begin<=c['step']<(end or d['steps'])]
    timings=[w for w in d['worker_timings'] if begin<=w['step']<(end or d['steps'])]
    elapsed=sum(c['coordinator_step_seconds'] for c in commits)
    return {'steps':[c['step'] for c in commits],
        'valid_targets':sum(c['valid_targets'] for c in commits),'elapsed_seconds':elapsed,
        'valid_targets_per_second':sum(c['valid_targets'] for c in commits)/elapsed,
        'median_step_seconds':median([c['coordinator_step_seconds'] for c in commits]),
        'median_coordinator_commit_seconds':median([c['aggregation_optimizer_checkpoint_seconds'] for c in commits]),
        'median_worker_data_ready_wait_seconds':median([w['data_ready_wait_seconds'] for w in timings]),
        'median_worker_peer_wait_seconds':median([w['peer_wait_seconds'] for w in timings]),
        'median_worker_wait_for_other_arrival_seconds':median([
            max(v['_arrival_elapsed_seconds'] for v in c['workers'])-w['_arrival_elapsed_seconds']
            for c in commits for w in c['workers']]),
        'median_worker_adapter_download_seconds':median([w['adapter_download_seconds'] for w in timings]),
        'median_worker_gradient_upload_seconds':median([w['gradient_upload_seconds'] for w in timings]),
        'median_worker_coordinator_wait_seconds':median([w.get('coordinator_wait_seconds',0) for w in timings]),
        'input_bytes':sum(w['data_transfer_bytes'] for w in timings),
        'input_fetch_seconds':sum(w['data_transfer_seconds'] for w in timings),
        'compute_overlapped_input_fetch_seconds':sum(w['prefetch_overlap_seconds'] for w in timings)}

def main():
    out={'scope':'local CPU injected delay or one physical GPU; no WAN or independent-GPU claim',
        'cases':[],'controlled':[],'prefetch_pairs':[],'solo':{},'break_even_model':[]}
    cases=[]
    for folder in ['cpu-final-runtime','qwen32-final-runtime']:
        for p,d in load_cases(folder):
            cases.append((p,d))
            # Explicit coverage and equality of the fixed-work sample sequence.
            for c in d['commits']:
                ids=[i for subset in c['plan']['assignments'].values() for i in subset]
                assert len(ids)==len(set(ids))==d['global_batch'] and set(ids)==set(c['plan']['global_examples'])
                assert sum(w['count'] for w in c['workers'])==c['valid_targets']
                assert all(w['version']==c['step'] and w['plan_id']==c['plan']['plan_id'] for w in c['workers'])
            assert d['comparison']['pass']
            peers=[v for _,v in cases if v['device']==d['device'] and v['global_batch']==d['global_batch'] and v['steps']==d['steps']]
            for peer in peers:
                assert peer['initial_adapter_sha256']==d['initial_adapter_sha256']
                assert [c['plan']['global_examples'] for c in peer['commits']]==[c['plan']['global_examples'] for c in d['commits']]
                assert [c['valid_targets'] for c in peer['commits']]==[c['valid_targets'] for c in d['commits']]
                assert abs(peer['final_validation_loss']-d['final_validation_loss'])<1e-5
            out['cases'].append({'file':str(p.relative_to(E)), 'block':d['block'],'device':d['device'],
                'batch':d['global_batch'],'policy':d['policy'],'prefetch':d['prefetch'],'data_case':d['data_case'],
                'initial_validation_loss':d['initial_validation_loss'],'final_validation_loss':d['final_validation_loss'],
                'measured_worker_totals':d.get('measured_worker_totals',{}),
                'comparison':{k:v for k,v in d['comparison'].items() if k!='tensors'},
                'all_sample_and_version_checks_pass':True,**summarize_case(d)})
    for p,d in cases:
        if d['policy']!='adaptive':continue
        equal=next(v for _,v in cases if v['device']==d['device'] and v['global_batch']==d['global_batch'] and v['block']==d['block'] and v['data_case']==d['data_case'] and v['policy']=='equal')
        if d['device']=='cpu':
            a=summarize_case(d,4,12);e=summarize_case(equal,4,12)
            changed=next((c['step'] for c in d['commits'][5:12] if c['plan']['split']!=d['commits'][4]['plan']['split']),None)
            minimum=min(c['plan']['split']['guest'] for c in d['commits'][5:12])
            recovered=next((c['step'] for c in d['commits'][13:] if c['plan']['split']['guest']>minimum),None)
            out['controlled'].append({'file':str(p.relative_to(E)),'block':d['block'],'prefetch':d['prefetch'],'data_case':d['data_case'],
                'slowdown_steps_inclusive':[4,11],'equal':e,'adaptive':a,
                'throughput_gain_fraction':a['valid_targets_per_second']/e['valid_targets_per_second']-1,
                'first_changed_allocation_after_slowdown':changed,'response_commits':changed-4 if changed is not None else None,
                'first_allocation_toward_equal_after_recovery':recovered,
                'splits_by_step':[{'step':c['step'],**c['plan']['split']} for c in d['commits']]})
        if d['prefetch']:
            off=next(v for _,v in cases if v['device']==d['device'] and v['global_batch']==d['global_batch'] and v['block']==d['block'] and v['data_case']==d['data_case'] and v['policy']=='adaptive' and not v['prefetch'])
            out['prefetch_pairs'].append({'device':d['device'],'batch':d['global_batch'],'block':d['block'],'data_case':d['data_case'],
                'off':summarize_case(off),'on':summarize_case(d)})
    for b in [8,32,64]:
        path=ROOT/('evidence/benchmark/summary.json' if b==8 else f'evidence/adaptive/solo-b{b}/summary.json')
        d=json.loads(path.read_text());blocks=d['blocks']
        out['solo'][str(b)]={'historical_unmatched_date':b==8,'blocks':blocks,
            'median_targets_per_second':median([v['valid_targets_per_second'] for v in blocks]),
            'median_step_seconds':median([v['median_step_seconds'] for v in blocks])}
        compute=median([v['median_compute_seconds'] for v in blocks])
        protocol_commits=[c['aggregation_optimizer_checkpoint_seconds'] for _,v in cases
            if v['device']=='cuda' and v['global_batch']==b and v['policy']=='equal' and v['data_case']=='warm example cache'
            for c in v['commits'][1:]]
        commit_cost=median(protocol_commits)
        # One remote worker; both raw tensors are exactly 1,094,464 bytes.
        wire=2*((1094464+2)//3*4)
        for guest_relative_rate in [.5,1,2]:
            faster_solo=compute/max(1,guest_relative_rate)
            ideal_distributed=compute/(1+guest_relative_rate)
            saved=faster_solo-ideal_distributed
            image=json.loads((E/'image.json').read_text())
            manifest=json.loads((ROOT/'evidence/manifest.json').read_text())
            cold_static=image['archive_bytes']+sum(f['bytes'] for f in manifest['files'] if 'guest' in f['roles'] and not f['path'].startswith('data/'))
            at100=wire*8/100e6+.02
            at20=wire*8/20e6+.02
            out['break_even_model'].append({'batch':b,'solo_compute_seconds':compute,
                'assumed_guest_rate_divided_by_host':guest_relative_rate,
                'assumed_faster_solo_compute_seconds':faster_solo,
                'ideal_adaptive_compute_seconds':ideal_distributed,
                'ideal_equal_compute_seconds':max(compute/2,compute/(2*guest_relative_rate)),
                'optimistic_adaptive_compute_saving_seconds':saved,'base64_tensor_body_bytes_roundtrip':wire,
                'measured_shared_gpu_protocol_commit_seconds':commit_cost,
                'minimum_symmetric_mbps_with_that_extra_commit_cost':wire*8/(saved-.02-commit_cost)/1e6 if commit_cost is not None and saved>.02+commit_cost else None,
                'assumed_roundtrip_latency_seconds':.02,
                'minimum_symmetric_mbps_ignoring_control_and_extra_commit_cost':wire*8/max(saved-.02,1e-9)/1e6,
                'assumed_100mbps_roundtrip_tensor_plus_latency_seconds':at100,
                'assumed_20mbps_roundtrip_tensor_plus_latency_seconds':at20,
                'assumed_100mbps_cold_static_transfer_seconds':cold_static*8/100e6,
                'optimistic_100mbps_cold_amortization_updates':cold_static*8/100e6/(saved-at100) if saved>at100 else None})
    out['model_limit']='Model against the faster assumed kernel-only solo GPU: measured host compute/payloads, assumed guest rate and link. Compute-only bounds exclude commit. The separate extra-commit column includes measured local Windows-bind-store aggregation/checkpoint latency; it still excludes receipt/control, contention, setup and variable links. Kernel solo has no SQLite durability; the proposed paired protocol jobs all use the same durable authority, so measure them before comparing. Faster solo=C/max(1,r); equal compute=max(C/2,C/(2r)); adaptive ideal=C/(1+r). Cold amortization is the optimistic compute-only bound, not a measured setup result.'
    (E/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'cases':len(out['cases']),'controlled':len(out['controlled']),'prefetch_pairs':len(out['prefetch_pairs'])}))

if __name__=='__main__':main()
