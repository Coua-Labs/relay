"""Bounded integer split search; no optimizer or model logic lives here."""
import math
import statistics


def global_rows(pools, step, batch):
    from train import CAUSAL_V1
    return CAUSAL_V1.global_batch(pools, step, batch)


def compositions(total, workers):
    if workers == 1:
        yield (total,)
    else:
        for first in range(1, total-workers+2):
            for rest in compositions(total-first, workers-1):
                yield (first,)+rest


def allocation(rows, workers, counts):
    result = {w: [] for w in workers}
    protected = [r for r in rows if r.get('host_only', False)]
    if protected and ('host' not in workers or len(protected) > counts[workers.index('host')]):
        return None
    if protected:
        result['host'] = protected[:]
    remaining = iter(r for r in rows if not r.get('host_only', False))
    for w, n in zip(workers, counts):
        result[w].extend(next(remaining) for _ in range(n-len(result[w])))
    return result


def bounded_candidates(rows, workers, observed, old, equal, limit, costs_by_id, rate_key):
    """Use the affine minimax starting point and refine against the exact row costs."""
    from execution import allocation as minimax
    total = len(rows)
    mean = sum(costs_by_id[r['id']] for r in rows) / total
    protected = sum(bool(r.get('host_only')) for r in rows)
    lower = [max(1, p - limit, e if p > e else 1, protected if w == 'host' else 1)
             for w, p, e in zip(workers, old, equal)]
    upper = [min(p + limit, e if p < e else total) for p, e in zip(old, equal)]
    costs = [(max(1e-9, mean / observed[w][rate_key] + observed[w].get('fetch_seconds_per_file', 0)),
              observed[w].get('transfer_seconds', 0)) for w in workers]
    try:
        best, _ = minimax(total, costs, lower, upper)
    except ValueError:
        return [old]
    candidates = {tuple(old), tuple(best)}
    for i, n in enumerate(best):
        if n <= lower[i]:
            continue
        for j, m in enumerate(best):
            if i == j or m >= upper[j]:
                continue
            proposal = best[:]
            proposal[i] -= 1
            proposal[j] += 1
            candidates.add(tuple(proposal))
    return sorted(candidates)


def choose(config, rows, observed, files, previous=None, *, work=None):
    if work is None:
        from train import CAUSAL_V1
        work = CAUSAL_V1.work
    costs_by_id = {row['id']: work([row]) for row in rows}
    rate_key = 'work_units_per_second' if 'workload_contract' in config else 'tokens_per_second'

    workers=config['workers']; batch=len(rows)
    equal=tuple(batch//len(workers)+(i < batch%len(workers)) for i in range(len(workers)))
    initial=tuple(config.get('initial_split', {}).get(w, equal[i]) for i,w in enumerate(workers))
    fixed=tuple(config['fixed_split'][w] for w in workers) if 'fixed_split' in config else equal
    if any(min(s) <= 0 or sum(s) != batch for s in (initial, fixed)):
        raise ValueError('allocation must cover the global batch and keep each active worker nonempty')
    old=tuple(previous.get(w, initial[i]) for i,w in enumerate(workers)) if previous else initial
    limit=max(1,math.ceil(batch/8))
    known=all(observed.get(w,{}).get(rate_key,0)>0 for w in workers)
    if config.get('robust_scheduler'):
        known=known and all(len(observed[w]['transfer_samples']) >= 3 for w in workers)
    if config['policy']=='adaptive' and known and (batch > 128 or len(workers) > 3):
        search = bounded_candidates(rows, workers, observed, old, equal, limit, costs_by_id, rate_key)
    else:
        search = compositions(batch,len(workers)) if config['policy']=='adaptive' and known else [initial if config['policy']=='adaptive' else fixed]
    best=None;old_finish=None
    for counts in search:
        if any(abs(a-b)>limit for a,b in zip(counts,old)) and config['policy']=='adaptive' and known:
            continue
        if config['policy']=='adaptive' and any((n-e)*(p-e)<0 for n,p,e in zip(counts,old,equal)):
            continue  # Cross equal on one boundary, reverse only on a later observation.
        assigned=allocation(rows,workers,counts)
        if assigned is None:
            continue
        predicted={}; missing={}
        for w in workers:
            stats=observed.get(w,{})
            units=sum(costs_by_id[r['id']] for r in assigned[w])
            cached=set(stats.get('cached_ids',[]))
            absent=[r for r in assigned[w] if r['id'] not in cached]
            missing[w]=sum(files[r['id']]['bytes'] for r in absent)
            # Include exposed transfer, measured fetch cost, and work rate.
            predicted[w]=units/max(stats.get(rate_key,1),1e-9)+stats.get('transfer_seconds',0)
            predicted[w]+=len(absent)*stats.get('fetch_seconds_per_file',0)
        score=(max(predicted.values()),sum(abs(a-b) for a,b in zip(counts,old)),counts)
        if counts==old:old_finish=max(predicted.values())
        if best is None or score < best[0]:
            best=(score,assigned,dict(zip(workers,counts)),predicted,missing)
    if best is None:
        raise ValueError('no feasible allocation respecting host-only examples and change bound')
    _,assigned,split,predicted,missing=best
    decision = ('fixed' if config['policy'] == 'equal' else 'warming' if not known else
                'kept' if split == dict(zip(workers, old)) else 'changed')
    return {'assignments':{w:[r['id'] for r in assigned[w]] for w in workers},'split':split,
        'previous_split':dict(zip(workers,old)),'max_change_per_worker':limit,
        'predicted_finish_seconds':predicted,'predicted_missing_bytes':missing,
        'predicted_previous_max_seconds':old_finish,'decision':decision,
        'observations':{w:{rate_key + '_ema':observed.get(w,{}).get(rate_key),
            'exposed_transfer_seconds_ema':observed.get(w,{}).get('transfer_seconds'),
            'fetch_seconds_per_file_ema':observed.get(w,{}).get('fetch_seconds_per_file'),
            'known_cached_examples':len(observed.get(w,{}).get('cached_ids',[]))} for w in workers},
        'reason':('explicit fixed split' if 'fixed_split' in config else 'equal policy')
        if config['policy']=='equal' else 'bootstrap allocation: rates warming' if not known
        else 'minimize slowest predicted finish with measured rates, transfers, cache misses and bounded changes'}


def update(observed, worker, metadata, current_ids, *, robust=False):
    before=observed.get(worker,{})
    rate_key = 'work_units_per_second' if '_work_units' in metadata else 'tokens_per_second'
    units = metadata.get('_work_units', metadata['count'])
    seconds=max(metadata.get('compute_service_wall_seconds',metadata['compute_seconds']),1e-9)
    rate=units/seconds
    transfer=metadata.get('adapter_download_seconds',0)+metadata.get('upload_previous_seconds',metadata.get('_receive_seconds',0))
    if robust:
        seconds=max(metadata['actual_compute_seconds']+metadata.get('injected_compute_delay_seconds',0),1e-9)
        rate=units/seconds
        # Pair this assignment RPC with its own upload ingress. A short median resists
        # isolated stalled RPCs, while sustained changes still enter the finish model.
        transfer=metadata.get('adapter_download_seconds',0)+metadata.get('_receive_seconds',0)
        samples=(*before.get('transfer_samples',[]),transfer)[-5:]
        transfer=statistics.median(samples)
    fetched=metadata.get('data_files_fetched',0)
    fetch=metadata.get('data_transfer_seconds',0)/fetched if fetched else before.get('fetch_seconds_per_file',0)
    alpha=.5
    observed[worker]={rate_key:alpha*rate+(1-alpha)*before.get(rate_key,rate),
        'transfer_seconds':transfer if robust else alpha*transfer+(1-alpha)*before.get('transfer_seconds',transfer),
        'fetch_seconds_per_file':alpha*fetch+(1-alpha)*before.get('fetch_seconds_per_file',fetch),
        'cached_ids':sorted(set(before.get('cached_ids',[]))|set(metadata.get('cached_ids',[]))|set(current_ids))}
    if robust:
        observed[worker]['transfer_samples']=samples
