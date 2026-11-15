"""Bounded integer split search; no optimizer or model logic lives here."""
import math


def global_rows(pools, step, batch):
    # Identical to the pilot's host-half then guest-half global membership.
    half = batch // 2
    return [pool[(step * half + i) % len(pool)] for pool in pools.values() for i in range(half)]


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


def choose(config, rows, observed, files, previous=None):
    workers=config['workers']; batch=len(rows)
    equal=tuple(batch//len(workers)+(i < batch%len(workers)) for i in range(len(workers)))
    old=tuple(previous.get(w, equal[i]) for i,w in enumerate(workers)) if previous else equal
    limit=max(1,math.ceil(batch/8))
    known=all(observed.get(w,{}).get('tokens_per_second',0)>0 for w in workers)
    search = compositions(batch,len(workers)) if config['policy']=='adaptive' and known else [equal]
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
            tokens=sum(sum(t != -100 for t in r['labels'][1:]) for r in assigned[w])
            cached=set(stats.get('cached_ids',[]))
            absent=[r for r in assigned[w] if r['id'] not in cached]
            missing[w]=sum(files[r['id']]['bytes'] for r in absent)
            # Include exposed transfer, measured fetch cost, and valid-target compute rate.
            predicted[w]=tokens/max(stats.get('tokens_per_second',1),1e-9)+stats.get('transfer_seconds',0)
            predicted[w]+=len(absent)*stats.get('fetch_seconds_per_file',0)
        score=(max(predicted.values()),sum(abs(a-b) for a,b in zip(counts,old)),counts)
        if counts==old:old_finish=max(predicted.values())
        if best is None or score < best[0]:
            best=(score,assigned,dict(zip(workers,counts)),predicted,missing)
    if best is None:
        raise ValueError('no feasible allocation respecting host-only examples and change bound')
    _,assigned,split,predicted,missing=best
    return {'assignments':{w:[r['id'] for r in assigned[w]] for w in workers},'split':split,
        'previous_split':dict(zip(workers,old)),'max_change_per_worker':limit,
        'predicted_finish_seconds':predicted,'predicted_missing_bytes':missing,
        'predicted_previous_max_seconds':old_finish,
        'observations':{w:{'tokens_per_second_ema':observed.get(w,{}).get('tokens_per_second'),
            'exposed_transfer_seconds_ema':observed.get(w,{}).get('transfer_seconds'),
            'fetch_seconds_per_file_ema':observed.get(w,{}).get('fetch_seconds_per_file'),
            'known_cached_examples':len(observed.get(w,{}).get('cached_ids',[]))} for w in workers},
        'reason':'equal policy' if config['policy']=='equal' else 'equal bootstrap: rates unknown' if not known else 'minimize slowest predicted finish with EMA rates, exposed transfers, cache misses, bounded changes and no single-step reversal across equal'}


def update(observed, worker, metadata, current_ids):
    before=observed.get(worker,{})
    seconds=max(metadata.get('compute_service_wall_seconds',metadata['compute_seconds']),1e-9)
    rate=metadata['count']/seconds
    transfer=metadata.get('adapter_download_seconds',0)+metadata.get('upload_previous_seconds',metadata.get('_receive_seconds',0))
    fetched=metadata.get('data_files_fetched',0)
    fetch=metadata.get('data_transfer_seconds',0)/fetched if fetched else before.get('fetch_seconds_per_file',0)
    alpha=.5
    observed[worker]={'tokens_per_second':alpha*rate+(1-alpha)*before.get('tokens_per_second',rate),
        'transfer_seconds':alpha*transfer+(1-alpha)*before.get('transfer_seconds',transfer),
        'fetch_seconds_per_file':alpha*fetch+(1-alpha)*before.get('fetch_seconds_per_file',fetch),
        'cached_ids':sorted(set(before.get('cached_ids',[]))|set(metadata.get('cached_ids',[]))|set(current_ids))}
