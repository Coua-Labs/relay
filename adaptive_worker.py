"""One current batch + one tentative batch. No authority to train comes from the cache."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
import urllib.error

import train
from prepare import digest
from worker import request as base_request, result
from input_bundle import fetch, get, validate


def request(url, route, token, payload=None):
    for attempt in range(5):
        try:
            return base_request(url, route, token, payload)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            rejected = (isinstance(error, urllib.error.HTTPError)
                        and 400 <= error.code < 500 and error.code not in (408, 429))
            if rejected or attempt == 4:
                raise
            # Replays the identical payload after a lost acknowledgement.
            time.sleep(.25 * 2**attempt)


def next_wait_delay(delay):
    return min(.125, delay * 1.5)


class Inputs:
    def __init__(self,url,token,cache,bundle=False,subset=False):
        self.url=url.rstrip('/');self.token=token;self.cache=Path(cache)
        self.lock=threading.Lock();self.bytes=0;self.seconds=0.;self.fetched=0;self.verified=set();self.intervals=[]
        self.bundle=bundle
        self.subset=subset
        self.requests=0
        self.last_delivery={}

    def prepare(self,assignment):
        items=assignment['inputs']
        if [item['id'] for item in items]!=assignment['examples']:
            raise ValueError('input order does not match assignment')
        paths=[];rows=[None]*len(items);missing=[]
        for i,item in enumerate(items):
            if not re.fullmatch(r'examples/[a-f0-9]{64}\.json',item['path']):
                raise ValueError('unsafe input path')
            path=self.cache/item['path']
            paths.append(path)
            if path.is_file() and path.stat().st_size==item['bytes']:
                try:
                    rows[i]=validate(item,path.read_bytes())
                except ValueError:
                    pass
            if rows[i] is None:missing.append(i)
        begin=time.perf_counter()
        requests=0;wire_bytes=0;received=[]
        if missing and self.bundle:
            partial = missing if self.subset and len(missing) < len(items) else None
            blobs,wire_bytes=fetch(self.url,self.token,assignment,partial)
            received=blobs if partial is not None else [blobs[i] for i in missing]
            requests=1
        elif missing:
            received=[get(self.url,self.token,items[i]['path'],items[i]['bytes']) for i in missing]
            requests=len(received);wire_bytes=sum(map(len,received))
        for i,blob in zip(missing,received):
            rows[i]=validate(items[i],blob)
        for i,blob in zip(missing,received):
            path=paths[i];path.parent.mkdir(parents=True,exist_ok=True)
            temp=path.with_suffix('.tmp');temp.write_bytes(blob);os.replace(temp,path)
        end=time.perf_counter()
        mode = ('bundle' if self.bundle else 'individual') if requests else 'cache'
        self.last_delivery={'mode':mode,'requests':requests,'bytes':wire_bytes,'cached_examples':len(items)-len(missing)}
        with self.lock:
            self.verified.update(row['id'] for row in rows)
            if requests:
                self.requests+=requests;self.bytes+=wire_bytes;self.seconds+=end-begin;self.fetched+=len(missing)
                self.intervals.append((begin,end));self.intervals=self.intervals[-256:]
        return rows

    def stats(self):
        with self.lock:return self.bytes,self.seconds,self.fetched,sorted(self.verified)


def run(url,cache,role,token,device,log,manifest,smoke_only=False,manifest_bytes=0):
    c=manifest['training'];cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    for f in manifest['files']:
        if digest(cache/f['path'])!=f['sha256']:raise ValueError('static file hash mismatch')
    profile=train.workload_profile(c)
    model=profile.build(c,str(cache/'model'),device)
    microbatch = c.get('worker_microbatches', {}).get(role, c['microbatch'])
    supervised = c.get('workload_contract') == 'torch-supervised-v1'
    if c.get('lora_dropout') or supervised and profile.randomized:
        microbatch = 1
    if smoke_only and c.get('release_smoke'):
        # CUDA readiness neither spends a job assignment nor primes its measured input cache.
        rows = [profile.smoke_row()]
        measured = c.get('workload_contract') == 'causal-lora-v2' or supervised
        smoke_batch = 1 if c.get('worker_optimization') else microbatch
        if measured:
            if device == 'cuda':
                train.torch.cuda.reset_peak_memory_stats()
            rows = [profile.calibration_row(c.get('tuning_window', 0))] * smoke_batch
        gradients,count,_,_=profile.gradients(model,rows,smoke_batch)
        if count != profile.gradient_weight(rows) or count <= 0 or not all(train.torch.isfinite(value).all() for value in gradients.values()):
            raise ValueError('nonfinite CUDA smoke gradient')
        ready = {'pass':True,'gpu':train.torch.cuda.get_device_name() if device=='cuda' else None,
                 profile.weight_metric:count,'data_transfer_bytes':0,'input_requests':0}
        if measured and device == 'cuda':
            ready['required_vram_bytes'] = train.torch.cuda.max_memory_reserved()
        return ready
    legacy_host = role == 'host' and c.get('workload_contract') in (None, 'causal-lora-v1')
    inputs=Inputs(url,token,cache,bundle=not legacy_host and c.get('input_bundle',False),
                  subset=c.get('bundle_subset',False))
    pool=ThreadPoolExecutor(max_workers=1)
    future=None;previous=None;previous_upload=0.;pending=None;previous_queue=0.
    tuning = None
    wait_delay = .01
    counters={'adapter_bytes':0,'gradient_bytes':0,'control_body_bytes':manifest_bytes,'upload_body_bytes':0,'download_body_bytes':manifest_bytes}
    traffic_lock=threading.Lock()

    def finish(wait,next_adapter_seconds=0,coordinator_wait=0):
        nonlocal previous
        if previous is None:return
        previous['peer_wait_seconds']=max(0.,wait)
        previous['coordinator_wait_seconds']=coordinator_wait
        b,seconds,_,_=inputs.stats();before=previous.pop('_input_before')
        previous['data_transfer_bytes']=b-before[0];previous['data_transfer_seconds']=seconds-before[1]
        first,last=previous.pop('_compute_interval')
        previous['prefetch_overlap_seconds']=sum(max(0,min(last,y)-max(first,x)) for x,y in inputs.intervals)
        previous['client_step_seconds']=time.perf_counter()-previous.pop('_start')-next_adapter_seconds
        with open(log,'a',encoding='utf-8') as f:f.write(json.dumps(previous)+'\n')
        fields=['step','worker','adapter_download_seconds','gradient_upload_seconds','upload_rpc_seconds','coordinator_service_inside_rpc_seconds','coordinator_wait_seconds','data_ready_wait_seconds','peer_wait_seconds','compute_seconds','data_transfer_bytes','data_transfer_seconds','prefetch_overlap_seconds','client_step_seconds']
        _,up,down=request(url,'/telemetry',token,{k:previous[k] for k in fields})
        with traffic_lock:
            counters['control_body_bytes']+=up+down
            counters['upload_body_bytes']+=up;counters['download_body_bytes']+=down
        previous=None

    def lookahead(expected):
        preview,up,down=request(url,'/next',token)
        with traffic_lock:
            counters['control_body_bytes']+=up+down
            counters['upload_body_bytes']+=up;counters['download_body_bytes']+=down
        if preview.get('done') or preview['step']!=expected:return None
        rows=inputs.prepare(preview)
        delivery=inputs.last_delivery
        if c.get('release_smoke'):
            try:
                base_request(url,'/client',token,{'phase':'running','prefetch_step':expected+1,'prefetch_inputs':delivery})
            except (OSError,ValueError):
                pass  # Observability never grants authority to use tentative inputs.
        return preview,rows,delivery

    try:
        while True:
            t=time.perf_counter();a,_,body=request(url,'/assignment',token);assignment_rpc=time.perf_counter()-t
            queue=a.get('_coordinator_queue_seconds',0.);service=a.get('_coordinator_service_seconds',0.)
            download=max(0.,assignment_rpc-queue-service)
            if previous is not None:previous_queue+=queue
            with traffic_lock:
                counters['download_body_bytes']+=body
                counters['control_body_bytes']+=body-len(a.get('adapter',''))
            if a.get('waiting'):
                time.sleep(wait_delay)
                if c.get("worker_program"):
                    wait_delay = next_wait_delay(wait_delay)
                continue
            wait_delay = .01
            if previous is not None:
                exclusion=0. if a.get('done') else max(0.,assignment_rpc-queue)
                finish(time.perf_counter()-previous['_posted']-exclusion-previous_queue,exclusion,previous_queue)
                previous_queue=0.
            if a.get('done'):
                if smoke_only:raise ValueError('job complete; request a fresh or extended job')
                break
            if a.get('provisional') or a['version']!=a['step']:
                raise ValueError('cannot train a tentative or wrong-version assignment')
            started=t+queue;before=inputs.stats();ready=time.perf_counter();staged=None;invalidated=False
            delivery=None;discarded=None
            rows=None;saved=None  # Release the previous batch before staging its successor.
            if future is not None:
                try:
                    saved=future.result()
                    if saved and saved[0]['inputs']==a['inputs'] and saved[0]['step']==a['step']:
                        staged=saved[1]
                        delivery=saved[2]
                    elif saved:
                        invalidated=True
                        discarded=saved[2]
                except Exception:invalidated=True
                future=None
            rows=staged if staged is not None else inputs.prepare(a)
            if delivery is None:delivery=inputs.last_delivery
            saved=None  # A revised tentative plan may leave files cached, never an extra batch in memory.
            data_wait=time.perf_counter()-ready
            if c.get('prefetch') and not smoke_only:
                future=pool.submit(lookahead,a['step']+1)
            compute_started=time.perf_counter()
            if pending is None or pending['step']!=a['step']:
                if tuning is None and c.get("worker_optimization") and not smoke_only:
                    from worker_tuning import Tuning
                    initial = base64.b64decode(a["adapter"], validate=True)
                    if hashlib.sha256(initial).hexdigest() != a["adapter_sha256"]:
                        raise ValueError("calibration adapter digest does not match the committed plan")
                    profile.restore(model, profile.decode(initial))
                    limit = c.get('worker_microbatches', {}).get(role,
                                microbatch if microbatch > 1 else min(16, c['global_batch']))
                    settings = dict(c, active_microbatch=microbatch, active_microbatch_limit=limit)
                    tuning = Tuning(model, rows, settings, cache, workload=profile)
                payload = result(model, rows, a, microbatch, tuning=tuning, profile=profile)
                delay=float(os.environ.get('PILOT_DELAY_PER_TARGET','0'))*payload['count']
                # Explicit injected service slowdown, not a measurement of a second GPU.
                begin=int(os.environ.get('PILOT_SLOW_BEGIN','-1'));end=int(os.environ.get('PILOT_SLOW_END','-1'))
                if begin<=a['step']<end:
                    delay*=float(os.environ.get('PILOT_SLOW_MULTIPLIER','1'))
                if delay:time.sleep(delay)
                actual_compute=payload['compute_seconds'];payload['compute_seconds']+=delay
                b,seconds,fetched,cached=inputs.stats()
                payload.update(examples=a['examples'],plan_id=a['plan_id'],adapter_download_seconds=download,
                    adapter_request_seconds=assignment_rpc,adapter_prepare_seconds=service,
                    upload_previous_seconds=previous_upload,data_ready_wait_seconds=data_wait,
                    data_transfer_bytes=b-before[0],data_transfer_seconds=seconds-before[1],data_files_fetched=fetched-before[2],
                    cached_ids=cached,actual_compute_seconds=actual_compute,injected_compute_delay_seconds=delay,
                    input_delivery=delivery, discarded_prefetch=discarded)
                payload['compute_service_wall_seconds']=time.perf_counter()-compute_started
                if device == 'cuda' and not tuning:
                    payload.update(worker_microbatch=microbatch, worker_precision='fp32',
                                   peak_reserved_vram_bytes=train.torch.cuda.max_memory_reserved())
                pending=payload
            if smoke_only:
                output={'pass':True,'gpu':train.torch.cuda.get_device_name() if device=='cuda' else None,
                    'precision':c['precision'],'microbatch':microbatch,profile.weight_metric:payload['count'],
                    'trainable_parameters':sum(v.numel() for v in profile.parameters(model).values()),'version':a['version']}
                output.update(data_transfer_bytes=inputs.bytes,data_transfer_seconds=inputs.seconds,data_files_fetched=inputs.fetched)
                print(json.dumps(output),flush=True);return output
            upload_start=time.perf_counter();reply,up,down=request(url,'/result',token,pending);rpc=time.perf_counter()-upload_start
            exposed=max(0.,rpc-reply['coordinator_service_seconds']);previous_upload=exposed
            with traffic_lock:
                counters['adapter_bytes']+=len(base64.b64decode(a['adapter']))
                counters['gradient_bytes']+=len(base64.b64decode(pending['gradients']))
                counters['upload_body_bytes']+=up;counters['download_body_bytes']+=down
                counters['control_body_bytes']+=up-len(pending['gradients'])+down
            b,seconds,_,_=inputs.stats()
            previous={k:v for k,v in pending.items() if k not in ('gradients','cached_ids')}
            previous.update(worker=role,gradient_upload_seconds=exposed,upload_rpc_seconds=rpc,
                coordinator_service_inside_rpc_seconds=reply['coordinator_service_seconds'],
                data_transfer_bytes=b-before[0],data_transfer_seconds=seconds-before[1],
                prefetch_overlap_seconds=max(0.,seconds-before[1]-data_wait),
                prefetch_plan_invalidated=invalidated,max_staged_examples=2*c['global_batch'],
                adapter_body_bytes=body,gradient_upload_body_bytes=up,result_control_body_bytes=down,
                traffic=dict(counters),_start=started,_posted=time.perf_counter(),_input_before=before,
                _compute_interval=(compute_started,upload_start))
            pending=None
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
    print(json.dumps({'worker':role,'done':True,'traffic':counters,'input_bytes':inputs.bytes,
                      'input_requests':inputs.requests}),flush=True)
