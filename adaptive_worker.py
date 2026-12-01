"""One current batch + one tentative batch. No authority to train comes from the cache."""
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import threading
import time
import urllib.request
import urllib.error

import train
from prepare import digest
from worker import request as base_request, result


def request(url,route,token,payload=None):
    while True:
        try:return base_request(url,route,token,payload)
        except (urllib.error.URLError,TimeoutError,ConnectionError) as e:
            if isinstance(e,urllib.error.HTTPError) and e.code in (401,403,409):raise
            time.sleep(.25)  # Replays the identical payload after a lost acknowledgement.


class Inputs:
    def __init__(self,url,token,cache,bundle=False):
        self.url=url.rstrip('/');self.token=token;self.cache=Path(cache)
        self.lock=threading.Lock();self.bytes=0;self.seconds=0.;self.fetched=0;self.verified=set();self.intervals=[]
        self.bundle=bundle
        self.requests=0

    def prepare(self,assignment):
        if self.bundle:
            self.prepare_bundle(assignment)
        rows=[]
        for f in assignment['inputs']:
            if not f['path'].startswith('examples/') or '..' in f['path']:
                raise ValueError('unsafe input path')
            path=self.cache/f['path'];path.parent.mkdir(parents=True,exist_ok=True)
            # The single lookahead future is joined before any current-batch preparation:
            # there is one in-flight fetch per object, no duplicate requests or unbounded queue.
            if not path.exists() or path.stat().st_size!=f['bytes'] or digest(path)!=f['sha256']:
                begin=time.perf_counter()
                req=urllib.request.Request(self.url+'/'+f['path'],headers={'Authorization':'Bearer '+self.token})
                with urllib.request.urlopen(req,timeout=120) as response:blob=response.read()
                if len(blob)!=f['bytes'] or __import__('hashlib').sha256(blob).hexdigest()!=f['sha256']:
                    raise ValueError('input hash mismatch')
                tmp=path.with_suffix('.tmp');tmp.write_bytes(blob);os.replace(tmp,path)
                with self.lock:
                    self.requests+=1
                    self.bytes+=len(blob);self.seconds+=time.perf_counter()-begin;self.fetched+=1
                    self.intervals.append((begin,time.perf_counter()))
                    self.intervals=self.intervals[-256:]
            row=json.loads(path.read_text())
            if row['id']!=f['id']:raise ValueError('input ID mismatch')
            rows.append(row)
            with self.lock:self.verified.add(row['id'])
        if [r['id'] for r in rows]!=assignment['examples']:raise ValueError('staged eligibility mismatch')
        return rows

    def prepare_bundle(self, assignment):
        from input_bundle import fetch

        items=assignment['inputs']
        paths=[]
        for item in items:
            if not item['path'].startswith('examples/') or '..' in item['path']:
                raise ValueError('unsafe input path')
            paths.append(self.cache/item['path'])
        if all(path.is_file() and path.stat().st_size==item['bytes'] and digest(path)==item['sha256']
               for path,item in zip(paths,items)):
            return
        begin=time.perf_counter()
        blobs,wire_bytes=fetch(self.url,self.token,assignment)
        for path,blob in zip(paths,blobs):
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix('.tmp')
            tmp.write_bytes(blob)
            os.replace(tmp,path)
        end=time.perf_counter()
        with self.lock:
            self.requests+=1
            self.bytes+=wire_bytes
            self.seconds+=end-begin
            self.fetched+=len(items)
            self.intervals.append((begin,end))
            self.intervals=self.intervals[-256:]

    def stats(self):
        with self.lock:return self.bytes,self.seconds,self.fetched,sorted(self.verified)


def run(url,cache,role,token,device,log,manifest,smoke_only=False,manifest_bytes=0):
    c=manifest['training'];cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    for f in manifest['files']:
        if digest(cache/f['path'])!=f['sha256']:raise ValueError('static file hash mismatch')
    model=train.build(c,str(cache/'model'),device)
    inputs=Inputs(url,token,cache,bundle=role!='host' and c.get('input_bundle',False))
    pool=ThreadPoolExecutor(max_workers=1)
    future=None;previous=None;previous_upload=0.;pending=None;previous_queue=0.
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
        return preview,inputs.prepare(preview)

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
                time.sleep(.01);continue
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
            rows=None;saved=None  # Release the previous batch before staging its successor.
            if future is not None:
                try:
                    saved=future.result()
                    if saved and saved[0]['examples']==a['examples'] and saved[0]['step']==a['step']:
                        staged=saved[1]
                    elif saved:invalidated=True
                except Exception:invalidated=True
                future=None
            rows=staged if staged is not None else inputs.prepare(a)
            saved=None  # A revised tentative plan may leave files cached, never an extra batch in memory.
            data_wait=time.perf_counter()-ready
            if c.get('prefetch') and not smoke_only:
                future=pool.submit(lookahead,a['step']+1)
            compute_started=time.perf_counter()
            if pending is None or pending['step']!=a['step']:
                payload=result(model,rows,a,1)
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
                    cached_ids=cached,actual_compute_seconds=actual_compute,injected_compute_delay_seconds=delay)
                payload['compute_service_wall_seconds']=time.perf_counter()-compute_started
                pending=payload
            if smoke_only:
                output={'pass':True,'gpu':train.torch.cuda.get_device_name() if device=='cuda' else None,
                    'precision':c['precision'],'microbatch':1,'valid_targets':payload['count'],
                    'trainable_parameters':sum(v.numel() for v in train.params(model).values()),'version':a['version']}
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
