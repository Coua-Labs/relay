"""Matched host-only LoRA baseline; raw update records, no emulated speedup claim."""
import argparse
import json
from pathlib import Path
import statistics
import time

import torch
import train


def evaluate(model, rows):
    device = next(model.parameters()).device
    total = 0.0
    with torch.no_grad():
        for r in rows:
            ids = torch.tensor([r['tokens']], dtype=torch.long, device=device)
            labels = torch.tensor(r['labels'][1:], dtype=torch.long, device=device)
            out = model(input_ids=ids, attention_mask=torch.ones_like(ids))
            logits = out if isinstance(out, torch.Tensor) else out.logits
            total += torch.nn.functional.cross_entropy(logits[0, :-1], labels,
                reduction='sum', ignore_index=-100).item()
    return total / train.count(rows)


def run(cache, output, blocks, warmup, measured, workload, global_batch=8):
    root=Path(cache)
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    host=json.loads((root/'data/host.json').read_text())
    guest=json.loads((root/'data/guest.json').read_text())
    val=json.loads((root/'data/validation.json').read_text())
    config={'workload':workload,'precision':'fp32','seed':315,'optimizer':'adamw','lr':1e-4,
            'weight_decay':0,'microbatch':1,'global_batch':global_batch}
    summaries=[]
    for block in range(blocks):
        model=train.build(config,str(root/'model'),'cuda')
        initial=train.snapshot(model)
        initial_hash=__import__('hashlib').sha256(train.pack(initial)).hexdigest()
        authoritative={k:torch.nn.Parameter(v.clone()) for k,v in initial.items()}
        opt=train.optimizer(authoritative.values(),config)
        initial_val=evaluate(model,val)
        rows_out=[]
        fixed_start=time.perf_counter()
        with open(out/f'host-solo-block-{block}.jsonl','w',encoding='utf-8') as f:
            for step in range(warmup+measured):
                half=global_batch//2
                rows=[pool[(step*half+i)%len(pool)] for pool in (host,guest) for i in range(half)]
                torch.cuda.synchronize()
                start=time.perf_counter()
                t=time.perf_counter()
                train.put(model,{k:v.detach() for k,v in authoritative.items()})
                torch.cuda.synchronize()
                adapter_seconds=time.perf_counter()-t
                grads,n,loss,compute_seconds=train.gradients(model,rows,1)
                t=time.perf_counter()
                for k,p in authoritative.items():
                    p.grad=grads[k]/n
                opt.step()
                optimizer_seconds=time.perf_counter()-t
                elapsed=time.perf_counter()-start
                record={'block':block,'mode':'host-alone','step':step,'warmup':step<warmup,
                    'example_ids':[r['id'] for r in rows], 'valid_targets':n,
                    'step_seconds':elapsed,'compute_seconds_including_D2H':compute_seconds,
                    'adapter_H2D_seconds':adapter_seconds,'optimizer_cpu_seconds':optimizer_seconds,
                    'exposed_network_seconds':0,'peer_wait_seconds':0,'network_bytes':0,
                    'loss_sum':loss, 'gradient_bytes':len(train.pack(grads)),
                    'adapter_bytes':len(train.pack(initial))}
                rows_out.append(record);f.write(json.dumps(record)+'\n');f.flush()
        fixed_seconds=time.perf_counter()-fixed_start
        train.put(model,{k:v.detach() for k,v in authoritative.items()})
        final_val=evaluate(model,val)
        selected=rows_out[warmup:]
        times=[x['step_seconds'] for x in selected]
        summary={'block':block,'mode':'host-alone','topology':'one actual RTX 5060 Ti',
            'initial_adapter_sha256':initial_hash,'precision':'fp32','microbatch':1,
            'warmup_updates':warmup,'measured_updates':measured,'valid_targets_per_second':sum(x['valid_targets'] for x in selected)/sum(times),
            'median_step_seconds':statistics.median(times),'p95_step_seconds':float(__import__('numpy').percentile(times,95)),
            'median_compute_seconds':statistics.median(x['compute_seconds_including_D2H'] for x in selected),
            'median_adapter_H2D_seconds':statistics.median(x['adapter_H2D_seconds'] for x in selected),
            'median_optimizer_cpu_seconds':statistics.median(x['optimizer_cpu_seconds'] for x in selected),
            'fixed_work_35_updates_seconds':fixed_seconds,'measured_valid_targets':sum(x['valid_targets'] for x in selected),
            'global_batch':global_batch,'fixed_work_updates':warmup+measured,'fixed_work_seconds':fixed_seconds,
            'total_training_targets':sum(x['valid_targets'] for x in rows_out),
            'initial_validation_loss':initial_val,'final_validation_loss':final_val,
            'validation_targets':train.count(val),'peak_allocated_bytes':torch.cuda.max_memory_allocated()}
        summaries.append(summary)
        (out/'summary.json').write_text(json.dumps({'config':config,'blocks':summaries,
            'guest_alone':'pending actual guest','distributed':'pending actual guest',
            'cache_condition':'warm model/shards in persistent cache; GPU/model construction excluded from update timing',
            'fixed_work_note':'35 updates includes JSON metrics/serialization; validation and model setup excluded'},indent=2)+'\n')
        print(json.dumps(summary),flush=True)
        del model,opt,authoritative
        __import__('gc').collect();torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--blocks',type=int,default=3)
    p.add_argument('--warmup',type=int,default=5)
    p.add_argument('--measured',type=int,default=30)
    p.add_argument('--workload',default='qwen',choices=['fixture','qwen'])
    p.add_argument('--global-batch',type=int,choices=[8,32,64],default=8)
    a=p.parse_args();run(a.cache,a.output,a.blocks,a.warmup,a.measured,a.workload,a.global_batch)
