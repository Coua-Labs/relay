"""P0 CUDA smoke and P1 numeric reference; all output includes per-tensor errors."""
import argparse
import json
from pathlib import Path
import platform

import train
import torch


def config(workload, precision):
    return {'workload': workload, 'precision': precision, 'seed': 315, 'optimizer': 'sgd', 'lr': .01}


def smoke(cache, workload, precision, role='guest'):
    c = config(workload, precision)
    rows = json.loads((Path(cache) / f'data/{role}.json').read_text())[:1]
    model = train.build(c, str(Path(cache) / 'model'), 'cuda')
    gradients, count, loss, seconds = train.gradients(model, rows, 1)
    assert all(torch.isfinite(v).all() for v in gradients.values())
    return {'pass': True, 'os': platform.platform(), 'torch': torch.__version__,
        'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(),
        'vram_bytes': torch.cuda.get_device_properties(0).total_memory,
        'workload': workload, 'precision': precision, 'microbatch': 1,
        'targets': count, 'loss_sum': loss, 'forward_backward_seconds': seconds,
        'trainable_parameters': sum(v.numel() for v in gradients.values()),
        'gradient_safetensors_bytes': len(train.pack(gradients)),
        'adapter_safetensors_bytes': len(train.pack(train.snapshot(model))),
        'peak_allocated_bytes': torch.cuda.max_memory_allocated()}


def parity(cache, workload, precision, device, reference_microbatch=8, truncate_to=None):
    root = Path(cache)
    c = config(workload, precision)
    host = json.loads((root / 'data/host.json').read_text())[:4]
    guest = json.loads((root / 'data/guest.json').read_text())[:4]
    if truncate_to:
        for r in host+guest:
            r['tokens'] = r['tokens'][:truncate_to]
            r['labels'] = r['labels'][:truncate_to]
    # Real-model P1 also tests unequal target counts without changing input membership.
    if workload == 'qwen':
        for r in guest:
            r['labels'] = list(r['labels'])
            r['labels'][2::3] = [-100] * len(r['labels'][2::3])
    m = train.build(c, str(root / 'model'), device)
    initial = train.snapshot(m)
    refsum, n, _, _ = train.gradients(m, host+guest, reference_microbatch)
    ref = {k: v / n for k, v in refsum.items()}
    left = train.gradients(m, host, 1)
    right = train.gradients(m, guest, 1)
    assert left[1] != right[1], (left[1], right[1])
    split = train.aggregate([left, right])
    atol, rtol = (1e-10, 1e-8) if precision == 'fp64' else (1e-5, 1e-4)
    gradients = train.compare(ref, split, atol, rtol)
    # Use actual SGD updates from identical initial states; compare deltas separately.
    def delta(g):
        p = {k: torch.nn.Parameter(v.clone()) for k, v in initial.items()}
        opt = train.optimizer(p.values(), c)
        for k in p:
            p[k].grad = g[k]
        opt.step()
        return {k: v.detach()-initial[k] for k,v in p.items()}
    deltas = train.compare(delta(ref), delta(split), atol, rtol)
    result = {'pass': gradients['pass'] and deltas['pass'], 'workload': workload,
        'precision': precision, 'device': device, 'examples_host': [r['id'] for r in host],
        'examples_guest': [r['id'] for r in guest], 'valid_targets': [left[1], right[1]],
        'reference_microbatch': reference_microbatch, 'split_microbatch': 1, 'gradients': gradients, 'parameter_deltas': deltas}
    result['diagnostic_truncate_to'] = truncate_to
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['smoke', 'parity'])
    p.add_argument('--cache', required=True)
    p.add_argument('--workload', choices=['fixture', 'qwen'], default='fixture')
    p.add_argument('--precision', choices=['fp32', 'fp64'], default='fp32')
    p.add_argument('--device', default='cuda')
    p.add_argument('--role', default='guest', choices=['host', 'guest'])
    p.add_argument('--reference-microbatch', type=int, default=8)
    p.add_argument('--truncate-to', type=int)
    p.add_argument('--output')
    a = p.parse_args()
    result = smoke(a.cache, a.workload, a.precision, a.role) if a.command == 'smoke' else parity(a.cache, a.workload, a.precision, a.device, a.reference_microbatch, a.truncate_to)
    if a.output:
        Path(a.output).write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))
    if not result['pass']:
        raise SystemExit(1)
