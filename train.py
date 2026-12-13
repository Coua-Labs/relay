"""Deterministic next-token sum-loss kernels, shared by workers and reference."""
from contextlib import nullcontext
import io
import os
import random
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from safetensors.torch import load, save


def deterministic(seed=315):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


class Fixture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(19, 12)
        self.base = torch.nn.Linear(12, 19, bias=False)
        self.a = torch.nn.Parameter(torch.randn(12, 4) * .1)
        self.b = torch.nn.Parameter(torch.randn(4, 19) * .1)
        self.embed.weight.requires_grad_(False)
        self.base.weight.requires_grad_(False)

    def forward(self, input_ids, attention_mask=None):
        x = self.embed(input_ids)
        return self.base(x) + x @ self.a @ self.b * 2


def build(config, model_path=None, device='cpu'):
    deterministic(config['seed'])
    if config['workload'] == 'fixture':
        model = Fixture()
    else:
        from transformers import AutoModelForCausalLM
        from peft import LoraConfig, get_peft_model
        model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, torch_dtype=torch.float32,
            attn_implementation='eager')
        model.config.use_cache = False
        model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8,
            lora_dropout=0, target_modules=['q_proj', 'v_proj'],
            bias='none', task_type='CAUSAL_LM'))
    dtype = torch.float64 if config['precision'] == 'fp64' else torch.float32
    model.to(device=device, dtype=dtype)
    model.eval()  # Autograd remains enabled; all stochastic modules disabled.
    return model


def params(model):
    return {k: v for k, v in model.named_parameters() if v.requires_grad}


def snapshot(model):
    return {k: v.detach().cpu().contiguous().clone() for k, v in params(model).items()}


def put(model, tensors):
    with torch.no_grad():
        for k, v in params(model).items():
            v.copy_(tensors[k])


def pack(tensors):
    return save({k: v.detach().cpu().contiguous() for k, v in tensors.items()})


def unpack(blob):
    return load(blob)


def count(rows):
    return sum(sum(x != -100 for x in r['labels'][1:]) for r in rows)


def gradients(model, rows, microbatch=1, *, precision='fp32', loss_scale=1):
    device = next(model.parameters()).device
    model.zero_grad(set_to_none=True)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()
    total = 0.0
    for offset in range(0, len(rows), microbatch):
        batch = rows[offset:offset + microbatch]
        width = max(len(r['tokens']) for r in batch)
        ids = torch.zeros((len(batch), width), dtype=torch.long, device=device)
        labels = torch.full_like(ids, -100)
        mask = torch.zeros_like(ids)
        for j, row in enumerate(batch):
            n = len(row['tokens'])
            ids[j, :n] = torch.tensor(row['tokens'], device=device)
            labels[j, :n] = torch.tensor(row['labels'], device=device)
            mask[j, :n] = 1
        autocast = (torch.autocast('cuda', dtype={'fp16': torch.float16, 'bf16': torch.bfloat16}[precision])
                    if precision != 'fp32' else nullcontext())
        with autocast:
            out = model(input_ids=ids, attention_mask=mask)
            logits = out if isinstance(out, torch.Tensor) else out.logits
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].contiguous().view(-1, logits.shape[-1]),
                labels[:, 1:].contiguous().view(-1), ignore_index=-100, reduction='sum')
        (loss if loss_scale == 1 else loss * loss_scale).backward()
        total += loss.item()
        marker = os.environ.get('PILOT_INTERRUPT_MARKER')
        if marker and offset == 0:
            from pathlib import Path
            Path(marker).write_text('first microbatch backward completed; no result submitted')
            while True:
                time.sleep(.1)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    gradients = {k: (v.grad.detach().cpu().clone() if v.grad is not None else torch.zeros_like(v, device='cpu'))
                 for k, v in params(model).items()}
    if loss_scale != 1:
        for gradient in gradients.values():
            gradient.div_(loss_scale)
    return gradients, count(rows), total, time.perf_counter() - start


def optimizer(parameters, config):
    if config['optimizer'] == 'sgd':
        return torch.optim.SGD(parameters, lr=config['lr'])
    return torch.optim.AdamW(parameters, lr=config['lr'], weight_decay=0, foreach=False)


def aggregate(parts):
    n = sum(x[1] for x in parts)
    if n <= 0:
        raise ValueError('empty global target batch')
    return {k: sum(x[0][k] for x in parts) / n for k in parts[0][0]}


def compare(expected, actual, atol, rtol):
    details = {}
    for k in expected:
        a, b = expected[k].double(), actual[k].double()
        delta = a - b
        details[k] = {'max_abs': delta.abs().max().item(),
            'relative_l2': (delta.norm() / a.norm().clamp_min(1e-300)).item(),
            'pass': bool(torch.allclose(a, b, atol=atol, rtol=rtol))}
    return {'atol': atol, 'rtol': rtol, 'pass': all(v['pass'] for v in details.values()),
        'max_abs': max(v['max_abs'] for v in details.values()),
        'max_relative_l2': max(v['relative_l2'] for v in details.values()), 'tensors': details}
