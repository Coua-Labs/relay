"""Deterministic next-token sum-loss kernels, shared by workers and reference."""
from contextlib import nullcontext
import os
import hashlib
import json
import random
from pathlib import Path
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


def causal_batch(batch, device):
    width = max(len(r['tokens']) for r in batch)
    ids = torch.zeros((len(batch), width), dtype=torch.long, device=device)
    labels = torch.full_like(ids, -100)
    mask = torch.zeros_like(ids)
    for j, row in enumerate(batch):
        n = len(row['tokens'])
        ids[j, :n] = torch.tensor(row['tokens'], device=device)
        labels[j, :n] = torch.tensor(row['labels'], device=device)
        mask[j, :n] = 1
    return ids, mask, labels


def causal_loss(model, batch):
    ids, mask, labels = batch
    out = model(input_ids=ids, attention_mask=mask)
    logits = out if isinstance(out, torch.Tensor) else out.logits
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].contiguous().view(-1, logits.shape[-1]),
        labels[:, 1:].contiguous().view(-1), ignore_index=-100, reduction='sum')
    return loss


def gradients(model, rows, microbatch=1, *, precision='fp32', loss_scale=1, profile=None):
    profile = profile or CAUSAL_V1
    device = next(model.parameters()).device
    model.zero_grad(set_to_none=True)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()
    total = 0.0
    for offset in range(0, len(rows), microbatch):
        batch = rows[offset:offset + microbatch]
        inputs = profile.batch(batch, device)
        autocast = (torch.autocast('cuda', dtype={'fp16': torch.float16, 'bf16': torch.bfloat16}[precision])
                    if precision != 'fp32' else nullcontext())
        with autocast:
            loss = profile.loss(model, inputs)
        (loss if loss_scale == 1 else loss * loss_scale).backward()
        total += loss.item()
        marker = os.environ.get('PILOT_INTERRUPT_MARKER')
        if marker and offset == 0:
            Path(marker).write_text('first microbatch backward completed; no result submitted')
            while True:
                time.sleep(.1)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    gradients = {k: (v.grad.detach().cpu().clone() if v.grad is not None else torch.zeros_like(v, device='cpu'))
                 for k, v in profile.parameters(model).items()}
    if loss_scale != 1:
        for gradient in gradients.values():
            gradient.div_(loss_scale)
    return gradients, profile.gradient_weight(rows), total, time.perf_counter() - start


def optimizer(parameters, config):
    if config['optimizer'] == 'sgd':
        return torch.optim.SGD(parameters, lr=config['lr'])
    return torch.optim.AdamW(parameters, lr=config['lr'], weight_decay=0, foreach=False)


def aggregate(parts):
    n = sum(x[1] for x in parts)
    if n <= 0:
        raise ValueError('empty global gradient weight')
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


class Workload:
    """Trusted runtime-side workload contract. Register implementations by stable identifier."""

    parameters = staticmethod(params)
    encode = staticmethod(pack)
    decode = staticmethod(unpack)
    reduce = staticmethod(aggregate)
    optimizer = staticmethod(optimizer)
    work_unit = "examples"
    weight_metric = "gradient_weight"

    @staticmethod
    def prepare_pools(artifacts):
        pools = {role: json.loads((artifacts / f"data/{role}.json").read_bytes())
                 for role in ("host", "guest")}
        validation = json.loads((artifacts / "data/validation.json").read_bytes())
        ids = [{row["id"] for row in pool} for pool in pools.values()]
        if (ids[0] & ids[1] or (ids[0] | ids[1]) & {row["id"] for row in validation}
                or any(len(pool) < 4 or len(pool) != len(keys)
                       for pool, keys in zip(pools.values(), ids))):
            raise ValueError("Training pools must be distinct, unique, and disjoint from validation.")
        return pools

    @staticmethod
    def global_batch(pools, step, size):
        half = size // 2
        return [pool[(step * half + i) % len(pool)] for pool in pools.values() for i in range(half)]

    @staticmethod
    def work(rows):
        return len(rows)

    @staticmethod
    def scheduler(optimizer, config):
        return None

    @staticmethod
    def before_optimizer(parameters):
        return None

    def snapshot(self, model):
        return {name: value.detach().cpu().contiguous().clone()
                for name, value in self.parameters(model).items()}

    def restore(self, model, tensors):
        parameters = self.parameters(model)
        if parameters.keys() != tensors.keys() or any(
                value.shape != tensors[name].shape or value.dtype != tensors[name].dtype
                for name, value in parameters.items()):
            raise ValueError("Assigned tensors differ from the local model parameter schema.")
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(tensors[name])

    def gradients(self, model, rows, microbatch, **options):
        return gradients(model, rows, microbatch, profile=self, **options)


class CausalV1(Workload):
    build = staticmethod(build)
    batch = staticmethod(causal_batch)
    loss = staticmethod(causal_loss)
    gradient_weight = staticmethod(count)
    work = staticmethod(count)
    weight_metric = "valid_targets"
    work_unit = "tokens"

    @staticmethod
    def input_size(row):
        return len(row["tokens"])

    @staticmethod
    def calibration_key(model):
        return model.config.model_type

    @staticmethod
    def calibration_row(width):
        tokens = [1] * width
        return {"tokens": tokens, "labels": tokens}

    @staticmethod
    def smoke_row():
        tokens = list(range(1, 9))
        return {"tokens": tokens, "labels": tokens}

    def submitted_initial(self, model, artifacts, submitted):
        frozen = hashlib.sha256()
        for name, parameter in sorted(model.named_parameters()):
            if not parameter.requires_grad:
                tensor = parameter.detach().cpu().contiguous()
                frozen.update(json.dumps([name, list(tensor.shape), str(tensor.dtype)],
                                         separators=(",", ":")).encode())
                frozen.update(memoryview(tensor.numpy()).cast('B'))
        if frozen.hexdigest() != submitted['frozen_sha256']:
            raise ValueError('Frozen trainer weights differ from the selected pinned model revision.')
        initial = (artifacts / 'initial.safetensors').read_bytes()
        adapter = self.decode(initial)
        expected = self.parameters(model)
        if adapter.keys() != expected.keys() or any(v.shape != expected[k].shape or
                v.dtype != expected[k].dtype or not torch.isfinite(v).all() for k, v in adapter.items()):
            raise ValueError('Submitted trainable parameter names, shapes, or dtypes differ from the pinned LoRA recipe.')
        return adapter, initial

    def evaluate(self, model, project):
        validation = json.loads((project / "data/validation.json").read_bytes())
        rows = validation or json.loads((project / "data/host.json").read_bytes())[:1]
        count = self.gradient_weight(rows)
        with torch.no_grad():
            loss_sum = 0
            for row in rows:
                tokens = torch.tensor([row["tokens"]])
                valid = self.gradient_weight([row])
                loss_sum += model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                  labels=torch.tensor([row["labels"]])).loss.item() * valid
        evaluation = dict(loss=loss_sum / count, valid_targets=count,
                          description="held-out rows, FP32 CPU" if validation else "first submitted training row, FP32 CPU")
        if validation:
            evaluation["examples"] = rows
        else:
            evaluation["example"] = rows[0]
        return evaluation

    @staticmethod
    def export_artifact(target, source, tensors, model=None):
        from safetensors.torch import save_file

        config = dict(base_model_name_or_path=source["model"], revision=source["model_revision"],
                      peft_type="LORA", task_type="CAUSAL_LM",
                      r=4, lora_alpha=8, lora_dropout=0, target_modules=["q_proj", "v_proj"], bias="none",
                      inference_mode=True)
        (target / "adapter_config.json").write_text(
            json.dumps(config, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
        save_file({key.replace(".default.weight", ".weight"): value
                   for key, value in tensors.items()}, str(target / "adapter_model.safetensors"),
                  metadata={"format": "pt"})


def hf_lora(config, model_path, device="cpu"):
    from model_profiles import build_generic_lora

    deterministic(config["seed"])
    return build_generic_lora(config, model_path, device)


class GenericCausal(CausalV1):
    build = staticmethod(hf_lora)

    @staticmethod
    def work(rows):
        return sum(len(row["tokens"]) for row in rows)

    @staticmethod
    def prepare_pools(artifacts):
        rows = json.loads((artifacts / "data/host.json").read_bytes())
        validation = json.loads((artifacts / "data/validation.json").read_bytes())
        train_ids = {row["id"] for row in rows}
        if not rows or len(train_ids) != len(rows) or train_ids & {row["id"] for row in validation}:
            raise ValueError("Generic training rows must be unique and disjoint from validation rows.")
        return {"host": rows}

    @staticmethod
    def global_batch(pools, step, size):
        rows = pools["host"]
        offset = (step * size) % len(rows)
        return rows[offset:offset + size]

    def gradients(self, model, rows, microbatch, **options):
        if model.se315_lora_dropout:
            # Per-example RNG keeps a retry and a repartition on the same device mathematically equivalent.
            microbatch = 1
        return super().gradients(model, rows, microbatch, **options)

    @staticmethod
    def batch(rows, device):
        return causal_batch(rows, device), rows[0].get("id", "calibration")

    def loss(self, model, batch):
        inputs, row_identity = batch
        if not model.se315_lora_dropout:
            return causal_loss(model, inputs)
        ids, _, _ = inputs
        cuda_devices = [ids.device.index] if ids.is_cuda else []
        row_seed = int.from_bytes(hashlib.sha256(row_identity.encode()).digest()[:4], "big")
        with torch.random.fork_rng(devices=cuda_devices):
            torch.random.default_generator.manual_seed(model.se315_seed + row_seed)
            if ids.is_cuda:
                torch.cuda.manual_seed(model.se315_seed + row_seed)
            return causal_loss(model, inputs)

    @staticmethod
    def scheduler(optimizer, config):
        if config["lr_schedule"] == "constant" and not config["warmup_steps"]:
            return None
        from transformers import get_scheduler
        schedule = "constant_with_warmup" if config["lr_schedule"] == "constant" else config["lr_schedule"]
        return get_scheduler(schedule, optimizer=optimizer, num_warmup_steps=config["warmup_steps"],
                             num_training_steps=config["max_steps"])

    def evaluate(self, model, project):
        model.eval()
        return super().evaluate(model, project)

    def export_artifact(self, target, source, tensors, model=None):
        from safetensors.torch import save_file

        model.save_pretrained(target, safe_serialization=True, save_embedding_layers=False)
        path = target / "adapter_config.json"
        config = json.loads(path.read_bytes())
        config.update(base_model_name_or_path=source["model"], revision=source["model_revision"])
        path.write_text(json.dumps(config, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        if config["bias"] == "lora_only":
            # Some PEFT versions omit the base-layer biases from this export mode.
            weights = target / "adapter_model.safetensors"
            exported = self.decode(weights.read_bytes())
            missing = {key: value for key, value in tensors.items()
                       if key.endswith(".base_layer.bias") and key not in exported}
            if missing:
                save_file(dict(exported, **missing), str(weights), metadata={"format": "pt"})


CAUSAL_V1 = CausalV1()
WORKLOADS = {"causal-lora-v1": CAUSAL_V1, "causal-lora-v2": GenericCausal()}
WORKLOAD_CONTRACTS = (*WORKLOADS, "torch-supervised-v1")


def workload_profile(config):
    identifier = config.get("workload_contract", "causal-lora-v1")
    if identifier == "torch-supervised-v1":
        from pytorch_workload import Supervised

        return Supervised(config)
    try:
        return WORKLOADS[identifier]
    except KeyError:
        raise ValueError(f"Unsupported workload contract: {identifier}") from None
