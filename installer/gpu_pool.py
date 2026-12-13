"""Submit a supported Hugging Face trainer to the installed local SE-315 app."""
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler

MODEL = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
MODEL_SHA = "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342"
CONFIG_SHA = "479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b"


SUPPORTED_BATCHES = (8, 32, 64, 128, 256, 512, 1024, 2048, 8192)
MAX_ROWS = 65_536
MAX_SUBMISSION = 32 * 1024**2


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def frozen_digest(model):
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        if not parameter.requires_grad:
            tensor = parameter.detach().cpu().contiguous()
            digest.update(canonical([name, list(tensor.shape), str(tensor.dtype)]))
            digest.update(memoryview(tensor.numpy()).cast("B"))
    return digest.hexdigest()


def collect(trainer):
    import torch
    import transformers
    from peft import PeftModelForCausalLM
    from safetensors.torch import save
    from transformers import Qwen2ForCausalLM, Trainer, default_data_collator

    def require(ok, field, recipe):
        if not ok:
            raise ValueError(f"Unsupported {field}. Use {recipe}.")

    require(transformers.__version__ == "5.2.0", "transformers version", "transformers 5.2.0")
    require(type(trainer) is Trainer, "trainer class or custom loss", "the stock transformers.Trainer")
    require(trainer.compute_loss_func is None and "compute_loss" not in vars(trainer), "compute_loss_func",
            "the stock causal-LM loss")
    for key in ("get_train_dataloader", "_get_train_sampler", "training_step", "get_batch_samples",
                "create_optimizer", "create_scheduler"):
        require(key not in vars(trainer), key, "the stock Trainer method")
    require(trainer.model_init is None, "model_init", "an already constructed PEFT model")
    require(trainer.optimizer is None and trainer.lr_scheduler is None and
            getattr(trainer, "optimizer_cls_and_kwargs", None) is None,
            "custom optimizer or scheduler", "the TrainingArguments settings below")
    require(trainer.data_collator is default_data_collator, "data_collator", "default_data_collator with pretokenized labels")
    require(all(cb.__class__.__module__ in ("transformers.trainer_callback",) for cb in trainer.callback_handler.callbacks),
            "custom callbacks or reporting", "the stock Trainer callbacks and report_to='none'")
    args = trainer.args
    required = dict(per_device_train_batch_size=1, train_sampling_strategy="sequential",
                    weight_decay=0, adam_beta1=.9, adam_beta2=.999, adam_epsilon=1e-8,
                    max_grad_norm=0, label_smoothing_factor=0, warmup_steps=0,
                    fp16=False, bf16=False, gradient_checkpointing=False,
                    eval_strategy="no", save_strategy="no", torch_compile=False,
                    average_tokens_across_devices=True, dataloader_num_workers=0)
    for key, value in required.items():
        require(getattr(args, key) == value, key, repr(value))
    for key in ("tf32", "deepspeed", "fsdp", "optim_args", "lr_scheduler_kwargs", "ignore_data_skip",
                "load_best_model_at_end", "neftune_noise_alpha", "warmup_ratio"):
        require(not getattr(args, key, None), key, "its inactive setting")
    require(args.world_size == 1 and args.n_gpu <= 1, "local distributed Trainer", "one Python process and up to one visible GPU")
    require(args.optim == "adamw_torch", "optim", "'adamw_torch'")
    require(args.lr_scheduler_type == "constant", "lr_scheduler_type", "'constant'")
    require(math.isfinite(args.learning_rate) and 0 < args.learning_rate <= .01, "learning_rate", "a value in (0, 0.01]")
    steps, batch = args.max_steps, args.gradient_accumulation_steps
    require(type(steps) is int and steps > 0, "max_steps", "an explicit positive update count")
    require(batch in SUPPORTED_BATCHES, "gradient_accumulation_steps", str(SUPPORTED_BATCHES))
    require(steps * batch <= MAX_ROWS, "max_steps × gradient_accumulation_steps", f"at most {MAX_ROWS} rows per submission")

    model = trainer.model
    require(type(model) is PeftModelForCausalLM and type(model.get_base_model()) is Qwen2ForCausalLM,
            "model", f"{MODEL} wrapped by PEFT for causal LM")
    require(set(model.peft_config) == {"default"} and model.active_adapters == ["default"],
            "active adapters", "one adapter named default")
    lora = model.peft_config["default"]
    require(lora.peft_type == "LORA" and lora.task_type == "CAUSAL_LM" and not lora.inference_mode,
            "peft_type or task_type", "trainable causal-LM LoRA")
    for key, expected in dict(r=4, lora_alpha=8, lora_dropout=0, target_modules={"q_proj", "v_proj"},
                              bias="none", fan_in_fan_out=False, use_rslora=False, use_dora=False,
                              lora_bias=False).items():
        require(getattr(lora, key, None) == expected, "LoRA " + key, repr(expected))
    for key in ("rank_pattern", "alpha_pattern", "modules_to_save", "layers_to_transform", "layers_pattern",
                "trainable_token_indices", "target_parameters", "layer_replication", "alora_invocation_tokens"):
        require(not getattr(lora, key, None), "LoRA " + key, "its inactive setting")
    config = model.config
    require(all("forward" not in vars(m) for m in (model, model.get_base_model())),
            "custom model forward", "the stock PEFT and Qwen forward methods")
    revision_ok = getattr(config, "_commit_hash", None) == REVISION
    if not revision_ok:
        local = Path(config._name_or_path)
        def matches(name, expected):
            file = local / name
            if not file.is_file():
                return False
            with file.open("rb") as source:
                return hashlib.file_digest(source, "sha256").hexdigest() == expected
        revision_ok = matches("config.json", CONFIG_SHA) and matches("model.safetensors", MODEL_SHA)
    require(revision_ok, "model revision", REVISION)
    require(config._attn_implementation == "eager", "attention implementation", "'eager'")
    require(not getattr(model, "is_quantized", False), "quantization", "unquantized FP32")
    require(all(p.dtype == torch.float32 for p in model.parameters()), "parameter precision", "FP32")
    parameters = {key: v.detach().cpu().contiguous() for key, v in model.named_parameters() if v.requires_grad}
    require(parameters and all(
        key.endswith((".lora_A.default.weight", ".lora_B.default.weight")) and torch.isfinite(v).all().item()
        for key, v in parameters.items()), "trainable parameters", "finite q_proj/v_proj LoRA A and B tensors only")
    data = trainer.train_dataset
    require(hasattr(data, "__len__") and hasattr(data, "__getitem__") and len(data) >= steps * batch,
            "train_dataset length or sampler", f"a map-style dataset with at least {steps * batch} rows")
    rows = []
    for index in range(steps * batch):
        row = data[index]
        keys = {"input_ids", "labels", "attention_mask"}
        require(isinstance(row, dict) and keys.issuperset(row) and {"input_ids", "labels"} <= row.keys(),
                f"dataset row {index} columns", "input_ids, labels and optional attention_mask only")
        values = {key: torch.as_tensor(v) for key, v in row.items()}
        require(all(v.ndim == 1 and v.dtype in (torch.int64, torch.int32) for v in values.values()),
                f"dataset row {index} tensors", "one-dimensional integer token arrays")
        tokens, labels = (values[key].tolist() for key in ("input_ids", "labels"))
        mask = values["attention_mask"].tolist() if "attention_mask" in values else [1] * len(tokens)
        require(2 <= len(tokens) <= 128 and len(tokens) == len(labels) and mask == [1] * len(tokens)
                and all(0 <= t < config.vocab_size for t in tokens)
                and all(y in (t, -100) for y, t in zip(labels, tokens)) and any(y != -100 for y in labels[1:]),
                f"dataset row {index} labels or attention mask",
                "2–128 unpadded tokens, causal labels matching tokens or -100, and a valid shifted target")
        rows.append({"tokens": tokens, "labels": labels})
    return dict(rows=rows, initial=base64.b64encode(save(parameters)).decode(),
                frozen_sha256=frozen_digest(model), learning_rate=args.learning_rate, steps=steps, batch=batch)


def service():
    default = (Path(os.environ["LOCALAPPDATA"]) / "SE315" if os.name == "nt" else
               Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "se315")
    try:
        info = json.loads((Path(os.environ.get("SE315_STATE_DIR", default)) / "gui-service.json").read_bytes())
        return f"http://127.0.0.1:{int(info['port'])}", info["key"]
    except (OSError, ValueError, KeyError) as exc:
        raise RuntimeError("Open the installed SE-315 app and configure Open notebook or project.") from exc


def request(path, data=None):
    payload = canonical(data) if data is not None else None
    if payload is not None and len(payload) > MAX_SUBMISSION:
        raise ValueError("SE-315 limits a submitted recipe, dataset and adapter to 32 MiB.")
    origin, key = service()
    req = Request(origin + "/api/" + path, data=payload,
                  headers={"Origin": origin, "X-SE315-Key": key, "Content-Type": "application/json"})
    try:
        with build_opener(ProxyHandler({})).open(req, timeout=20) as answer:
            return json.load(answer)
    except HTTPError as exc:
        raise RuntimeError(json.load(exc)["error"]) from None
    except URLError as exc:
        raise RuntimeError("Reopen the installed SE-315 app to reconnect to this job.") from exc


class Job:
    def __init__(self, id):
        self.id = id

    @property
    def status(self):
        return request("project/" + self.id)

    @property
    def participation(self):
        """Return current workers, allocation, recovery and recent membership events."""
        return self.status.get("participation") or {}

    @property
    def dashboard(self):
        origin, key = service()
        return origin + "/#" + key

    @property
    def checkpoint(self):
        return self.status.get("checkpoint")

    @property
    def adapter_path(self):
        return self.status.get("adapter_path")

    def cancel(self):
        """Cancel this job while it is waiting in the queue."""
        request("project-cancel", {"id": self.id})

    def wait(self, timeout=None):
        """Wait for durable completion and adapter export."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            status = self.status
            if status["stage"] == "complete":
                return status
            if status["stage"] in ("stopped", "error", "interrupted", "cancelled"):
                raise RuntimeError(status["message"])
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("The SE-315 job is still active. Use the same handle to keep waiting.")
            time.sleep(1)


def fit(trainer):
    """Validate and submit a Trainer. Return a Job handle immediately after acceptance."""
    return Job(request("project-submit", collect(trainer))["id"])


def reconnect(id):
    """Recover a saved handle without submitting or starting a run."""
    job = Job(id)
    job.status
    return job
