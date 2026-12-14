"""Submit a supported Hugging Face trainer to the installed local SE-315 app."""
import base64
import csv
from itertools import islice
import hashlib
import json
import math
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler

from model_profiles import (GENERIC_CAUSAL, GENERIC_MODEL_ASSETS, MODELS, QWEN, build_generic_lora,
                            generic_model_files, generic_recipe, model_identity)

MODEL = QWEN
REVISION = MODELS[QWEN]["revision"]
MODEL_SHA = MODELS[QWEN]["files"]["model.safetensors"]
CONFIG_SHA = MODELS[QWEN]["files"]["config.json"]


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
    from transformers import Trainer, default_data_collator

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
    require(type(model) is PeftModelForCausalLM, "model", "a supported PEFT causal LM")
    config = model.config
    supported = next((name for name, profile in MODELS.items()
                      if type(model.get_base_model()).__name__ == profile["architecture"]
                      and type(model.get_base_model()).__module__.startswith("transformers.models.")), None)
    require(supported is not None, "model architecture", "Qwen2 or Llama from a supported model revision")
    profile = MODELS[supported]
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
    require(all("forward" not in vars(m) for m in (model, model.get_base_model())),
            "custom model forward", "the stock PEFT and Transformers forward methods")
    revision_ok = getattr(config, "_commit_hash", None) == profile["revision"]
    if not revision_ok:
        local = Path(config._name_or_path)
        def matches(name, expected):
            file = local / name
            if not file.is_file():
                return False
            with file.open("rb") as source:
                return hashlib.file_digest(source, "sha256").hexdigest() == expected
        revision_ok = all(matches(name, expected) for name, expected in profile["files"].items())
    require(revision_ok, "model revision", profile["revision"])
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
    def collect_row(row, index):
        keys = {"input_ids", "labels", "attention_mask"}
        require(isinstance(row, dict) and keys.issuperset(row) and {"input_ids", "labels"} <= row.keys(),
                f"dataset row {index} columns", "input_ids, labels and optional attention_mask only")
        values = {key: torch.as_tensor(v) for key, v in row.items()}
        require(all(v.ndim == 1 and v.dtype in (torch.int64, torch.int32) for v in values.values()),
                f"dataset row {index} tensors", "one-dimensional integer token arrays")
        tokens, labels = (values[key].tolist() for key in ("input_ids", "labels"))
        mask = values["attention_mask"].tolist() if "attention_mask" in values else [1] * len(tokens)
        length = sum(mask)
        require(len(tokens) == len(labels) == len(mask) and mask == [1] * length + [0] * (len(mask) - length)
                and all(label == -100 for label in labels[length:]), f"dataset row {index} attention mask",
                "unpadded tokens or right padding with labels set to -100")
        tokens, labels = tokens[:length], labels[:length]
        require(2 <= len(tokens) <= 128 and all(0 <= t < profile["vocab_size"] for t in tokens)
                and all(y in (t, -100) for y, t in zip(labels, tokens)) and any(y != -100 for y in labels[1:]),
                f"dataset row {index} labels or attention mask",
                "2–128 unpadded tokens, causal labels matching tokens or -100, and a valid shifted target")
        return {"tokens": tokens, "labels": labels}

    rows = [collect_row(data[index], index) for index in range(steps * batch)]
    evaluation = trainer.eval_dataset
    require(evaluation is None or (hasattr(evaluation, "__len__") and hasattr(evaluation, "__getitem__")
                                   and len(evaluation) <= 32),
            "evaluation dataset", "at most 32 pretokenized held-out rows")
    validation = [] if evaluation is None else [collect_row(evaluation[index], index) for index in range(len(evaluation))]
    submission = dict(rows=rows, initial=base64.b64encode(save(parameters)).decode(),
                      frozen_sha256=frozen_digest(model), learning_rate=args.learning_rate, steps=steps, batch=batch)
    if supported != MODEL:
        submission["model"] = supported
    if validation:
        submission["validation"] = validation
    return submission


def service():
    default = (Path(os.environ["LOCALAPPDATA"]) / "SE315" if os.name == "nt" else
               Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "se315")
    try:
        info = json.loads((Path(os.environ.get("SE315_STATE_DIR", default)) / "gui-service.json").read_bytes())
        return f"http://127.0.0.1:{int(info['port'])}", info["key"]
    except (OSError, ValueError, KeyError) as exc:
        raise RuntimeError("Open the installed SE-315 app and configure Open notebook or project.") from exc


def request(path, data=None, *, timeout=20):
    payload = canonical(data) if data is not None else None
    if payload is not None and len(payload) > MAX_SUBMISSION:
        raise ValueError("SE-315 limits a submitted recipe, dataset and adapter to 32 MiB.")
    origin, key = service()
    req = Request(origin + "/api/" + path, data=payload,
                  headers={"Origin": origin, "X-SE315-Key": key, "Content-Type": "application/json"})
    try:
        with build_opener(ProxyHandler({})).open(req, timeout=timeout) as answer:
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


def dataset_rows(source, *, limit=64):
    """Read a bounded raw preview from TXT, CSV, JSON, JSONL, or a map-style dataset."""
    if type(limit) is not int or not 1 <= limit <= MAX_ROWS + 257:
        raise ValueError("Choose a positive row limit within the submission bound.")
    if not isinstance(source, (str, os.PathLike)):
        if not hasattr(source, "__getitem__") or not hasattr(source, "__len__"):
            raise ValueError("Use a map-style dataset or a local TXT, CSV, JSON, or JSONL file.")
        rows = [source[index] for index in range(min(len(source), limit))]
    else:
        path = Path(source)
        with path.open(encoding="utf-8-sig", newline="") as file:
            match path.suffix.lower():
                case ".txt":
                    rows = list(islice((line.strip() for line in file if line.strip()), limit))
                case ".csv":
                    rows = list(islice(csv.DictReader(file), limit))
                case ".jsonl":
                    rows = [json.loads(line) for line in islice((line for line in file if line.strip()), limit)]
                case ".json":
                    if path.stat().st_size > MAX_SUBMISSION:
                        raise ValueError("Use JSONL to preview or train on a JSON file larger than 32 MiB.")
                    rows = json.load(file)
                    if not isinstance(rows, list):
                        raise ValueError("A JSON dataset must contain an array.")
                    rows = rows[:limit]
                case _:
                    raise ValueError("Use a TXT, CSV, JSON, or JSONL dataset.")
    return rows


def text_rows(source, *, column="text", limit=64):
    """Read a bounded preview of a text column."""
    result = []
    for index, row in enumerate(dataset_rows(source, limit=limit), 1):
        value = row if isinstance(row, str) else row.get(column) if isinstance(row, dict) else None
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Row {index} must contain nonempty text in the selected column ({column}).")
        result.append(value.strip())
    return result


def fit_text(source, *, column="text", model=MODEL, model_path=None, steps=2, batch=8,
             sequence_length=128, learning_rate=.0002, validation_rows=0, seed=315, **options):
    """Submit text through the frozen Trainer recipe or the generic causal path."""
    if (options or model not in MODELS or (type(sequence_length) is int and sequence_length > 128)
            or batch not in SUPPORTED_BATCHES):
        return fit_causal(source, column=column, model=model, model_path=model_path, steps=steps, batch=batch,
                          sequence_length=sequence_length, learning_rate=learning_rate,
                          validation_rows=validation_rows, seed=seed, **options)
    import tempfile
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, default_data_collator

    if model not in MODELS:
        raise ValueError("Choose one of the pinned model IDs in gpu_pool.MODELS.")
    if (type(steps) is not int or steps < 1 or type(batch) is not int or batch not in SUPPORTED_BATCHES
            or steps * batch > MAX_ROWS or type(sequence_length) is not int or not 2 <= sequence_length <= 128
            or type(validation_rows) is not int or not 0 <= validation_rows <= 32
            or type(learning_rate) not in (int, float) or not math.isfinite(learning_rate)
            or not 0 < learning_rate <= .01
            or type(seed) is not int or not 0 <= seed <= 2**32 - 1):
        raise ValueError("Check the update count, batch, learning rate, seed, validation size, and sequence length.")
    count = steps * batch + validation_rows
    texts = text_rows(source, column=column, limit=count)
    if len(texts) != count:
        raise ValueError(f"The selected recipe needs at least {count} nonempty rows.")
    load_from = str(model_path) if model_path else model
    options = {"local_files_only": True} if model_path else {"revision": MODELS[model]["revision"]}
    tokenizer = AutoTokenizer.from_pretrained(load_from, **options)
    rows = []
    for index, tokens in enumerate(tokenizer(texts, truncation=True, max_length=sequence_length)["input_ids"], 1):
        if len(tokens) < 2 and tokenizer.eos_token_id is not None:
            tokens.append(tokenizer.eos_token_id)
        if len(tokens) < 2:
            raise ValueError(f"Row {index} needs at least two tokens.")
        rows.append({"input_ids": tokens, "labels": list(tokens)})
    torch.manual_seed(seed)
    base = AutoModelForCausalLM.from_pretrained(load_from, dtype=torch.float32, attn_implementation="eager", **options)
    if type(base).__name__ != MODELS[model]["architecture"]:
        raise ValueError("The local model folder does not match the selected model ID.")
    base.config.use_cache = False
    adapter = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0,
                                              target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    with tempfile.TemporaryDirectory(prefix="se315-trainer-") as folder:
        args = TrainingArguments(output_dir=folder, use_cpu=True, per_device_train_batch_size=1,
                                 gradient_accumulation_steps=batch, train_sampling_strategy="sequential",
                                 max_steps=steps, learning_rate=learning_rate, seed=seed,
                                 optim="adamw_torch", lr_scheduler_type="constant", warmup_steps=0,
                                 max_grad_norm=0, save_strategy="no", eval_strategy="no", report_to="none")
        cut = steps * batch
        trainer = Trainer(model=adapter, args=args, data_collator=default_data_collator,
                          train_dataset=rows[:cut], eval_dataset=rows[cut:] or None)
        submission = collect(trainer)
        if seed != 315:
            submission["seed"] = seed
        return Job(request("project-submit", submission)["id"])


def causal_model(model, model_path=None, *, revision=None, cache_dir=None, local_files_only=False):
    """Resolve a local directory or a Hub snapshot without importing repository code."""
    import re

    if model_path is not None or Path(model).is_dir():
        folder = Path(model_path or model).expanduser().resolve(strict=True)
        name = model if model_path is not None else folder.name
        if not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?", name):
            name = "local-model"
        files = generic_model_files(folder)
        content = model_identity(files)
        cached_revision = folder.name if (folder.parent.name == "snapshots"
                          and re.fullmatch(r"[a-f0-9]{40}", folder.name)) else None
        if revision not in (None, content, cached_revision):
            raise ValueError("Pin a local model by its SHA-256 or an exact cached Hub commit.")
        return folder, name, revision or cached_revision or content, content

    from huggingface_hub import snapshot_download

    folder = Path(snapshot_download(repo_id=model, revision=revision, cache_dir=cache_dir,
                                    local_files_only=local_files_only, allow_patterns=GENERIC_MODEL_ASSETS))
    commit = folder.name
    if not re.fullmatch(r"[a-f0-9]{40}", commit):
        raise ValueError("The Hub snapshot did not resolve to an immutable commit.")
    return folder, model, commit, model_identity(generic_model_files(folder))


def encode_causal_row(row, tokenizer, window, *, format, column, prompt_column, response_column):
    if format == "tokenized":
        tokens = row.get("input_ids", row.get("tokens"))
        labels = row.get("labels", tokens)
        if labels is None or tokens is None:
            raise ValueError("Tokenized rows need input IDs and labels.")
        mask = row.get("attention_mask", [1] * len(tokens))
        tokens, labels, mask = [item.tolist() if hasattr(item, "tolist") else list(item)
                                for item in (tokens, labels, mask)]
        if len(tokens) != len(labels) or len(mask) != len(tokens) or any(bit not in (0, 1) for bit in mask):
            raise ValueError("Input IDs, labels and the binary padding mask must have equal length.")
        active = [index for index, bit in enumerate(mask) if bit]
        if active and active[-1] - active[0] + 1 != len(active):
            raise ValueError("Use attention masks for left or right padding and labels for supervision masks.")
        pairs = [(tokens[index], labels[index]) for index in active[:window]]
        tokens, labels = map(list, zip(*pairs)) if pairs else ([], [])
    elif format == "text":
        text = row if isinstance(row, str) else row.get(column)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Expected nonempty text in {column}.")
        tokens = tokenizer(text.strip(), truncation=True, max_length=window)["input_ids"]
        if len(tokens) < 2 and tokenizer.eos_token_id is not None:
            tokens.append(tokenizer.eos_token_id)
        labels = list(tokens)
    else:
        if format == "conversation":
            messages = row.get(column)
            if (not isinstance(messages, list) or len(messages) < 2
                    or any(not isinstance(message, dict) for message in messages)
                    or messages[-1].get("role") != "assistant"):
                raise ValueError("A conversation must end with the assistant response.")
            prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
            full = tokenizer.apply_chat_template(messages, tokenize=False)
            add_special_tokens = False
        else:
            prompt, answer = row.get(prompt_column), row.get(response_column)
            if not isinstance(prompt, str) or not prompt.strip() or not isinstance(answer, str) or not answer.strip():
                raise ValueError("Instruction data needs nonempty prompt and response columns.")
            prefix = prompt.rstrip() + "\n"
            full = prefix + answer.lstrip()
            add_special_tokens = True
        encoded = tokenizer(full, truncation=True, max_length=window, add_special_tokens=add_special_tokens,
                            return_offsets_mapping=tokenizer.is_fast)
        tokens = encoded["input_ids"]
        if tokenizer.is_fast:
            labels = [token if end > len(prefix) else -100 for token, (_, end) in zip(tokens, encoded["offset_mapping"])]
        else:
            prefix_tokens = tokenizer(prefix, add_special_tokens=add_special_tokens)["input_ids"]
            matching = next((i for i, (token, expected) in enumerate(zip(tokens, prefix_tokens))
                             if token != expected), min(len(tokens), len(prefix_tokens)))
            labels = [-100] * matching + tokens[matching:]
    if len(tokens) < 2 or not any(label != -100 for label in labels[1:]):
        raise ValueError("The row has no valid shifted target after masking and truncation.")
    return dict(tokens=tokens, labels=labels)


def fit_causal(source, *, model=MODEL, model_path=None, revision=None, cache_dir=None, local_files_only=False,
               format="text", column="text", prompt_column="prompt", response_column="response",
               steps=None, epochs=None, batch=8, sequence_length=128, learning_rate=.0002,
               validation_rows=0, seed=315, shuffle=False, **options):
    """Submit an immutable Hugging Face model and a dataset through the installed controller."""
    import random
    from safetensors.torch import save
    from transformers import AutoTokenizer

    fields = {"lora_rank", "lora_alpha", "lora_dropout", "lora_targets", "lora_bias", "lora_modules_to_save", "microbatch",
              "worker_microbatches", "lr_schedule", "warmup_steps", "evaluation_interval", "checkpoint_interval"}
    if options.keys() - fields:
        raise ValueError("Unknown causal recipe options: " + ", ".join(sorted(options.keys() - fields)))
    if format not in ("text", "instruction", "conversation", "tokenized"):
        raise ValueError("Choose text, instruction, conversation, or tokenized data.")
    if type(validation_rows) is not int or not 0 <= validation_rows <= 256:
        raise ValueError("Choose up to 256 validation rows.")
    if epochs is not None and (steps is not None or type(epochs) is not int or not 1 <= epochs <= 1024):
        raise ValueError("Choose either a positive step count or 1 to 1024 epochs.")
    if type(batch) is not int or not 1 <= batch <= MAX_ROWS:
        raise ValueError("Choose a positive global batch within the submission bound.")
    steps = (2 if steps is None else steps) if epochs is None else None
    if steps is None:
        maximum = MAX_ROWS // epochs + validation_rows
        raw = dataset_rows(source, limit=maximum + 1)
        if len(raw) > maximum:
            raise ValueError("The requested epochs exceed the submission row limit.")
        per_epoch = len(raw) - validation_rows
        if per_epoch < batch or per_epoch % batch:
            raise ValueError("Choose an epoch batch size that evenly divides the training rows.")
        steps = per_epoch // batch * epochs
    else:
        if type(steps) is not int or not 1 <= steps <= MAX_ROWS // batch:
            raise ValueError("The requested steps exceed the submission row limit.")
        per_epoch = steps * batch
        raw = dataset_rows(source, limit=per_epoch + validation_rows)
        if len(raw) < per_epoch + validation_rows:
            raise ValueError("The supplied dataset has fewer rows than the selected recipe requires.")

    recipe = generic_recipe(dict(options, batch=batch, steps=steps, seed=seed, window=sequence_length,
                                 learning_rate=learning_rate))
    folder, identity, commit, content = causal_model(model, model_path, revision=revision,
                                                       cache_dir=cache_dir, local_files_only=local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    if format == "conversation" and not tokenizer.chat_template:
        raise ValueError("The selected tokenizer does not provide a conversation template.")
    encode = lambda row: encode_causal_row(row, tokenizer, sequence_length, format=format, column=column,
                                          prompt_column=prompt_column, response_column=response_column)
    training = [encode(item) for item in raw[:per_epoch]]
    validation = [encode(item) for item in raw[per_epoch:per_epoch + validation_rows]]
    randomizer = random.Random(seed)
    ordered = []
    for _ in range(epochs or 1):
        epoch = training[:]
        if shuffle:
            randomizer.shuffle(epoch)
        ordered.extend(epoch)
    adapter = build_generic_lora(recipe, folder)
    parameters = {name: value.detach().cpu().contiguous() for name, value in adapter.named_parameters()
                  if value.requires_grad}
    if not parameters:
        raise ValueError("The model and LoRA targets yield no trainable parameters.")
    payload = dict(recipe, workload_contract=GENERIC_CAUSAL, model=identity, model_path=str(folder),
                   model_revision=commit, model_content_sha256=content, rows=ordered, validation=validation,
                   frozen_sha256=frozen_digest(adapter), initial=base64.b64encode(save(parameters)).decode())
    return Job(request("project-submit", payload, timeout=180)["id"])


def train(model, train_dataset, **options):
    """Submit a supervised PyTorch model and a map-style dataset."""
    from pytorch_client import prepare

    return Job(request("project-submit", prepare(model, train_dataset, **options), timeout=180)["id"])


def load_torch_model(artifact, *, factory=None, device="cpu"):
    """Reload a supervised export using a trusted builder or an explicitly supplied factory."""
    from safetensors.torch import load_file
    from torch_recipe import build_layer, model_spec

    artifact = Path(artifact)
    description = json.loads((artifact / "spec.json").read_bytes())
    spec = model_spec(description["model"])
    if spec["kind"] == "project":
        if factory is None:
            raise ValueError("Provide the original approved project model factory to reload this export.")
        model = factory(description.get("arguments", {}))
    else:
        model = build_layer(spec)
    model.load_state_dict(load_file(artifact / "model.safetensors"), strict=True)
    for name, parameter in model.named_parameters():
        if name in description["frozen"]:
            parameter.requires_grad_(False)
    return model.to(device).eval()


def assess_project(path, *, integration_file=None):
    """Inspect project source. Optionally write a separate integration draft."""
    try:
        import project_scan
    except ModuleNotFoundError:
        from installer import project_scan

    if integration_file is not None:
        return project_scan.save_integration(path, integration_file)
    return project_scan.assess(path)


def fit(trainer):
    """Validate and submit a Trainer. Return a Job handle immediately after acceptance."""
    return Job(request("project-submit", collect(trainer))["id"])


def reconnect(id):
    """Recover a saved handle without submitting or starting a run."""
    job = Job(id)
    job.status
    return job
