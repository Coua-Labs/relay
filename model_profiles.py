"""Pinned causal LM profiles shared by the desktop and notebook client."""

QWEN = "Qwen/Qwen2.5-0.5B"
SMOLLM = "HuggingFaceTB/SmolLM2-135M"
MODELS = {
    QWEN: {
        "folder": "qwen",
        "architecture": "Qwen2ForCausalLM",
        "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
        "vocab_size": 151936,
        "files": {
            "config.json": "479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b",
            "model.safetensors": "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342",
        },
    },
    SMOLLM: {
        "folder": "smollm2",
        "architecture": "LlamaForCausalLM",
        "revision": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
        "vocab_size": 49152,
        "tokenizer_files": {
            "special_tokens_map.json": "e786b595b9a23148bf1630df78d9037a048ea671e48bfd3549a1e3c233742bb3",
            "tokenizer_config.json": "4bb9af56a342753d39374f4016a16574cab299fe088e896f425ce3c433f61424",
            "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
        },
        "files": {
            "config.json": "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843",
            "model.safetensors": "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
        },
    },
}

GENERIC_CAUSAL = "causal-lora-v2"
MAX_CAUSAL_ROWS = 65_536
MAX_CAUSAL_WINDOW = 8192
GENERIC_MODEL_ASSETS = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                        "special_tokens_map.json", "added_tokens.json", "chat_template.jinja", "vocab.json",
                        "merges.txt", "vocab.txt", "tokenizer.model", "spiece.model", "sentencepiece.bpe.model",
                        "model.safetensors", "model.safetensors.index.json", "model-*-of-*.safetensors")


def generic_recipe(data):
    """Normalize the shared recipe using only local settings and bounded primitive values."""
    import math
    import re

    def integer(key, default, low, high):
        value = data.get(key, default)
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{key} must be an integer between {low} and {high}.")
        return value

    def number(key, default, low, high):
        value = data.get(key, default)
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{key} must be a number between {low} and {high}.")
        return value

    batch = integer("batch", 8, 1, MAX_CAUSAL_ROWS)
    rank = integer("lora_rank", 4, 1, 256)
    bias = data.get("lora_bias", "none")
    if bias not in ("none", "all", "lora_only"):
        raise ValueError("LoRA bias must be none, all, or lora_only.")
    def names(values, *, minimum=0):
        if (not isinstance(values, (list, tuple)) or not minimum <= len(values) <= 64
                or any(not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.]+", value, re.ASCII)
                       for value in values) or len(set(values)) != len(values)):
            raise ValueError("Select unique LoRA module names.")
        return sorted(values)

    targets = data.get("lora_targets", "all-linear")
    targets = targets if targets == "all-linear" else names(targets, minimum=1)
    full_modules = names(data.get("lora_modules_to_save", []))
    schedule = data.get("lr_schedule", "constant")
    if schedule not in ("constant", "linear", "cosine"):
        raise ValueError("Learning-rate schedule must be constant, linear, or cosine.")
    per_device = data.get("worker_microbatches", {})
    if (not isinstance(per_device, dict) or len(per_device) > 8 or any(
            not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,31}", role)
            or type(value) is not int or not 1 <= value <= batch for role, value in per_device.items())):
        raise ValueError("Worker microbatches require role names and sizes within the global batch.")
    steps = integer("steps", 2, 1, MAX_CAUSAL_ROWS // batch)
    return dict(batch=batch, steps=steps, seed=integer("seed", 315, 0, 2**32 - 1),
                window=integer("window", 128, 2, MAX_CAUSAL_WINDOW),
                learning_rate=number("learning_rate", .0002, 1e-12, .1), lora_rank=rank,
                lora_alpha=integer("lora_alpha", 2 * rank, 1, 1024),
                lora_dropout=number("lora_dropout", 0, 0, .9), lora_bias=bias,
                lora_targets=targets, lora_modules_to_save=full_modules,
                microbatch=integer("microbatch", 1, 1, batch), worker_microbatches=per_device,
                lr_schedule=schedule, warmup_steps=integer("warmup_steps", 0, 0, steps),
                evaluation_interval=integer("evaluation_interval", 0, 0, steps),
                checkpoint_interval=integer("checkpoint_interval", 0, 0, steps))


def generic_model_files(root):
    """Select only model weights and inert tokenizer/config data, returning size and digest."""
    import fnmatch
    import hashlib
    import json
    from pathlib import Path

    root = Path(root)
    files = {}
    for path in sorted(root.iterdir()):
        if path.is_file() and any(fnmatch.fnmatchcase(path.name, pattern) for pattern in GENERIC_MODEL_ASSETS):
            with path.open("rb") as source:
                files[path.name] = (path.stat().st_size, hashlib.file_digest(source, "sha256").hexdigest())
    if "config.json" not in files:
        raise ValueError("A Hugging Face model directory needs config.json.")
    config = json.loads((root / "config.json").read_bytes())
    if config.get("auto_map") or config.get("quantization_config") or config.get("is_encoder_decoder"):
        raise ValueError("The model must use a built-in, unquantized decoder architecture.")
    if "model.safetensors" in files:
        return {name: identity for name, identity in files.items() if not name.startswith("model-")
                and name != "model.safetensors.index.json"}
    index = root / "model.safetensors.index.json"
    if index.name not in files:
        raise ValueError("The model needs safetensors weights or a safetensors shard index.")
    weights = json.loads(index.read_bytes()).get("weight_map")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("The safetensors shard index has no weights.")
    required = set(weights.values())
    if not required.issubset(files) or any(not name.endswith(".safetensors") for name in required):
        raise ValueError("The safetensors shard index references missing or unsupported files.")
    return {name: identity for name, identity in files.items()
            if not name.startswith("model-") or name in required}


def model_identity(files):
    import hashlib
    import json

    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def build_generic_lora(config, model_path, device="cpu"):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM

    torch.manual_seed(config["seed"])
    base_config = AutoConfig.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    if base_config.is_encoder_decoder:
        raise ValueError("Choose a built-in Hugging Face causal decoder model.")
    context = getattr(base_config, "max_position_embeddings", None) or getattr(base_config, "n_positions", None)
    if context and config["window"] > context:
        raise ValueError(f"The requested sequence window exceeds this model's {context}-token context.")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, config=base_config, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        torch_dtype=torch.float32, attn_implementation="eager")
    model.config.use_cache = False
    options = LoraConfig(r=config["lora_rank"], lora_alpha=config["lora_alpha"], lora_dropout=config["lora_dropout"],
                         target_modules=config["lora_targets"], bias=config["lora_bias"], task_type="CAUSAL_LM",
                         modules_to_save=config.get("lora_modules_to_save") or None)
    model = get_peft_model(model, options)
    model.to(device=device, dtype=torch.float32)
    model.eval()
    for name, layer in model.named_modules():
        if ".lora_dropout." in name:
            layer.train()
    model.se315_seed = config["seed"]
    model.se315_lora_dropout = config["lora_dropout"]
    return model
