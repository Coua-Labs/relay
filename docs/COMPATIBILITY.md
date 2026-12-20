# Relay compatibility

| Workload | Interface | Supported scope and artifact |
| --- | --- | --- |
| Pinned Qwen2.5-0.5B and SmolLM2-135M | `relay.fit_text()` and the supported Hugging Face Trainer flow | Frozen compatibility recipe with rank 4, alpha 8, dropout 0 and `q_proj`/`v_proj`. Standard PEFT adapter. |
| Generic Hugging Face causal LM | `relay.fit_causal()` | Transformers built-in unquantized causal decoders with safetensors and a pinned Hub revision or local model identity. Configurable LoRA, optimizer settings and validation. Standard PEFT adapter. |
| Supervised PyTorch | `relay.train()` | Supported declarative layers or approved factory, map-style dataset, cross-entropy, MSE or BCE with logits. Full model safetensors and reconstruction spec. |
| Approved custom PyTorch workload | `relay.train(project_file=...)` | Reviewed factory plus optional collation, forward, loss and evaluation hooks. Each executing device must trust the exact source and runtime pair. |

The worker package targets NVIDIA CUDA on Windows x64 with Docker Desktop's WSL2 engine and Ubuntu 22.04 / 24.04 / 26.04 x86-64 with Linux Docker (Python 3.11+ required; Ubuntu 22.04 was validated with 0.6.0rc2 on independent hardware and Ubuntu 26.04 was verified in WSL2, while Ubuntu 24.04 is supported by compatibility check and not yet physically tested). Linux Docker must have the containerd image store enabled (`"features": {"containerd-snapshotter": true}` in `/etc/docker/daemon.json`) so OCI images are indexed by their pinned manifest digest; Relay verifies this before training and does not modify Docker daemon settings automatically. CUDA supports FP32 and hardware-validated FP16/BF16 with per-worker tuning and fallback. The CPU owns the optimizer. Each selected GPU needs enough VRAM for its own replica, plus the measured working set. The current engine does not support arbitrary distributed Python, model or optimizer sharding, quantized training, non-CUDA accelerators or pooling VRAM. The scheduler may keep training local based on startup, model and transfer costs.

The frozen text path accepts local TXT, CSV, JSON or JSONL and compatible loaded datasets. Rows contain 2–128 nonpadding tokens and a valid shifted target. It uses AdamW, committed update counts, and the documented reference batch sizes. Generic causal inputs, LoRA settings and limits are documented in [Generic causal training](GENERIC_CAUSAL.md). See [Supervised PyTorch](PYTORCH_WORKLOAD.md) for supported layers, finite tensors and custom-workload approval.

Relay 0.7.1 adds a versioned, locally built CUDA 12.8 image for notebook and project jobs. The host and guest must have the same pinned image and specification for sessions using this worker. Earlier jobs and the reference presets continue to use their pinned offline image. See the [Quick Start](../QUICKSTART.md) for prerequisites and runtime setup. Ubuntu under WSL2 needs direct access to `/dev/dxg` and the WSL GPU libraries when using its own local Docker daemon.

## Prepare pinned Qwen or SmolLM2 assets

Keep the verified worker runtime archive in the host asset directory. Set `model` to either `Qwen/Qwen2.5-0.5B` or `HuggingFaceTB/SmolLM2-135M`. Run the following once in the notebook environment. The legacy path verifies the pinned file digests.

```python
from pathlib import Path
from huggingface_hub import snapshot_download
from relay import MODELS

assets = Path("host-assets")
model = "Qwen/Qwen2.5-0.5B"
profile = MODELS[model]
model_path = assets / profile["folder"] / "model"
snapshot_download(
    model, revision=profile["revision"], local_dir=model_path,
    allow_patterns=[*profile["files"], *profile["tokenizer_files"]],
)
```

The app needs the folder containing `qwen` or `smollm2` as the host asset folder. Supply `model_path` to the appropriate [example](WORKLOAD_EXAMPLES.md). For the reference GUI preset, use the separately prepared Qwen reference data and source record described in the historical pilot documentation.

Job result files can retain evaluation examples or associated metadata. Review the data permitted for export before sharing a result. See the [verification matrix](history/INTEGRATED_VERIFICATION.md) for measured platform and workload coverage.
