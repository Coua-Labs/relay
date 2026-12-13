# SE-315 compatibility

| Component | Supported in the candidate |
| --- | --- |
| Models | [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) at `060db6499f32faf8b98477b0a26969ef7d8b9987` and [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) at `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. SmolLM2 uses the Llama model architecture and is Apache 2.0 licensed. |
| Submission | Stock Hugging Face Trainer or `gpu_pool.fit_text()`. The latter accepts local TXT, CSV, JSON, and JSONL or a loaded map-style dataset. |
| Text input | One nonempty line per TXT example. CSV needs a header. JSON is an array of objects or strings. JSONL holds one object or string per line. `column` defaults to `text`. |
| Tokens | 2–128 tokens after removing right padding. Padding labels must be `-100`. Nonpadding labels can also be masked. Each training row needs at least one valid shifted target. |
| Training | Explicit updates with a supported batch of 8, 32, 64, 128, 256, 512, 1024, 2048, or 8192. Constant learning rate in (0, 0.01], seed, eager attention, and AdamW with FP32 master parameters. The default is FP32 with microbatch 1. |
| Optional optimization | Per-GPU microbatches of 1, 2, or 4. CUDA BF16 and FP16 autocast are opt-in, with hardware checks and FP32 fallback. CUDA kernel checks used SmolLM2 on an RTX 5060 Ti. See [the notebook guide](installer/NOTEBOOK.md). |
| LoRA | The pinned worker uses rank 4, alpha 8, dropout 0, and `q_proj` and `v_proj`. Adapter identity, shapes, dtypes and frozen base weights are checked before worker execution. |
| Checkpoints | The coordinator commits every update. Evaluation runs once at export on up to 32 optional held-out rows. Without held-out data the export uses a first-training-row reload check. |

The product supports adapter fine-tuning. Every participating GPU loads its own model replica. Arbitrary PyTorch loops, custom Transformer code, full-model training, and quantization are outside the supported interface.

## Prepare SmolLM2 host assets

Keep the pinned worker archive in the host asset folder. In the notebook environment run the following once, using that folder as `assets`. The host verifies the selected files against the pinned hashes.

```python
from pathlib import Path
from huggingface_hub import snapshot_download
from gpu_pool import MODELS

model = "HuggingFaceTB/SmolLM2-135M"
profile = MODELS[model]
assets = Path("/path/to/host-assets")
model_path = assets / profile["folder"] / "model"
snapshot_download(
    model,
    revision=profile["revision"],
    local_dir=model_path,
    allow_patterns=[*profile["files"], *profile["tokenizer_files"]],
)
```

## Preview and train

Configure the notebook mode and host assets in the desktop app. Supply at least ten rows for this example. It uses eight rows for training and the next two for evaluation.

```python
import gpu_pool

print(gpu_pool.text_rows("examples.jsonl", column="content", limit=3))
job = gpu_pool.fit_text(
    "examples.jsonl",
    column="content",
    model="HuggingFaceTB/SmolLM2-135M",
    model_path=model_path,
    steps=1,
    batch=8,
    sequence_length=64,
    validation_rows=2,
)
result = job.wait()
print(result["adapter_path"], result["evaluation"]["loss"])
```

The job result includes token IDs used for its evaluation so the reload script can reproduce the loss. Review the result before sharing it if the dataset is private.
