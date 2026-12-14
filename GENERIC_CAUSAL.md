# Generic Hugging Face causal training

Use the notebook client with the matching SE-315 launcher and its verified worker image. Choose a notebook training mode in the app before submitting.

```python
from gpu_pool import fit_causal

job = fit_causal(
    "instructions.csv",
    model="hf-internal-testing/tiny-random-gpt2",
    revision="71034c5d8bde858ff824298bdedc65515b97d2b9",
    format="instruction",
    prompt_column="prompt",
    response_column="response",
    epochs=2,
    batch=3,
    sequence_length=256,
    shuffle=True,
    seed=315,
    validation_rows=2,
    lora_rank=2,
    lora_alpha=4,
    lora_targets=["c_attn"],
    lr_schedule="linear",
    warmup_steps=1,
    evaluation_interval=2,
    checkpoint_interval=2,
)
result = job.wait()
print(result["adapter_path"])
```

Use `model_path` for an existing directory. Hub references resolve to immutable commits. Pass `cache_dir` and `local_files_only=True` to reuse a previously cached revision without reaching the Hub. A local directory is pinned by the digest of its safetensors, configuration and tokenizer files. SE-315 validates the architecture against the installed Transformers causal model mapping and admits built-in, unquantized decoders with safetensors. The job verifies the pinned model bytes and worker implementation before starting. [Transformers model loading](https://huggingface.co/docs/transformers/models) · [Hugging Face snapshot options](https://huggingface.co/docs/huggingface_hub/package_reference/file_download)

`dataset_rows(path, limit=5)` previews raw rows. TXT, CSV, JSON arrays, JSONL and map-style datasets, including Hugging Face Dataset objects, are supported.

- `format="text"` uses the selected `column` and all available shifted targets.
- `format="instruction"` joins the chosen prompt and response columns and masks the prompt.
- `format="conversation", column="messages"` uses the model tokenizer's conversation template and supervises the final assistant response.
- `format="tokenized"` accepts `input_ids` or `tokens`, optional `labels` with `-100` for masked positions, and optional `attention_mask`. Padding is removed before dynamic collation.

Use `steps` for an exact count of full updates, or `epochs` for complete passes over the training rows. An epoch batch must divide the training row count. The last `validation_rows` of the input slice are held out before deterministic shuffling. The global batch may be odd and must accommodate the enrolled workers. The client bounds the submitted data and trainable tensor payload. The model's context and the CUDA worker's measured preflight bound the sequence and microbatch sizes.

Configure LoRA rank, alpha, dropout, bias and target modules with `lora_rank`, `lora_alpha`, `lora_dropout`, `lora_bias` and `lora_targets`. Use `lora_modules_to_save` to train and export additional full modules. The default target selection uses PEFT's `all-linear` mode. For dropout, execution uses a row-seeded mask at microbatch one to preserve the result across retries and worker splits. Use `microbatch` as the default and `worker_microbatches={"host": 2, "guest": 1}` for per-worker sizes. The dashboard shows trainable parameters, model parameter memory and the CUDA preflight peak. [PEFT LoRA options](https://huggingface.co/docs/peft/package_reference/lora)

Constant, linear and cosine schedules support warmup. The current state and scheduler are durable after every accepted update. `checkpoint_interval` also keeps numbered historical snapshots in the SQLite `checkpoint_history` table. `evaluation_interval` records evaluation on completed updates in the commit record. Evaluation falls back to the first training row when no validation rows are supplied, and the result labels that scope. Reload the exported PEFT adapter with the exact Hub revision or point Transformers at the original local model directory and attach the adapter with `PeftModel.from_pretrained`.
