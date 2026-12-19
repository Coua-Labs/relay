# Train from a notebook or Python project

Install Relay on the host. Open **Open notebook or project**, enter the notebook or project path and scan for candidate calls. Select a candidate to see the replacement. If your code uses a factory, pass the Trainer returned by the factory. Select the prepared asset folder and **This PC only** or **Shared session**, then save the notebook configuration. A shared session uses the private route already configured for Relay.

Install the wheel in the environment that constructs your Trainer. The verified recipe uses Python 3.11, PyTorch, Transformers 5.2.0, PEFT 0.18.1 and Accelerate 1.12.0. The Python environment can construct the Trainer on CPU. CUDA training runs through the installed Relay app.

In a Jupyter kernel:

~~~python
%pip install "/path/to/relay_training-0.7.0-py3-none-any.whl"
~~~

In a Python environment:

~~~shell
python -m pip install "/path/to/relay_training-0.7.0-py3-none-any.whl"
~~~

Replace the candidate training call with:

~~~python
import relay
job = relay.fit(trainer)
result = job.wait()
print(result["source"]["dataset_fingerprint"], result["receipts"], result["adapter_path"])
~~~

`fit()` returns a job handle. `wait()` waits for training and adapter export. For a shared job, copy the pairing link from the dashboard. The guest still selects **Lend my GPU** and **Lend when free**.

Use `job.dashboard`, `job.status`, `job.checkpoint` and `job.adapter_path` to inspect the job. Save `job.id` to reconnect with `relay.reconnect(saved_id)`. Repeating an identical submission returns the same handle. Use the GUI to resume a stopped job. Treat the dashboard link as local access information.

## Supported recipe

| Setting | Supported value |
| --- | --- |
| Model | Qwen2.5-0.5B and SmolLM2-135M. See the [compatibility matrix](COMPATIBILITY.md) for model pins and text dataset submission. |
| Trainer | Stock Transformers 5.2.0 Trainer, default causal loss and default data collator. Custom loss, optimizer and callbacks are rejected. |
| Adapter | One active trainable PEFT LoRA adapter called `default`. Rank 4, alpha 8, dropout 0, q_proj and v_proj, zero trained biases. |
| Dataset | First `max_steps * gradient_accumulation_steps` rows of a sequential map-style dataset. Supply token IDs and causal labels with optional all-ones attention masks. Length 2–128 after removing right padding. Labels match tokens or use `-100`. Each row must have a valid shifted target. |
| Batch and updates | Microbatch 1, a supported accumulation batch up to 8192, and explicit positive optimizer updates. Each update uses its contiguous full batch. |
| Optimizer | PyTorch AdamW, betas 0.9 and 0.999, epsilon 1e-8, zero weight decay. Constant submitted LR and zero warmup. Disable gradient clipping. |
| Precision | Unquantized FP32, eager attention, one Trainer process and disabled gradient checkpointing. |
| Result | PEFT adapter, durable checkpoint, dataset fingerprint, receipts by role and FP32 CPU loss on held-out rows when supplied, or a first-training-row reload check. |

Scanning leaves project files untouched. Shared workers receive only authorized token rows and model tensors through the existing private protocol. Adaptive allocation changes which worker handles examples within each committed batch and retains the original batch membership and valid-target weighting.

Open [the example notebook](../installer/examples/train.ipynb) or run [train.py](../installer/examples/train.py). Keep [load_adapter.py](../installer/examples/load_adapter.py) beside them. In a fresh kernel, substitute the saved path below:

~~~python
from load_adapter import load_and_check
model, loss = load_and_check("/path/to/exported/adapter")
~~~

The app runs one training job at a time and holds up to eight waiting notebook submissions in order. Use the desktop queue or call `job.cancel()` while the job is waiting. Use `job.status["queue_position"]` to read its position. Reopening the app restores the queue and attempts to resume an interrupted notebook job before starting the next one.

## Worker optimization

**Standard FP32** is the default. The **Worker optimization** setting in the notebook panel can calibrate microbatch 1, 2, or 4 on each GPU. The calibration uses the current model and the submitted sequence-length bound and reuses compatible profiles on later runs. The worker retries at microbatch 1 after a larger batch runs out of memory.

The BF16 and FP16 modes use CUDA autocast with FP32 gradients and optimizer state. Auto tries BF16 if the GPU supports it. Each mixed-precision mode compares a small sample against FP32 before training and falls back to FP32 if it exceeds the error limits. FP16 retries with a lower loss scale first if a gradient is non-finite. View the effective mode, compute time, calibration time, and peak reserved VRAM in the JSON report.

Use matching app versions for shared notebook optimization. Calibration can outweigh the gains for short jobs.
