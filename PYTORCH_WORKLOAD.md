# Supervised PyTorch training

Submit a supported PyTorch module and a dataset through the notebook client.

```python
import torch
from torch import nn
from torch.utils.data import TensorDataset
import gpu_pool

model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 2))
dataset = TensorDataset(features, class_ids)
job = gpu_pool.train(
    model,
    dataset,
    loss_fn=nn.CrossEntropyLoss(ignore_index=-100),
    optimizer="adamw",
    batch_size=32,
    microbatch=4,
    epochs=3,
    gradient_clip=1.0,
)
result = job.wait()
reloaded = gpu_pool.load_torch_model(result["adapter_path"])
```

Pass a map-style dataset yielding `(input, target)`, `(input, target, weight)`, or rows with `x`, `y`, and optional `weight` and `work`. The last update in each epoch can be smaller than the global batch. A worker with no assigned example waits for the next update. Use a separate `validation_dataset` for held-out evaluation. The exported directory contains a safetensors model state and its declarative layer specification. The API retains the historical `adapter_path` field for the artifact directory.

Built-in reconstruction covers linear and common activation layers, square convolutions, selected pooling layers, sequential containers, supported normalization and standard dropout. A model can be given as a supported module or as a declarative specification. Existing FP32 trainable tensors initialize the job. The initial fixed parameters and frozen BatchNorm statistics are hashed with the model files.

The loss can be cross-entropy, MSE or BCE with logits. The worker computes one loss per example, including any weight and ignore mask. Mean reduction divides the sum of gradients by the verified global weight. Sum reduction applies the global gradient sum. SGD, Adam and AdamW update the model on the authority. Global clipping occurs after reduction. Learning-rate schedules and the optimizer are committed atomically with parameters. Worker mixed precision is calibrated against FP32. Microbatching, useful work and gradient weighting are separate.

BatchNorm uses frozen running statistics during training and evaluation. Its affine parameters can be trained or explicitly frozen. Training-mode dropout uses a stable seed per assigned example and microbatch one. The supported tied-weight representation uses one shared `Parameter` object; separate trainable parameter objects that alias the same storage are rejected. Mutable buffers outside BatchNorm need a dedicated state aggregation contract. A supplied optimizer instance must be fresh and use one supported parameter group. The user can configure output reduction, learning rate, weight decay, SGD momentum, schedules and clipping through the submitted recipe.

## Custom projects

Pass `project_file` with reviewed Python source, the local initial model, and optional `factory_arguments`. The project must expose `build_model(arguments)`. Optional hooks are `collate(rows, device)`, `forward(model, inputs)`, `training_step(model, inputs, labels, config)`, `loss(outputs, labels, config)`, and `evaluate(model, rows, config)`. Collation returns input and label tensors. A training step or loss hook returns one additive loss per example and leaves optimizer updates to the coordinator. Evaluation returns JSON-serializable metrics. In training mode, custom gradients run with one example per microbatch and row-specific PyTorch, NumPy and Python seeds. Custom hooks must keep any additional generator state and mutable tensors outside the training calculation. Dependencies must already be installed in the exact approved runtime image.

Each device owner must approve the combination of the reviewed source file's SHA-256 and the exact worker image ID before starting the launcher. For example, on Windows

```powershell
$package = (Get-FileHash -LiteralPath .\my_workload.py -Algorithm SHA256).Hash.ToLowerInvariant()
$image = "sha256:<worker image ID from the launcher release record>"
$env:SE315_APPROVED_WORKLOADS = "$package@$image"
& .\SE315-Setup.exe
```

The original approval environment must be present on the host and any lending worker. The launcher checks approval before mounting or executing custom code and rechecks the actual source bytes in the runtime. Custom jobs run in the pinned Docker image with a read-only root, dropped capabilities, and a private temporary directory. The coordinator and worker retain their normal authenticated training routes and their respective writable job or cache volumes. Only approve code you trust with those permissions. The job API accepts declarative records and safetensors. To reload the exported artifact, pass the reviewed local model factory to `load_torch_model`; the loader never imports source from the artifact.

The snapshot and gradient payloads scale with the trainable parameters. Shared execution estimates use the actual encoded tensor size and measured transfer and compute rates. The transport caps apply to the current full-model API. The LoRA path remains available for larger pretrained language models.
