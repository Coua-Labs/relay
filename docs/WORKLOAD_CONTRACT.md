# Workload execution contract

A job pins a workload identifier in `training.workload_contract`. The built-in `causal-lora-v1` serves the existing Qwen, SmolLM2 and CPU fixture recipes. A missing identifier selects the same causal implementation with the 0.5.0 receipt and telemetry fields. Unknown identifiers fail closed. Registration is in the trusted Python runtime via `train.WORKLOADS`. A submitted recipe or JSON payload cannot import a workload.

| Hook | Responsibility |
| --- | --- |
| `prepare_pools`, `global_batch` | Validate prepared data and declare the ordered training rows for each update. Each row needs a stable `id`. |
| `build`, `parameters`, `submitted_initial` | Instantiate a replica, name its trainable tensors and validate the initial state supplied by the caller. |
| `batch`, `loss`, `gradients` | Collate incoming rows, run the forward pass and accumulate backward gradients of the summed objective. The shared worker loop handles microbatch timing, autocast and loss unscaling. |
| `gradient_weight`, `reduce` | Specify the denominator and combine local gradient contributions. The built-in reduction is the sum of gradient tensors divided by the sum of the receipt weights. The authority derives each expected weight from the exact assigned examples. |
| `work`, `work_unit` | Provide an additive compute estimate per row and its unit. The scheduler can use examples, image counts, token counts or weighted work. The coordinator measures accepted work from its own rows. |
| `optimizer`, `scheduler` | Configure the optimizer and optional learning-rate schedule. The authority applies them once per committed update and checkpoints both states in the same transaction. |
| `snapshot`, `restore`, `encode`, `decode` | Snapshot named training tensors, restore a replica and serialize the wire tensors. The default encoding uses safetensors. |
| `weight_metric`, `evaluate`, `export_artifact` | Name the objective's weight, produce evaluation metrics and export a consumer artifact. |
| `input_size`, `calibration_key`, `calibration_row`, `smoke_row` | Describe readiness and CUDA calibration inputs when enabled. |

For the causal workload, gradient weights count valid shifted targets. Scheduling measures the same subset as token work to preserve the reference allocation behavior. A profile can give two equally weighted examples different estimated work, as with images of different sizes. Work estimates influence allocation and rate history. The optimizer's denominator comes from validated receipt weights.

The transport retains the names `adapter` for the versioned tensor map and `count` for the weight. SQLite retains the parameter ordering for optimizer slots and defaults to the existing checkpoint layout when no learning-rate schedule is present. The new launcher snapshots its coordinator workload code per job and pins the worker module digest. Restore uses the pins written at submission. Existing pinned 0.5.0 jobs can continue under their matching retained 0.5.0 launcher. Existing default causal checkpoints and recipes also remain readable by the current authority.

The coordinator owns authentication, file integrity, unique coverage, version checks, receipt insertion, allocation, the optimizer transaction and recovery. Runtime authors can add a profile by implementing the hooks, registering a new stable identifier, and validating it through the host submission and worker launch paths. Causal LoRA is the only production profile at this phase. The existing two-pool full-batch order remains in effect, with arbitrary data order and partial batches reserved for later phases.

## Assumptions carried forward

| Existing assumption | Ownership after extraction |
| --- | --- |
| Qwen and SmolLM2 revision pins, Transformers and PEFT, shifted cross-entropy, LoRA target modules, causal collation and frozen-weight fingerprint | Causal workload and its model profiles |
| Tokenizer, LoRA rank and alpha, sequence limit, batch size, optimizer settings and learning-rate schedule | Workload recipe settings. Legacy submission still enforces its bounded values until the generic import phases. |
| Fixed host/guest pools and PEFT exports | Defaults of the existing workload. The selected workload defines global row order and export format. |
| Parameter names, tensor shapes and precision | Discovered from the initialized workload. The coordinator validates each subsequent receipt against the checkpointed tensor schema. |
| Token throughput and target weighting | Separate workload hooks. Scheduling consumes additive work estimates, while receipt reduction consumes mathematically validated weights. |
| Durable update pointer, unique IDs and membership, wire size, authorization, finite gradients, recoverable optimizer transaction | Infrastructure invariants shared by all profiles. |
