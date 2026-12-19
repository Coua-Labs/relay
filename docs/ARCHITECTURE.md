# Relay architecture

```mermaid
flowchart LR
    Client["Notebook or Python project"] --> Desktop["Authenticated desktop controller"]
    Browser["Dashboard"] --> Desktop
    Desktop --> Queue["Durable FIFO and job reports"]
    Desktop --> Authority["CPU coordinator"]
    Authority --> SQLite["Versioned weights, optimizer and receipts"]
    Authority --> Artifact["PEFT adapter or full model"]
    Worker["Host GPU replica"] <--> Authority
    Guest["Guest GPU replica"] <-->|Private HTTPS| Authority
    SQLite --> Backup["Encrypted recovery snapshot"]
```

The desktop admits one active operation and up to eight waiting notebook submissions. Each submission has a workload contract, a recipe, pinned model identity, validated input records and initial trainable weights. The coordinator restores the versioned checkpoint, allocates disjoint examples and verifies one receipt per role and assignment. A matching retry is idempotent. Stale or conflicting receipts are rejected.

Workload adapters define model reconstruction, input size, useful work, loss weighting and export. Legacy Qwen and SmolLM2 keep the frozen causal contract. Generic causal LoRA weights gradients by valid next-token targets. Supervised PyTorch uses additive per-example gradients and the specified loss reduction across the global batch. The CPU coordinator updates model, optimizer and schedule state in one SQLite transaction. Workers compute gradients on full model replicas. The architecture does not combine worker VRAM.

Admission estimates remaining time from compatible measurements, available memory, input reuse and expected transfer. Automatic can choose only the host when the measured benefit is uncertain. Elastic leases exclude unavailable workers and update allocation at safe boundaries. A membership change may discard an uncommitted attempt and replay the same global examples from the last committed weights.

Guest enrollment uses private HTTPS. Each worker needs authorization for the job and receives its assigned inputs and verified model files. Approved custom factories require informed owner approval tied to reviewed code and the pinned runtime. Encrypted backups preserve recovery state without exporting short-lived credentials.

The dashboard reports useful work, loss, worker timings, communication and held-out metrics from recorded receipts and results. Metering distinguishes measured events, estimates and missing values. The export step writes a standard PEFT adapter or safetensors model state and its reconstruction specification. A separate Python process can load either artifact with the specified model or approved factory.

## Source map

| Responsibility | Modules |
| --- | --- |
| Notebook submission and supervised recipes | `installer/relay.py`, `pytorch_client.py`, `torch_recipe.py` |
| GPU selection and elastic membership | `execution.py`, `scheduling.py`, `elastic.py` |
| Enrollment and session authority | `pairing.py`, `session.py`, `p3_host.py` |
| Training and optimizer updates | `train.py`, `pytorch_workload.py`, `model_profiles.py` |
| Worker computation and transport | `worker.py`, `adaptive_worker.py`, `worker_tuning.py`, `input_bundle.py` |

The desktop, wheel and worker are separate packages. Keep the wire format and existing job readers compatible when changing product names. Early pilot scripts and archived reports describe historical builds.
