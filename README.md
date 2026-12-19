# Relay

Train a PyTorch model on your own GPU or invite a trusted computer to share the work. Relay measures worker speed and transfer costs, assigns portions of each batch and replays unfinished work when a device leaves. The host owns the optimizer, checkpoints and final model.

[First training run](QUICKSTART.md) · [CLI](docs/CLI_QUICKSTART.md) · [Python examples](docs/WORKLOAD_EXAMPLES.md) · [Compatibility](docs/COMPATIBILITY.md) · [Release notes](RELEASE_NOTES.md)

![Relay showing the final batch split and loss curve for a recorded two-worker CNN run](docs/dashboard.png)

## Run a job

Install the desktop app and matching wheel, then save a notebook configuration as described in the [quickstart](QUICKSTART.md). Run these commands from the extracted release folder in your training environment.

```sh
relay doctor
relay jobs submit --config installer/examples/tabular_example.json
relay jobs list
```

To use an existing project, [submit a supervised PyTorch model](docs/PYTORCH_WORKLOAD.md) or [fine-tune a causal language model](docs/GENERIC_CAUSAL.md). The dashboard, terminal and notebook share one controller and one job history.

## When to share

Each GPU holds a complete model replica. Adding a worker increases potential throughput without increasing the memory available to a single replica. Short runs and large gradient transfers can favor local execution. Use Automatic to let Relay decide or Shared session to admit workers manually.

Only pair machines you trust. A guest can read assigned examples and training tensors. Keep controller keys, invitations, checkpoints and project approval files private. See [operations](docs/OPERATIONS.md) for backup and recovery.

## What was measured

In the [Windows–Ubuntu trial](docs/history/FINAL_INDEPENDENT_GPU_VALIDATION.md), two independent RTX 5060 Ti GPUs ran the 0.6.0rc2 validation build. Warm batch 1,024 took 209.792 seconds locally and 136.211 seconds with a calibrated fixed split, a **1.54× ratio of medians** across three trials per mode. A separate recovery drill recorded 42 accepted receipts across 28 updates. The first host-only commit after interruption took 60.87 seconds. These figures apply to that workload and build.

## Repository guide

| Location | Contents |
| --- | --- |
| [docs](docs/README.md) | User guides, architecture, validation and development |
| [installer](installer/README.md) | Desktop, CLI, Python SDK, launchers and packaging |
| [installer/examples](installer/examples) | Runnable notebooks, scripts and job configuration |
| [Engine map](docs/ARCHITECTURE.md) | Coordinator, workers, scheduling and training modules at repository root |
| [verification](verification) and [evidence](evidence) | Recorded checks and benchmark data |
| [Historical reports](docs/history) and [submission](submission) | Previous versions and original coursework |

The source checkout excludes the multi-gigabyte runtime, model weights and private state. See [build and test](docs/DEVELOPMENT.md) for release inputs and checks.
