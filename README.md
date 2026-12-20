# Relay

**Self-hosted distributed PyTorch training across trusted NVIDIA GPUs — with adaptive load balancing, elastic fault recovery, and live monitoring.**

[![Release v0.7.0](https://img.shields.io/badge/release-v0.7.0-5ec284)](https://github.com/Coua-Labs/relay/releases/tag/v0.7.0)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)](docs/COMPATIBILITY.md)
[![Platforms](https://img.shields.io/badge/platforms-Windows%20x64%20%7C%20Ubuntu%2022.04%2F24.04%2F26.04-2b323b)](docs/COMPATIBILITY.md)

[Quickstart](QUICKSTART.md) · [Benchmarks](docs/BENCHMARKS.md) · [CLI](docs/CLI_QUICKSTART.md) · [Python SDK](docs/WORKLOAD_EXAMPLES.md) · [Architecture](docs/ARCHITECTURE.md) · [Compatibility](docs/COMPATIBILITY.md) · [Releases](https://github.com/Coua-Labs/relay/releases)

## Download Relay 0.7.0

| Platform | Download | Run from the download directory |
| --- | --- | --- |
| Windows x64 | [Relay-Setup.exe](https://github.com/Coua-Labs/relay/releases/download/v0.7.0/Relay-Setup.exe) | `.\Relay-Setup.exe` in PowerShell |
| Ubuntu x86-64 | [Relay-Ubuntu-x64.run](https://github.com/Coua-Labs/relay/releases/download/v0.7.0/Relay-Ubuntu-x64.run) | `sh ./Relay-Ubuntu-x64.run` |

**First GPU job blocked for new users.** The public release contains the installers, [Python wheel](https://github.com/Coua-Labs/relay/releases/download/v0.7.0/relay_training-0.7.0-py3-none-any.whl), [tabular example](https://github.com/Coua-Labs/relay/releases/download/v0.7.0/tabular_example.json), and [checksums](https://github.com/Coua-Labs/relay/releases/download/v0.7.0/SHA256SUMS-release-assets.txt). GPU training additionally requires the pinned 4.01 GB worker archive, which has no public download for v0.7.0. Users who already have a verified copy can select its folder in Relay Desktop.

![Relay dashboard showing two-GPU batch allocation, training curves, and model export](docs/dashboard.png)

---

## Why Relay

Teams and researchers often have spare NVIDIA GPUs spread across workstations, lab PCs, or temporary cloud VMs, but manual environment matching, static 50/50 batch splits, and brittle WAN connections make pooling them painful.

Relay provides a **Desktop App**, **CLI (`relay`)**, and **Python SDK (`import relay`)** backed by one authenticated local coordinator:
- **Adaptive scheduling:** Measures per-device compute and WAN transfer time, keeps small jobs local automatically, and shifts batch shares away from slower or throttled GPUs.
- **Elastic participation & recovery:** Workers can join mid-run, drop out, or rejoin without losing committed progress; durable SQLite checkpoints survive coordinator restarts.
- **General-purpose PyTorch & Hugging Face:** Supports pinned causal LoRA (`Qwen2.5-0.5B`, `SmolLM2-135M`), generic Hugging Face causal LoRA, full-model supervised PyTorch (vision CNNs, tabular MLPs), and owner-approved custom PyTorch factories.
- **Verified artifacts & private networking:** Pinned OCI worker runtime, SHA-256 asset verification, content-addressed model caches, and private HTTPS pairing.

---

## How Relay Compares

| System | Best For | Why Choose Relay Instead (for Personal / Lab / Hybrid WAN Pools) |
| --- | --- | --- |
| **PyTorch DDP** | Homogeneous multi-GPU LAN clusters | Relay handles unequal GPUs, WAN latency, mid-run worker drops (`60.87s` recovery), and automatic local-vs-distributed admission without `torchrun` cluster setup. |
| **Flower (FL)** | Asynchronous federated learning | Relay provides synchronous token/example-weighted batch training with durable CPU AdamW commits and real wall-clock speedup (`1.54×`–`1.64×`). |
| **Ray Train / DeepSpeed** | Datacenter clusters & model sharding | Relay requires zero cluster administration—one installer, one private HTTPS pairing link, pinned OCI worker verification, and a unified Desktop UI + CLI + SDK. |
| **Managed Cloud PaaS** | Turnkey cloud-only training | Relay pools your existing owned GPUs first (`$0` cloud cost on small jobs), keeps datasets/checkpoints on your host, and bursts to cheap cloud VMs only when beneficial. |

*(For homogeneous multi-GPU datacenter servers or models that exceed single-GPU VRAM and require tensor/pipeline sharding, PyTorch DDP / DeepSpeed remain the right tools.)*

---

## Measured Results (Two Independent GPUs over WAN)

Validated across two physically independent **RTX 5060 Ti 16 GB** GPUs (Windows 11 host in Pakistan + Ubuntu 22.04 cloud guest in Sweden, validation build `0.6.0rc2` — identical training engine and pinned worker image to `0.7.0`). See **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** for full methodology, charts, and scope disclosures.

| Benchmark / Test | Measured Result | Scope |
| --- | --- | --- |
| **Warm Batch 1,024 (`Qwen2.5-0.5B` FP32)** | **`136.2s`** vs **`209.8s`** local (**`1.54×`** ratio of medians, `-35.1%` runtime) | 3 trials/mode, calibrated `592/432` split (`1.48×` equal `512/512`) |
| **Fresh-Input Batch 2,048 (Bundled + Prefetch)** | **`179.5s`** vs **`295.1s`** local (**`1.64×`**, `-39.2%` runtime) | 1 trial; step-2 guest data wait `0.002 s` |
| **Adaptive Slowdown Rebalancing (8 updates)** | Split shifted `256/256 → 389/123`; step time **`47.1s → 21.3s`** | Guest throttled steps 1–6; recovered `356/156` on step 8 |
| **Elastic Recovery & Coordinator Restart** | **`60.87 s`** recovery, `42` dual-GPU receipts, bitwise recorded replay | 28 updates, 9 ordered lifecycle events, independent reload verified |
| **Generalized Workloads (Dual-GPU)** | **4 / 4 passed** (CNN, GPT-2 LoRA, Tabular MLP, Custom factory) | Short execution & fresh-process reload verification |

---

## Quick Start

Follow the [Quick Start](QUICKSTART.md) to verify the downloads, select the runtime in Relay Desktop, and run the tabular example. Start the controller before submitting from the terminal.

### Submit Directly from Python or Jupyter
```python
import relay

job = relay.train(
    model=model,
    train_dataset=train_dataset,
    validation_dataset=val_dataset,
    loss_fn="cross_entropy",
    batch_size=32,
    epochs=3,
)

result = job.wait()
trained_model = relay.load_torch_model(result["adapter_path"])
```

See [QUICKSTART.md](QUICKSTART.md) for full setup (including pairing a second GPU), [docs/PYTORCH_WORKLOAD.md](docs/PYTORCH_WORKLOAD.md) for supervised models, and [docs/GENERIC_CAUSAL.md](docs/GENERIC_CAUSAL.md) for Hugging Face LoRA fine-tuning.

---

## Scope & Limitations

- **Data-parallel replicas only:** Each participating GPU holds a complete model replica. Relay increases throughput across devices but **does not pool VRAM** across GPUs or perform tensor/pipeline model sharding.
- **Trusted peers only:** Only pair machines you trust. A guest receives assigned training examples and model tensors.
- **NVIDIA CUDA only:** Requires NVIDIA GPUs on Windows x64 (Docker Desktop WSL2) or Ubuntu x86-64 (Linux Docker with `containerd-snapshotter` enabled).
- **No guaranteed WAN speedup on tiny jobs:** Small batches or slow links can favor local execution; use **Automatic** mode to let Relay decide.

---

## Repository Layout

| Path | Contents |
| --- | --- |
| [docs/](docs/README.md) | Guides, [benchmarks](docs/BENCHMARKS.md), architecture, compatibility, and operations |
| [installer/](installer/README.md) | Desktop UI, `relay` CLI, Python SDK, installers, and runnable examples |
| [docker/](docker/) | Worker build recipes |
| [tests/](tests/) | Unit, protocol, elastic recovery, and workload verification harnesses |
| [evidence/](evidence/final-independent-gpu/manifest.json) & [verification/](verification/) | Sanitized two-GPU physical validation data and local check records |
| [scripts/experiments/](scripts/experiments/) | Archived WAN benchmark and pilot automation harnesses |
| Core engine (`*.py` at root) | Coordinator (`session.py`), scheduler (`scheduling.py`), elasticity (`elastic.py`), workers (`worker.py`), and packaging (`assemble_candidate.py`) |

See [the development guide](docs/DEVELOPMENT.md) for maintainer packaging and the runtime verification requirements.
