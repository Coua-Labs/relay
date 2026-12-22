# Relay engineering roadmap

Engineering backlog based on [v0.7.1](../RELEASE_NOTES.md). Versions below are proposed milestones. Unchecked items and numerical targets are plans, not measured results. Keep the existing synchronous training path as the default and regression baseline. Track experimental modes separately.

## v0.7.2 — Reduce setup cost

Baseline from the release run: about 3.94 GB downloaded, 19.3 GiB peak backing-drive growth in one Ubuntu WSL2 run and 26 GiB recommended free space on a shared drive. Package download size, peak temporary space and final installed size are different metrics.

- [ ] Instrument clean install, interrupted resume, repeat setup and version upgrade on Windows and Ubuntu. Report bytes fetched per dependency, cache hits, elapsed time, peak host and Docker space, and retained bytes.
- [ ] Reuse verified wheels and compatible Docker layers across runtime versions. Extend existing range retries and caching to upgrades. Fetch only changed artifacts and reject partial or corrupt hits.
- [ ] Stream assembly where possible, remove redundant temporary copies and provide a storage view with safe cache cleanup. Preserve active jobs, offline imports and rollback artifacts.
- [ ] Keep storage preflight checks on each backing volume, including WSL2. Test interrupted installation, low disk space and recovery. Lower published requirements only after measurement.
- [ ] Retain managed setup. Prototype an advanced existing-environment option that checks dependency hashes, driver, ABI, worker identity and CUDA execution. Explain missing dependencies and fail closed on incompatibility.
- [ ] Measure optional workload dependencies before splitting profiles. Compare savings against maintenance and reproducibility costs. Separate the lightweight controller package from GPU execution dependencies in preparation for v0.9.
- [ ] Add a one-click diagnostic export with secrets, identifiers, private paths and training data removed. Include versions, storage checks and actionable failure messages.

**Acceptance targets** — Zero redundant downloads on an unchanged warm setup, warm verification under 30 seconds, and investigate peak cold setup below 15 GiB. Verify an anonymous install, two-update GPU job, export, reload, restart and uninstall. Keep the offline worker regression.

## v0.8.0 — Recovery and scheduling

### 1. Retain completed work

- [ ] Give each logical slice an immutable identity independent of its worker and execution attempt. Bind it to job, update, starting checkpoint, workload, input indices, randomness and reduction contract.
- [ ] Persist validated gradient payloads and receipts before acknowledgement. On dropout keep valid completed slices and reassign only uncovered work. For unfinished slices without durable partial gradients, rerun the entire slice.
- [ ] Validate disjoint, complete coverage of the original batch, matching weight version, finite tensors and correct sample or valid-token totals. Apply clipping, optimizer and scheduler exactly once at global commit.
- [ ] Retain a bounded grace period for late original results from still-authorized workers. Atomically accept the first valid result for a logical slice, persist the winner, cancel losers when possible and ignore duplicate contributions. Reject revoked, stale or incompatible results.
- [ ] Add optional speculative execution for predicted stragglers. Require an idle device, positive expected benefit and a cap on duplicate work. Record avoided wait, wasted computation and transfer cost.
- [ ] Test duplicate and reordered results, simultaneous winners, partial overlaps, revoked guests, corrupt receipts and coordinator crashes before and after acknowledgement and commit. Replay the recorded winners and verify restored optimizer state.

**Acceptance targets** — No double-counted contributions, no lost valid reusable receipts and under 10 seconds from detected loss to reassignment when capacity exists. Report detection time and time to next commit separately.

### 2. Improve allocation and admission

- [ ] Collect GPU model, architecture, available VRAM, precision support, utilization, thermal and power limits where available, network latency and effective bandwidth on join.
- [ ] Maintain a versioned NVIDIA performance catalog with sources, workload context and uncertainty. Use it as a starting estimate. Fall back to safe probes for unknown devices.
- [ ] Start unfamiliar guests with a bounded share, keeping most work on a capable host. Bound total guest allocation across all guests. Respect memory, minimum useful slice size and model fit. Handle a coordinator with no GPU.
- [ ] Save local performance profiles by device, model, workload, runtime, precision, microbatch and network. Expire stale observations after changes. Use live timings, smoothing and bounded adjustments to avoid oscillation.
- [ ] Extend automatic admission to compare local, remote-only and useful worker subsets. Include startup, model transfer, cache reuse, synchronization, expected remaining work and user-defined minimum speedup.
- [ ] Show predicted finish time, expected savings, confidence and reasons for exclusions. Compare predictions with observed outcomes. Support optional user-provided rental rates and keep estimates separate from billed costs.
- [ ] Switch safely between local and distributed execution at commit boundaries. Add a reproducible `relay benchmark` command with matched work, warm and cold results and a shareable sanitized report.

**Acceptance targets** — Aim to stabilize within five representative updates. Compare against equal split, calibrated fixed split, existing adaptive and fastest single-device baselines. Include slow links, a fast guest, unknown hardware and workload changes. Report prediction error and regressions.

## v0.9.0 — Multi-job orchestration

- [ ] Support controller-only installation and remote-only training on a host without CUDA. Keep authoritative checkpoints, scheduling and credential checks on the coordinator.
- [ ] Replace the single active slot with durable per-job execution state, worker leases and atomic reservations for devices, VRAM, CPU, RAM, storage and bandwidth. Start with exclusive GPU ownership per job.
- [ ] Add capacity-aware admission, priorities, queue aging, backfilling, estimated waits, scheduled starts and explicit reasons for queued jobs. Avoid starving large jobs.
- [ ] On capacity loss, shrink a running job if viable. Otherwise checkpoint and preempt at a safe boundary. Resume from committed state, reclaim reservations after failure or cancellation and prevent preemption loops.
- [ ] Isolate job credentials, inputs, outputs, caches and logs. Test simultaneous admission, restart during preemption, priority inversion, resource leaks and host or guest withdrawal.
- [ ] Add lender policies for idle-only operation, permitted hours, maximum session duration, VRAM limits, thermal limits, foreground activity, immediate withdrawal and automatic rejoin. Explain hardware enforcement limits.
- [ ] Add a cluster view with running and queued jobs, device reservations, utilization history, health, waiting reasons and per-job costs. Reuse queue reports for wait percentiles and fairness.
- [ ] Evaluate same-GPU sharing only after exclusive scheduling is reliable. Require memory isolation, out-of-memory recovery tests and measured throughput gains.

**Acceptance targets** — Run at least two jobs simultaneously on separate GPUs, show no oversubscription or cross-job data exposure, and demonstrate pause, restart and resume without duplicate updates.

## v0.10.0 — Communication and training efficiency

Start profiling early. See [local training](research/ASYNCHRONOUS_TRAINING.md), [adaptive checkpointing](research/ADAPTIVE_CHECKPOINTING.md) and the [experiment plan](research/EXPERIMENT_PLAN.md).

- [ ] Profile per-update compute, serialization, transfer, synchronization and durable commit time. Account for overlap. Expose bottlenecks in the dashboard and export.
- [ ] Reduce copies, overlap input transfer with compute, adapt chunk sizes to link quality and benchmark binary transport against existing encoding.
- [ ] Add persistent content-addressed model and dataset caches with access controls, integrity checks, quotas and eviction. Measure repeated-job traffic.
- [ ] Evaluate incremental weight transfer against dense updates. Require exact base-version checks and a full refresh fallback. Measure actual encoded bytes.
- [ ] Evaluate opt-in gradient compression and error feedback against uncompressed training. Measure convergence, stability, CPU overhead, useful throughput and time to target quality.
- [ ] Prototype periodic local updates in an isolated experiment. Compare synchronous training, fixed-weight gradient accumulation and local optimization with periodic delta aggregation. Define optimizer state, weighting, dropout and restart semantics before enabling real jobs.
- [ ] Evaluate bounded asynchronous updates separately. Log staleness, discarded work, divergence and any speed advantage. Keep these algorithms outside the default synchronous receipt path.

**Acceptance targets** — Compare fixed examples and time to matched held-out quality across multiple seeds and network conditions. Promote only changes with demonstrated end-to-end benefit.

## v1.0.0 — Developer experience and reliability

- [ ] Stabilize the SDK, CLI, job and workload contracts. Publish compatibility and migration tests. Verify package ownership and clean SDK installs before registry distribution.
- [ ] Provide minimal supported Python configuration or decorator examples, Jupyter workflows and completion callbacks. Evaluate Hugging Face Trainer, PyTorch Lightning and hosted notebook integrations against actual runtime constraints.
- [ ] Add experiment history, side-by-side metrics and optional tracking integrations. Evaluate a scoped remote management API and editor integration after the API stabilizes.
- [ ] Audit credential expiry and revocation, trusted devices, per-worker permissions, input visibility, runtime dependencies, version negotiation and checkpoint integrity. Retain explicit approval for custom code.
- [ ] Test backup restoration, network diagnostics, rollback and upgrade across supported hosts. Expand fault injection and record service availability, queue wait and recovery under sustained load.
- [ ] Validate on at least three physically independent heterogeneous GPUs when available. Distinguish simulated, loopback, WSL2 and independent WAN results. Keep the historical two-GPU results attributed to 0.6.0rc2.

## Release checklist for every milestone

- [ ] Record the baseline, test matrix, exact build, environment, raw measurements and known limitations. Preserve failed trials and report uncertainty.
- [ ] Run regression tests for existing workloads, controller restarts, pairing, security, installer lifecycle, offline setup, export and fresh-process reload.
- [ ] Review the final changes independently. Update technical documentation, migration guidance and release notes. Verify published checksums and clean installation from public artifacts.
