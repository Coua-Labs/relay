# Final Independent Physical-GPU Validation — SE-315

## 1. Tested Release Version

- **Physical validation build:** `0.6.0rc2` (built from commit `e462f4b` on `codex/general-purpose-distributed-training` plus the four-file compatibility patch in `rc2-patch.diff`: Ubuntu 22.04/24.04/26.04 + Python 3.11+ detection and LF-normalized Windows payload packaging).
- **Pinned worker runtime image:** `sha256:9cfa492a70ab7dfdae168bbedbf177fc2523920291ef5ab1fff064bb608624fa` (`se315-packaged-adaptive:3.1`, exported archive SHA-256 `80176677300d64341c6cc67ea9fc690a57da641b570223f545dcb2349fa2300b`).
- **Attribution notice:** All two-GPU WAN physical measurements in this report belong to validation build **`0.6.0rc2`**. Subsequent fixes, UI improvements, and CLI additions on `codex/final-release` are verified locally and explicitly distinguished from the `0.6.0rc2` physical trial.

## 2. Host and Guest Hardware

| Role | OS & Engine | Physical GPU | VRAM | Driver | Hashed Device ID (`verify_physical.py`) |
| --- | --- | --- | --- | --- | --- |
| Host (local) | Windows 11 x64, Docker Desktop (WSL2) | NVIDIA GeForce RTX 5060 Ti | 16,311 MiB | `616.92` | `ef331cb370f92518159cb785c2caa1601c739cf965b181e4be4381a92ee82a81` |
| Guest (remote, Sweden) | Ubuntu 22.04.5 LTS x86_64 (Linux 6.8.0-59-generic), Docker 28.1.1 (`overlayfs` / `io.containerd.snapshotter.v1`) | NVIDIA GeForce RTX 5060 Ti | 16,311 MiB | `580.95.05` | `58ae27d1112eb9417c753db07777dd49a730947f064f1a741de71865643b9d2f` |

Host and guest reported distinct physical GPU hashes, identical application versions (`0.6.0rc2`), and identical pinned worker image digests.

## 3. Network Configuration Summary

- The guest connected to the host coordinator over a private HTTPS route transported through an SSH reverse tunnel with a pinned self-signed CA certificate.
- No unauthenticated public coordinator port was exposed on the host.
- Pairing secrets, private keys, raw GPU UUIDs, public IPs, and personal paths are excluded from this report and from `evidence/final-independent-gpu/`.

## 4. Installation, Setup Results, and Trial Findings

Four real-world integration issues were uncovered during the two-GPU trial:

1. **Ubuntu 22.04 & Python 3.11+ support (`0.6.0rc1` → `0.6.0rc2`):** Unmodified `0.6.0rc1` rejected Ubuntu 22.04 and relied on system `python3` (3.10.12 on Jammy). `0.6.0rc2` added Ubuntu 22.04/24.04/26.04 acceptance and `python3.13`/`3.12`/`3.11`/`3` discovery. (Note: `22.04` and `26.04` were actually tested; `24.04` is supported by compatibility check only.)
2. **Cross-OS `worker_program()` LF/CRLF mismatch (`0.6.0rc1` → `0.6.0rc2`):** `installer/build.py` previously packed Windows files with raw bytes (CRLF on Windows checkouts) while Linux packed LF text, causing `p3_host.worker_program()` hash mismatches on notebook jobs. Fixed in `0.6.0rc2` by normalizing text files to LF in `build_windows()`.
3. **Docker classic `overlay2` vs `containerd-snapshotter` image identity:** On Ubuntu 22.04 with classic `overlay2`, `docker load` indexed the OCI archive by its config digest (`sha256:73100d...`) instead of the pinned OCI manifest/index digest (`sha256:9cfa492...`), failing `worker_release` verification until `containerd-snapshotter` was enabled on the guest VM.
4. **Shared guest model cache collision:** Running generic GPT-2 and custom workloads in Phase 4 mutated files inside the shared `cache/model/` directory (including hardlinked targets), causing a `static file hash mismatch` when returning to Qwen in Phase 5 until isolated into a separate benchmark cache directory.

## 5. Independent Physical Verification, Correctness & Elastic Recovery (Phase 3)

- **Execution path:** Packaged `0.6.0rc2` `gui.py --serve` controller and `gpu_pool` wheel SDK on host and guest, orchestrated by `phase3_physical_drill.py` (with live dashboard screenshots captured from the packaged web UI).
- **Workload:** Pinned `Qwen/Qwen2.5-0.5B` FP32 LoRA (`rank=4`, `alpha=8`, `global_batch=64`, `28` updates, `1,792` training rows + `2` held-out validation rows, shared session).
- **Audit result (`verify_physical.py audit ... independent`):** **Passed on independent physical GPUs.**
  - **Commits & receipts:** `28` committed updates, `42` total accepted gradient receipts (`host: 28`, `guest: 14`), confirmed independently against `state.sqlite`.
  - **Ordered milestones (`9/9`):** `host-ready` (step 0) → `local-commit` (step 1) → `guest-enrolled` (step 6) → `shared-commit` (step 10) → `guest-interrupted` (step 10) → `recovered-local` (step 11) → `guest-rejoined` (step 14) → `coordinator-restarted` (step 15) → `complete` (step 28).
  - **Elastic recovery time:** `interrupted_to_recovered_seconds = 60.871 s`. Host committed updates 11–14 solo (`generation=2`), guest rejoined for update 15 (`generation=3`), coordinator genuinely restarted (`authority_start` changed from `2026-12-19T14:52:25.267211898Z` to `2026-12-19T14:56:42.222817338Z`), and both GPUs completed updates 17–28 (`generation=5`).
  - **Replay scope (`audit_elastic.py`):** `bitwise_adapter: true`, `bitwise_optimizer: true`, `optimizer_max_abs = {step: 0, exp_avg: 0, exp_avg_sq: 0}`. **Scope disclosure:** `audit_elastic.py` verifies global example coverage, receipt digests, version digests, and deterministic CPU AdamW aggregation by replaying the **exact recorded accepted gradient receipt blobs** stored in `state.sqlite` from `initial.safetensors`; it does **not** recompute GPU forward/backward passes from raw tokens.
  - **Independent adapter reload:** `verified: true`, reloaded held-out loss `2.8442862033843994` (matching exported `2.844286322593689` within FP32 tolerance).

## 6. Generalized Distributed Workloads (Phase 4)

- **Execution path:** Packaged `0.6.0rc2` `gui.py --serve` controller and `gpu_pool` wheel SDK (driven by `phase4_generalized.py`, shared session).
- **Scope disclosure:** These are short multi-step runs designed to establish two-GPU execution, receipt attribution, export, and fresh-process reload correctness — **not model convergence**.

| Workload | Updates | Unique Examples | Receipts (`host` / `guest`) | Wall Time (s) | Held-Out Metric (Exported) | Reloaded Metric | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Vision CNN (Fashion-MNIST, full model) | 8 | 384 | `8 / 8` | 88.172 | `accuracy = 0.390625`, `loss = 1.750311` | `accuracy = 0.390625` | Passed on independent physical GPUs |
| Generic Causal LM (`tiny-random-gpt2`, LoRA) | 3 | 12 | `3 / 3` | 89.437 | `loss = 6.927062` | `loss = 6.927062` | Passed on independent physical GPUs |
| Tabular MLP (Diabetes, full model) | 12 | 708 | `12 / 12` | 89.375 | `rmse = 0.795663`, `mae = 0.651791` | Exact match (`original_label_rmse = 61.696`) | Passed on independent physical GPUs |
| Approved Custom PyTorch Factory (Oscillator) | 12 | 159 | `12 / 12` | 90.891 | `rmse = 0.675261`, `mae = 0.530653` | Exact match | Passed on independent physical GPUs |

All four workloads were cross-checked directly against their `state.sqlite` receipt tables and confirmed `100%` dual-GPU contribution on every committed update.

## 7. Performance and Scheduling Validation (Phase 5)

### Execution Path and Timing Boundary Disclosure

- **Throughput benchmarks (`warm b1024`, `fresh b2048`, `adaptive-slowdown`):** Executed via direct coordinator/worker Docker harnesses (`run_local_baselines.py` and `phase5_benchmarks.py` invoking `session.py` + `worker.py`) to match the historical WAN benchmark protocol, bypassing `gui.py --serve`.
- **Automatic placement (`auto-small`, `auto-large`):** Executed via the packaged `0.6.0rc2` `gui.py --serve` controller and `gpu_pool` SDK (`phase5_auto_schedule.py`).
- **Timing boundaries:** `whole_job_seconds` starts immediately before launching the coordinator container (`session.py resume`) and ends when all worker containers exit. It includes coordinator readiness, worker container startup, model load into VRAM, all training steps, and communication. It **excludes** `session.py create`, pre-staging the warm example cache (`warm_cache=true`), post-run held-out evaluation, and (for `b1024-calibrated`) the prior equal-split trials used to derive the fixed `592/432` split.
- **No remote-only baseline:** Remote-only execution was not run; therefore **speedup vs fastest single GPU is unavailable**, and these results do **not** claim distributed training is faster than either GPU alone.

### Throughput Comparison Table (`Qwen/Qwen2.5-0.5B` FP32)

| Configuration | Trials | Trial Whole-Job Times (s) | Median Whole-Job (s) | Ratio of Medians vs Local | Median of Index-Paired Speedups | Warm Targets/s (Range) | Held-Out Loss (16 rows) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Local RTX 5060 Ti (`b1024`, warm, 3 steps) | 3 | `218.840`, `209.792`, `205.731` | `209.792` | `1.00x` | `1.00x` | `2,077.9 – 2,209.3` | `2.923558` |
| Distributed Equal `512/512` (`b1024`, warm, 3 steps) | 3 | `141.306`, `141.577`, `138.542` | `141.306` | **`1.48x`** (`1.4847x`) | **`1.49x`** (`1.4850x`; `[1.5487, 1.4818, 1.4850]`) | `3,189.0 – 3,273.9` | `2.923558` |
| Distributed Fixed Calibrated `592/432` (`b1024`, warm, 3 steps) | 3 | `136.737`, `136.211`, `130.712` | `136.211` | **`1.54x`** (`1.5402x`) | **`1.57x`** (`1.5739x`; `[1.6004, 1.5402, 1.5739]`) | `3,686.8 – 3,885.8` | `2.923558` |
| Distributed Adaptive (`b1024`, warm, 3 steps) | 1 | `142.662` | N/A (single trial) | `1.47x` vs local median | N/A | `3,253.9` | `2.923558` |
| Local RTX 5060 Ti (`b2048`, fresh, prefetch, 2 steps) | 1 | `295.068` | N/A (single trial) | `1.00x` | N/A | `2,202.0` | `2.927210` |
| Distributed Adaptive (`b2048`, fresh, prefetch + bundle, 2 steps) | 1 | `179.532` | N/A (single trial) | **`1.64x`** (`1.6435x`, 1 trial) | N/A | `3,358.9` | `2.927210` |

*Notes:*
- Local warm `b1024` trials were collected before the rental and distributed trials during the rental; index-paired speedups pair trial $i$ with trial $i$ and are reported separately from the ratio of medians.
- In `b2048-fresh-adaptive`, `2,609,072` input bytes were bundled and prefetched, reducing step-2 `guest_data_wait_seconds` from `0.575 s` to `0.002 s`.
- **Fastest measured configuration:** Distributed fixed calibrated `592/432` (`136.211 s` median whole-job time; `1.54x` ratio of medians vs local).

### Scheduling Behavior: Admission vs Per-Step Adaptation vs Manual Splits

- **Automatic admission (`gui.py --serve`, `mode=auto`):**
  - `auto-small` (`batch=8`, 2 steps): predicted `34.198 s` local vs `33.802 s` distributed (did not clear the `10%` benefit threshold) → **selected `["host"]` only** (`receipts: {"host": 2}`).
  - `auto-large` (`batch=512`, 6 steps): predicted `206.678 s` local vs `136.166 s` distributed (`34.1%` predicted gain) → **selected `["host", "guest"]`** with initial `296/216` split (`wall_after_start = 169.313 s`, `receipts: {"host": 6, "guest": 6}`).
- **Per-step adaptive allocation (`--robust-scheduler`):**
  - The 3-update `b1024-adaptive` run stayed at `512/512` across all 3 steps because `--robust-scheduler` requires `3` committed transfer samples before rebalancing.
  - The 8-update `adaptive-slowdown` run (`batch=512`, `PILOT_DELAY_PER_TARGET=0.0002` on guest steps 1–6) stayed `256/256` during the 3-step warm-up, then redistributed to **`320/192` → `382/130` → `386/126` → `389/123` → `356/156`**, reducing step wall time from `47.11 s` / `46.56 s` down to `23.74 s` / `23.50 s` / `21.35 s`.
- **Manual splits:** `b1024-equal` (`512/512`) and `b1024-calibrated` (`592/432`) used explicit fixed splits (`fixed_split`) rather than runtime reallocation.

## 8. Cloud Rental Cost and Termination

- **Provider & instance:** Vast.ai `1x RTX 5060 Ti` (16 GB VRAM, 130 GB disk, Sweden), advertised compute rate `$0.277/hr`.
- **Active window:** Estimated start `2026-12-19T14:04:00Z`, SSH connected `14:05:40Z`, remote cleanup completed `15:59:03Z` (~1.92 hours).
- **Termination status:** **Owner-confirmed destroyed.** Temporary guest credentials, tunnel, and `/root/se315-*` artifacts were removed before destruction.
- **Actual final billed charge:** **Unknown** — no provider invoice or billing export is stored on disk, and the rental account was not accessed after destruction. (Estimated compute-only cost at `$0.277/hr` over ~1.92 hours is ~`$0.53`, excluding any storage or bandwidth charges.)

## 9. Assignment Acceptance Criteria Summary

| Criterion | Classification | Evidence |
| --- | --- | --- |
| Release `0.6.0rc1` checksum verification (114 entries) | Passed on local GPU | `verify_baseline_release.py .` passed locally (`80176677...`) |
| Independent two-GPU enrollment & distinct physical GPUs | Passed on independent physical GPUs (`0.6.0rc2`) | `evidence/final-independent-gpu/enrollment/pairing-and-milestones.json` |
| Shared Qwen distributed training & independent audit | Passed on independent physical GPUs (`0.6.0rc2`) | `evidence/final-independent-gpu/verification/phase3-audit-independent.json` |
| Elastic guest departure, host recovery, rejoin & coordinator restart | Passed on independent physical GPUs (`0.6.0rc2`) | `evidence/final-independent-gpu/recovery/phase3-elastic-recovery.json` |
| Generalized workloads (CNN, GPT-2, Tabular MLP, Custom factory) | Passed on independent physical GPUs (`0.6.0rc2`) | `evidence/final-independent-gpu/generalized-workloads/phase4-summary.json` |
| Warm `b1024` & fresh `b2048` distributed speedup vs local | Passed on independent physical GPUs (`0.6.0rc2`) | `evidence/final-independent-gpu/benchmarks/phase5-results.json` |
| Automatic placement & slowdown redistribution | Passed on independent physical GPUs (`0.6.0rc2`) | `evidence/final-independent-gpu/benchmarks/phase5-results.json` |
| Speedup vs fastest single GPU (remote-only baseline) | Not tested | No remote-only trial was executed |
| Ubuntu 24.04 physical installation | Not tested | Supported by version check; only Ubuntu 22.04 (physical) and 26.04 (WSL2) were tested |

## 10. Remaining Limitations

- Physical two-GPU WAN measurements were executed on `0.6.0rc2`; no further remote rentals are authorized.
- `audit_elastic.py` replays recorded gradient receipts on CPU rather than recomputing GPU gradients.
- No remote-only single-GPU benchmark was measured, so speedup is established against the local RTX 5060 Ti only.
- `b2048-fresh-adaptive` and `b1024-adaptive` are single-trial comparisons (not 3-trial medians).
- Final Vast.ai billed cost is unverified on disk (owner-confirmed destroyed).

## 11. Location of Reproducible Evidence

- Sanitized evidence manifest: [evidence/final-independent-gpu/manifest.json](../../evidence/final-independent-gpu/manifest.json)
- Raw private checkpoints, `state.sqlite` databases, and unredacted trial screenshots remain stored locally outside Git.
