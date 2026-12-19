# Relay Benchmarks & Physical Validation

This page summarizes measured two-GPU WAN performance, adaptive load balancing, elastic fault recovery, and multi-workload generality for Relay.

> **Version attribution:** All two-GPU WAN physical measurements below were executed on validation build **`0.6.0rc2`** across two physically independent **NVIDIA GeForce RTX 5060 Ti (16 GB)** GPUs (local Windows 11 workstation in Pakistan + rented Ubuntu 22.04.5 LTS cloud VM in Sweden connected over private HTTPS). Relay **`0.7.0`** preserves the exact same pinned worker image (`sha256:9cfa492a70ab7dfdae168bbedbf177fc2523920291ef5ab1fff064bb608624fa`), training engine, protocol, and scheduler. Raw sanitized records live in [evidence/final-independent-gpu/manifest.json](../evidence/final-independent-gpu/manifest.json) and the full audit report is in [FINAL_INDEPENDENT_GPU_VALIDATION.md](history/FINAL_INDEPENDENT_GPU_VALIDATION.md).

---

## 1. Two-GPU WAN Speedup (`Qwen/Qwen2.5-0.5B` FP32 LoRA)

![Relay Two-GPU WAN Benchmarks](benchmarks-speedup.png)

| Configuration | Trials | Trial Whole-Job Times (s) | Median (s) | Ratio of Medians vs Local | Runtime Reduction | Warm Targets/s | Held-Out Loss (16 rows) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Local RTX 5060 Ti (`b1024`, warm, 3 updates) | 3 | `218.840`, `209.792`, `205.731` | **`209.792`** | `1.00×` | — | `2,078 – 2,209` | `2.923558` |
| Distributed Equal `512/512` (`b1024`, warm, 3 updates) | 3 | `141.306`, `141.577`, `138.542` | **`141.306`** | **`1.48×`** (`1.4847×`) | `-32.6%` | `3,189 – 3,274` | `2.923558` |
| Distributed Calibrated `592/432` (`b1024`, warm, 3 updates) | 3 | `136.737`, `136.211`, `130.712` | **`136.211`** | **`1.54×`** (`1.5402×`) | **`-35.1%`** | `3,687 – 3,886` | `2.923558` |
| Distributed Adaptive (`b1024`, warm, 3 updates) | 1 | `142.662` | N/A (1 trial) | `1.47×` vs local median | `-32.0%` | `3,254` | `2.923558` |
| Local RTX 5060 Ti (`b2048`, fresh, prefetch, 2 updates) | 1 | `295.068` | N/A (1 trial) | `1.00×` | — | `2,202` | `2.927210` |
| Distributed Adaptive (`b2048`, fresh, bundled + prefetch) | 1 | `179.532` | N/A (1 trial) | **`1.64×`** (1 trial) | **`-39.2%`** | `3,359` | `2.927210` |

**Methodology & scope disclosures:**
- **Whole-job timing window** covers coordinator container launch through worker completion (including model load into VRAM, compute, and WAN gradient sync). It excludes initial job staging, warm-cache pre-staging, post-run held-out evaluation, and prior equal-split calibration runs.
- **Paired vs median speedups:** For warm `b1024` calibrated (`592/432`), the ratio of medians is **`1.54×`** (`1.5402×`), and the median of index-paired trial speedups is **`1.57×`** (`[1.6004×, 1.5402×, 1.5739×]`).
- **Fresh-input bundling (`b2048`):** Bundling and lookahead prefetch transferred `2,609,072` input bytes and reduced step-2 exposed `guest_data_wait_seconds` from `0.575 s` to **`0.002 s`**.
- **Single-GPU comparison scope:** No remote-only single-GPU baseline was run; speedups are measured relative to the local RTX 5060 Ti host only (do not claim faster than either GPU alone).

---

## 2. Adaptive Load Balancing & Automatic Placement

![Adaptive Load Balancing Under Controlled Worker Slowdown](benchmarks-slowdown.png)

### Controlled Worker Slowdown (`batch=512`, 8 updates, `--robust-scheduler`)
When the remote guest was deliberately throttled during steps 1–6:
- **Steps 1–3 (warm-up):** Held equal `256/256` while collecting the required 3-commit transfer baseline (`step_seconds`: `40.2s`, `47.1s`, `46.6s`).
- **Steps 4–7 (rebalancing):** Automatically shifted batch share toward the faster host (`320/192` → `382/130` → `386/126` → `389/123`), cutting step wall time nearly in half (`35.1s` → `23.7s` → `23.5s` → `23.4s`).
- **Step 8 (recovery):** Shifted work back toward the guest (`356/156`, `21.3s`) once throttling lifted.

### Automatic Local vs Distributed Admission (`mode=auto`)
| Workload | Predicted Local | Predicted Distributed | Admission Decision | Actual Outcome |
| --- | --- | --- | --- | --- |
| Small job (`batch=8`, 2 updates) | `34.20 s` | `33.80 s` (`< 10%` gain) | **Kept local (`host` only)** | Avoided WAN overhead (`2` host receipts) |
| Larger job (`batch=512`, 6 updates) | `206.68 s` | `136.17 s` (`34.1%` gain) | **Selected both GPUs (`296/216`)** | `169.31 s` wall time (`6` host + `6` guest receipts) |

---

## 3. Elastic Participation, Fault Recovery & Correctness

Tested via the packaged controller and audited with `verify_physical.py audit ... independent` (`Qwen/Qwen2.5-0.5B`, FP32, `batch=64`, `28` updates, `1,792` train rows):
- **Dual-GPU receipts:** `42` total accepted gradient receipts (`28` host, `14` guest), `0` stale or conflicting receipts accepted.
- **Full 9-event elastic lifecycle:** `host-ready` → `local-commit` → `guest-enrolled` → `shared-commit` → `guest-interrupted` → `recovered-local` → `guest-rejoined` → `coordinator-restarted` → `complete`.
- **Guest-drop recovery:** **`60.87 s`** from interruption to the next recovered host-only commit (unfinished shared step cleanly discarded and replayed without duplicate examples).
- **Coordinator restart:** Genuine authority restart verified by changed `authority_start` timestamp, resuming from durable SQLite checkpoint.
- **Replay & reload:** `audit_elastic.py` confirmed bitwise-identical CPU AdamW adapter and optimizer replay (`max_abs = 0`) from the exact recorded accepted gradient receipts; independent fresh-process PEFT reload verified (`loss = 2.844286`).

---

## 4. Multi-Workload Generality (Two Independent GPUs)

Short multi-step runs establishing dual-GPU execution, receipt attribution, export, and fresh-process reload correctness (not model convergence):

| Workload | Updates | Unique Examples | Receipts (`host / guest`) | Wall Time (s) | Exported Metric | Fresh Reload |
| --- | --- | --- | --- | --- | --- | --- |
| Vision CNN (Fashion-MNIST, full model) | 8 | 384 | `8 / 8` | `88.17` | `accuracy = 39.06%`, `loss = 1.7503` | Exact match |
| Generic Causal LM (`tiny-random-gpt2`, LoRA) | 3 | 12 | `3 / 3` | `89.44` | `loss = 6.9271` | Exact match |
| Tabular MLP (Diabetes, full model) | 12 | 708 | `12 / 12` | `89.38` | `rmse = 0.7957`, `mae = 0.6518` | Exact match |
| Approved Custom PyTorch Factory (Oscillator) | 12 | 159 | `12 / 12` | `90.89` | `rmse = 0.6753`, `mae = 0.5307` | Exact match |

---

## 5. When Relay Helps (and When Local Is Better)

- **Best fit:** Medium-to-large global batches (e.g., `batch >= 256`) with gradient accumulation or LoRA adapters where compute per step dominates WAN transfer time, or heterogeneous GPUs where static 50/50 splits waste the faster GPU.
- **Keep local:** Very small batches (`batch=8`), short 1–2 step runs, or full-model WAN transfers over slow links — Relay's **Automatic** mode detects this and keeps training on the local GPU automatically.
