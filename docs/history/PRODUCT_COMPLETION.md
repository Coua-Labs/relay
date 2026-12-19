# SE-315 product completion

## Baseline and execution order

The integration branch is `codex/se315-product-completion`, based on `a392c35` from `feature/elastic-gpu-participation`. It includes Windows and Ubuntu packaging, the desktop controller, local and shared training, one-code pairing, idle lending, notebook submission, GPU selection, and elastic recovery. The separate `codex/two-vm-gpu-test` checkout at `7711310` holds experimental evidence, including the shared-GPU batch-8192 prefetch run. Its unrelated working files stay in that checkout. The RTX/T4 warm and bundled trials in the course submission are historical results.

- [x] Establish the baseline using the proposal, Assignment 2, original project specification, release review, product source, and retained verification.
- [x] Feature 13. Verify the baseline, harden restart and admission, and validate the persistent queue.
- [x] Feature 12. Add live dashboard, scheduler explanations, and persistent reports.
- [x] Feature 9. Validate a second causal LM, user datasets, configuration, and adapter reuse.
- [x] Feature 11. Measure installation and cache storage, then reduce the footprint.
- [x] Feature 10. Tune microbatches, validate precision modes, and measure communication.
- [x] Feature 13 integrated validation. Exercise release workflows and report assignment targets.
- [x] Package the release, document the workflows, and prepare the demonstration.

## Phase 1

The GUI controller owns admission and persists the FIFO with atomic file replacement. Notebook submissions are deduplicated by the existing content ID. At most one operation runs at once and up to eight notebook submissions can wait. The queue pins the settings selected at submission, exposes positions, records timestamps, and supports cancellation from the desktop or Python handle. After a controller restart it checks for a completed export, then attempts to reopen the interrupted job under its original ID before taking the next job. Direct GUI training and lending retain their existing interactive workflows.

Notebook coordinator preparation now publishes the job directory after writing the coordinator configuration and module pins. This prevents a restart from treating the gap between creation and configuration as a retained job with missing files. The notebook wheel is version 0.3.1. The application installer identifies its payload by hash, and the shared worker remains `se315-3.1` at `sha256:9cfa492a70ab7dfdae168bbedbf177fc2523920291ef5ab1fff064bb608624fa`.

### Reproduction

Run the installer checks from the repository root. The feature checks use the pinned worker image already available locally.

```powershell
Get-ChildItem installer/check_*.py | ForEach-Object {
    python -X utf8 $_.FullName
    if ($LASTEXITCODE) { throw "Failed check $($_.Name)" }
}
node --check installer/app.js
$src = (Get-Location).Path
$image = 'sha256:9cfa492a70ab7dfdae168bbedbf177fc2523920291ef5ab1fff064bb608624fa'
docker run --rm --pull never --network none --mount "type=bind,source=$src,target=/feature,readonly" $image python /feature/check_elastic.py
docker run --rm --pull never --network none --mount "type=bind,source=$src,target=/feature,readonly" $image python /feature/check_execution.py
python replay_elastic.py
python installer/build.py --out dist/phase1 --base-archive PATH_TO_PINNED_WORKER_ARCHIVE
```

### Independent-device drill

1. Use a matching installer on each test machine, and record the installer hash, worker digest, OS, driver, and `nvidia-smi --query-gpu=name,uuid,memory.total --format=csv` locally on each. Keep the pairing code and device IDs out of shared reports. Record whether the route is local, direct WAN, or relayed.
2. Preload verified assets. On the host set notebook mode to **Shared session** and submit the example Trainer. Start locally, pair the guest, admit it, and capture an update with both workers and the selected assignment.
3. Disconnect the guest during a subsequent update. Record the first solo commit and its generation. Reconnect, confirm that the same enrollment is readmitted, and capture another guest receipt. Restart the coordinator during a later update and reopen the original job. Record manual steps and pause-to-first-commit durations.
4. Preserve the frozen test input and coordinator SQLite database after the job stops. Confirm gapless optimizer versions, exact example coverage, accepted receipts for the final plans, and archived abandoned receipts. Run `audit_elastic.py` using the matching runtime and mounted test input. The deterministic `check_elastic.py` suite also sends stale and conflicting receipts and checks that they do not apply.
5. Use `installer/examples/load_adapter.py` in a separate process with the pinned base. Record the result with the export time and mark the evaluation input so training-row reload checks can be distinguished from held-out evaluation.

This workstation exposes one physical RTX 5060 Ti. The prior Windows and Ubuntu VM exercises in `installer/FEATURE8_ELASTIC.md` used aliases of the same physical GPU. Those results can verify replay and recovery on those fixtures. Independent-device participation, heterogeneous quality, and production-scale speedup require separate evidence.


### Results

- All five installer regression scripts passed, along with the JavaScript syntax check, ten elastic CPU tests, the GPU selection replay, and the scheduler timing replay. The queue fixture covered duplicate submissions, its eight-job bound, cancellation, controller restart, start failure, and FIFO handoff.
- Built both installers and the 0.3.1 wheel using the pinned archive. The Windows packaged payload served the app and notebook API in an isolated state directory. Ubuntu 26.04 in WSL installed the candidate under an isolated home and served its desktop assets and authenticated queue status.
- In 88.77 seconds, the packaged Windows notebook API accepted a job and cancelled a second waiting submission. The controller process was killed after the first durable commit and restarted against the same state directory. The original job produced two commits with eight examples each and one host receipt per commit. Independent CPU replay found exact coverage of 120 and 126 valid targets and bitwise equality of the adapter and optimizer. A fresh process loaded the exported adapter and matched the training-row reload loss of 5.7700624466.
- Phase 1 package artifacts and local logs are under `dist/phase1/`. This run exercised the packaged notebook API with a retained Trainer submission fixture. Full interactive Trainer submission from a fresh notebook, current guest pairing and disconnect on a second machine, physical power-loss recovery, and installed GPU out-of-memory behavior remain pending. The existing shared-GPU VM evidence remains historical.

Phase 1 code and these results are recorded in the `Add persistent notebook queue and harden baseline recovery` commit. Next is Feature 12.


## Phase 2

The existing desktop job screen now charts token-weighted training loss, effective target throughput, per-worker throughput and examples, and measured transfer time from committed SQLite updates. It shows GPU memory and utilization when reported and exposes job history with JSON and CSV download. The existing selection and enrollment controls remain the source of device actions and scheduler explanations. Reports include recovered updates and receipt-backed retry measurements. Device charts collect samples while the window is open. Receipt-backed compute and byte counts omit unsubmitted work and incomplete network transfers.

The reporting fixture checks token weighting across uneven workers, one point per durable update in the presence of an unfinished receipt, recovery events, and CSV totals. The Windows candidate ran a two-update GPU notebook job and restarted successfully in 93.59 seconds. Chrome renders at 1440×1000 and 1024×768 showed live loss and throughput, no horizontal overflow, and JSON and CSV with exactly the two committed updates. Candidate packages and screenshots are under `dist/phase2/`. Live shared-device charts, revocation on an independently hosted device, and measured independent-GPU savings remain pending.

Phase 2 is recorded in the `Report committed training metrics in the desktop app` commit. Next is Feature 9.


## Phase 3

The notebook controller and packaged workers support the pinned Qwen2.5-0.5B and SmolLM2-135M replicas. `gpu_pool.fit(trainer)` is preserved. `gpu_pool.fit_text()` supports TXT, CSV, JSON, JSONL, and loaded map-style datasets, column selection, preview, tokenization, a deterministic held-out split, seed, learning rate, and explicit batch, update and sequence lengths. Right padding is stripped only when its corresponding labels are ignored. The exporter computes token-weighted held-out loss and the reload script can reproduce it.

- Windows packaged GPU runs submitted through the wheel and stock Trainer from the same ten-row JSONL fixture. SmolLM2 completed in 70.22 seconds with fresh-process held-out loss 6.6666746. Qwen completed in 92.39 seconds with loss 6.5061922. Each job had one update, eight training examples, two held-out rows, and two verified model revisions across the two runs. The timing includes local Trainer construction and independent reload and is unsuitable for comparative performance claims.
- `verify_model_partition.py` used two logical CPU workers and the real SQLite authority per model. It verified two receipts, exact valid-token accounting, one durable optimizer update, and reopened state against an independent full-batch CPU reference. Thresholds were adapter absolute tolerance 2e-6 and relative tolerance 1e-3, with optimizer absolute tolerance 1e-6 and relative tolerance 1e-3. The candidate still needs a physical guest run for the new model.
- The pinned worker keeps the existing fixed LoRA recipe and microbatch. Changes to LoRA rank, alpha, dropout, and target modules remain outside the candidate. Checkpointing remains per update, and evaluation runs at export. See `COMPATIBILITY.md` for the exact supported recipe.

Phase 3 is recorded in the `Support pinned SmolLM2 and text dataset fine-tuning` commit. Next is Feature 11.


## Phase 4

Added first-run diagnostics, a storage inventory, verified default-cache archive cleanup, and a shared application and wheel version record with the worker digest. Warm local notebook sessions now use an already installed exact worker image even if the host archive is absent. Cold starts and shared sessions still require the pinned archive.

| Storage or startup item | Measured on this workstation |
| --- | ---: |
| Windows package before / after | 11,087,360 / 11,090,944 bytes |
| Ubuntu package before / after | 124,946 / 128,223 bytes |
| Extracted Windows payload before version metadata | 21,926,521 bytes |
| Worker archive download | 4,011,648,851 bytes |
| Docker-reported worker image size | 4,019,771,396 bytes |
| Qwen / SmolLM2 model folders | 999,602,341 / 271,170,301 bytes |
| Qwen reference dataset cache | 3,658,571 bytes |
| One SmolLM2 checkpoint SQLite file | 4,853,760 bytes |
| Archive required on disk for a warm local notebook host before / after | 4,011,648,851 / 0 bytes |
| Isolated Ubuntu launcher open, older package / new package / repeat | 612 / 213 / 81 ms |

The exact archive was reclaimed from an isolated app cache while retaining the original host asset. The packaged warm Windows path then trained SmolLM2 without an archive and reloaded the adapter with held-out loss 6.6666746. The 54.75-second run includes Trainer construction and reload and is a workflow check, with no matched speedup comparison. Isolated Ubuntu upgrade retained settings and the Windows payload and both installers rebuilt. Removing the isolated Ubuntu shortcuts preserved data. Windows shortcut removal and fresh GPU runtime import were not exercised. The 20 GiB peak import figure remains a budget. This host had roughly 11.1 GB free, so a controlled cold import and peak temporary storage measurement remain pending.

Phase 4 is recorded in the `Report setup and storage and reuse installed runtimes` commit. Next is Feature 10.


## Phase 5

Notebook workers can opt into measured microbatches of 1, 2, or 4. They cache profiles keyed by model, sequence length, precision, GPU, and runtime. Calibration uses free-memory headroom, and a larger microbatch that runs out of memory retries at 1. BF16 and FP16 use autocast with FP32 gradient sums and optimizer state. The worker checks precision support and sample gradient and loss quality. FP16 reduces scaling after overflow, and a failed mixed-precision gate falls back to FP32. Standard FP32 with microbatch 1 remains the default.

The package pins the shipped worker program while retaining the base image digest. Updated workers back off idle assignment polling, reuse the manifest they already obtained, and report separate timing for compute, calibration, transfers, aggregation, and peer waits where measured. Scheduling keeps timings separate by model and worker program, uses the effective compute rates, and includes setup, cache, and observed replay costs. Existing manual controls and automatic preference for local work remain.

| Check | Result |
| --- | --- |
| FP32 SmolLM2 compute only, RTX 5060 Ti, 3 paired warm trials at batch 8 | Microbatch 4 took a median 0.135 s versus 0.497 s. Paired median speedup 3.68×. Calibration 0.321 s after kernel warm-up. Relative gradient L2 difference 0.000286. |
| FP32 loss comparison | Initial average-loss difference 1.32e-5 exceeded a 1e-5 gate. It passed the revised 5e-5 bound for different CUDA batch shapes. The separate gradient norm bound remained 0.001. |
| BF16 / FP16 on submitted SmolLM2 rows | Relative gradient L2 differences 0.03234 / 0.00809 and valid-target average loss differences 0.00408 / 0.00104, within 0.08 / 0.12 bounds. |
| BF16 synthetic stress | The original test exceeded the gradient bound. The calibration guard detected the stress case and subsequent FP32 fallback passed. |
| Packaged SmolLM2, one warm local update from submission through reload | Standard FP32 57.50 s and Auto 57.73 s, one run each. Auto selected BF16 and microbatch 4, recorded about 15.40 s calibration and 983,564,288 bytes peak reserved VRAM. Both committed 84 targets. Held-out loss was 6.6666746 / 6.6666279. No whole-job speedup was demonstrated. |
| Idle assignment polling, three paired 0.8-second loopback waits | Median 75 → 12 requests. Detection latency was about 5 → 35 ms, with a 125 ms client interval cap. |
| Scheduler | Fixture held a cold guest in standby for a short job and selected it when longer remaining work amortized setup. Existing regression covers selection without compatible device timings. |

The local package logs are under `dist/phase5/`, `dist/phase5-microbatch/`, and `dist/phase5-precision/`. No current independent-GPU, WAN, sustained-slowdown, warm batch-1024, or fresh batch-2048 speedup was measured. The historical comparisons remain in the course submission. The eligible CUDA modes above were checked on one RTX 5060 Ti and one small benchmark model.

Phase 5 is recorded in the `Tune notebook workers and account for calibrated execution` commit. Next is integrated Feature 13 validation.


## Phase 6

Ran the complete local installer and protocol suites, the actual Windows installer, and Ubuntu 26.04 WSL installation and upgrade. The Qwen hard-stop trial initially found a Windows bind-mounted SQLite WAL startup failure. The launcher now folds retained WAL data before starting a stopped Windows authority and uses rollback journaling for new Windows coordinators. New notebook jobs get distinct coordinator names, and the launcher verifies the checkpoint mount before reopening an existing container. The existing committed update survived conversion.

The final Windows build restarted both the controller and the Docker authority after update 1, finished with two exact commits, and exported the Qwen adapter. The SmolLM2 JSONL job used Auto BF16, committed 84 valid targets, and exported and reloaded its adapter. Independent replay matched both adapters and optimizer states bit for bit from the stored receipts. The final package also rendered the desktop reports at two screen sizes. Read \`FINAL_VERIFICATION.md\` for results and assignment status.

The final independent-GPU test, off-host restore, representative queue and availability SLOs, and new WAN performance grid remain open. The Windows installed test, WSL launcher, CPU fixtures and prior shared-GPU VMs each cover a specific scope. Next is the local 0.5.0 release bundle and demo handoff.

## Phase 7

The local 0.5.0 bundle is in \`dist/release-0.5.0/\`. It contains the tested Windows and Ubuntu binaries, the Python wheel, verified worker archive and overlay, a sample JSONL dataset, Python and notebook examples, release notes, a demo runbook, recorded evidence, and SHA-256 checksums. The worker archive is a hard link to the existing verified host asset. \`SOURCE.txt\` records the packaged code revision and final handoff revision.

The bundled example ran through the installed desktop controller and exported a SmolLM2 adapter. A fresh process reproduced the held-out evaluation loss. The one-update job and reload took 64.59 seconds. No external publication or shared-branch push was performed.

The product can be demonstrated locally with the recorded shared-GPU evidence. The complete physical-machine demonstration remains subject to a second NVIDIA GPU and a private route. See \`FINAL_VERIFICATION.md\` for the assignment targets and release limits.
