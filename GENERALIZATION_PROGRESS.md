# Generalization progress

The protected reference is SE-315 0.5.0 at `9243043` on `codex/se315-product-completion`. The packaged application source is `d3f8e22`. The original release, evidence and course submission stay in their existing locations. Development uses `codex/general-purpose-distributed-training`.

## Phase 0 — Freeze and replay 0.5.0

Read the product documentation, original proposal, Assignment 2 and the pilot specification. The coordinator owns the optimizer and transaction boundary. Workers return gradient sums and shifted valid-target counts over a private route. Submission, scheduling, the training kernel, checkpoint initialization and export currently share assumptions about causal language models or LoRA. They remain unchanged during this phase.

- The proposed targets are 1.10× paired whole-job speedup for warm batch 1,024, 95% authenticated availability in scheduled windows, queue-start p95 within 60 minutes, and off-host restoration within 30 minutes. The historical 1.134× fixed-split result belongs to the RTX 5060 Ti/T4 experiment. The new baseline tests use one local GPU and cannot retest that profile.
- All 55 entries in the unmodified release checksum manifest verified. The seven installer checks, JavaScript check, ten elastic tests, selection fixture, 12 adaptive cases, three crash cases, FP64 parity, polling and historical replays passed.
- The pinned worker has a Docker-reported size of 4,019,771,396 bytes. The required base archive is 4,011,648,851 bytes, the Windows installer 11,104,256 bytes, and the Ubuntu installer 139,219 bytes. The reference Qwen and SmolLM2 model directories total 999,602,341 and 271,170,301 bytes. The workstation exposes one RTX 5060 Ti with 16,311 MiB. First-run Docker import peak and second-device performance remain unmeasured.

### Repeat the baseline

Run from the generalization worktree. Use fresh output directories. The release root signals which bytes to verify and which wheel the test client imports. The packaged test uses an installed Windows payload verified against the release executable. Run it in the notebook Python environment with the tested Transformers and PEFT dependencies.

```powershell
$release = 'C:/Users/Hank47/.codex/worktrees/se315-product-completion/pilot/dist/release-0.5.0'
$payload = "$env:LOCALAPPDATA/SE315/releases/C04E91F201C978321B4F6E45"
$qwen = 'C:/sem5/Cloud/Project5/pilot/artifacts'
$smol = 'C:/Users/Hank47/.codex/worktrees/se315-product-completion/pilot/dist/phase4-assets'
python verify_baseline_release.py $release
python verify_baseline_release.py $release --payload $payload --qwen-assets $qwen --smollm-assets $smol --output dist/baseline-new --restart --optimization auto
```

The packaged baseline verifies JSON and CSV reports, authorization, unique committed examples, adapter reload in a fresh process, queue cancellation through restart, and the Docker authority stop boundary. The Qwen stop trial injects delay so the boundary can be observed. That trial's elapsed time cannot support a speedup claim. The harness stores the exact recipe, dataset hash, checkpoint hash, timings and receipt summaries. Keep each checkpoint directory with its manifest and companion files. For comparisons, use the established partition reference tolerances of adapter absolute 2e-6 and relative 1e-3, and optimizer absolute 1e-6 and relative 1e-3. The packaged reload check requires absolute loss difference below 1e-4.

```powershell
foreach ($check in Get-ChildItem installer/check_*.py) {
    python -X utf8 $check.FullName
    if ($LASTEXITCODE) { throw "$($check.Name) failed" }
}
node --check installer/app.js
$src = (Get-Location).Path
$image = 'sha256:9cfa492a70ab7dfdae168bbedbf177fc2523920291ef5ab1fff064bb608624fa'
$fixture = 'C:/sem5/Cloud/Project5/pilot/artifacts/fixture'
$results = (New-Item -ItemType Directory -Path dist/regression-new).FullName
$script = 'set -e; python check_elastic.py; python check_execution.py > /results/selection.json; python adaptive_checks.py --root /tmp/adaptive --output /results/adaptive.json; python adaptive_crash_check.py --root /tmp/crash --output /results/crash.json; python checks.py parity --cache /fixture --precision fp64 --device cpu > /results/parity.json; python verify_worker_polling.py > /results/polling.json; python replay_elastic.py > /results/elastic-replay.json; python replay_execution.py > /results/scheduler-replay.json'
docker run --rm --pull never --network none --workdir /feature --mount "type=bind,source=$src,target=/feature,readonly" --mount "type=bind,source=$fixture,target=/fixture,readonly" --mount "type=bind,source=$results,target=/results" $image sh -c $script
```

The frozen Windows package completed the two-update Qwen trial through an actual controller and Docker authority stop after commit 1. It retained the same checkpoint and the queued cancellation, with 93 and 86 valid targets and independent reload loss 6.3281527. The injected-delay recovery trial took 160.594 seconds. SmolLM2 completed one eight-example update with Auto BF16 and microbatch 4 in 55.437 seconds, with 93 valid targets, 15.355 seconds calibration, 983,564,288 bytes peak reserved VRAM, and independent reload loss 5.1963167. This is a one-trial whole-job baseline, without a speedup claim. Both receipt replays reproduced the adapter and optimizer bit for bit. The frozen Ubuntu package also opened on WSL 26.04, retaining settings across upgrade and preserving state when the isolated shortcuts were removed.

The compact [reference record](verification/baseline-0.5.0.json) retains both configurations, checkpoint SQL layouts, input/model fingerprints, numerical gates and results. Full snapshots and inputs stay in ignored \`dist/baseline-packaged/\`. Phase 0 is recorded in the commit titled \`Freeze and reverify the SE-315 0.5.0 reference\`.


## Phase 1 — Physical validation drill

[Guest deployment and live evidence procedure](PHYSICAL_VALIDATION.md) includes protected pairing, installed-device capture, coordinator process identity, exact batch/receipt audit, and independent artifact reload. The recorder exports no pairing items, device UUIDs or app keys. The local scope was exercised against the packaged Windows controller and checkpoint from Phase 0.

Windows and WSL reported the same physical RTX 5060 Ti. No independent lender was available. The prepared AppSandbox lab's daemon was unreachable, and the Ubuntu WSL test instance did not have the pinned worker image preloaded. The WSL installer test and historical installed two-VM evidence remain distinct from fresh training evidence.

The fresh [shared CUDA replay](verification/shared-gpu-0.5.0.json) used two real GPU replicas with the 0.5.0 coordinator and local in-process receipt delivery inside Docker Desktop. Its split sequence was host-only, 4/4, recovered host-only, and 4/4 after re-entry and authority reopen. Four host and two guest receipts covered four batches and 358 valid targets. An abandoned receipt was removed and the obsolete guest receipt was rejected. The optimizer and adapter replayed bit for bit. Fresh-process held-out loss was 6.2801032. Peak reserved memory was 4,353,687,552 bytes. The 27.675-second trial and 1.676-second transition-to-commit time represent this controlled shared-GPU drill, without guest launcher onboarding, network overhead or independent scaling.

To reproduce the fallback, run `verify_shared_cuda.py /inputs /results/run` in the pinned image with `--gpus all --network none`. Mount this checkout at `/feature`, the Phase 0 Qwen submission directory at `/inputs`, the pinned Qwen model at `/inputs/model`, and a new writable results directory at `/results`. The verifier checks real GPU contributions, coverage, rejected obsolete work and exact replay. Use the prepared guest drill when a second physical device becomes available and revisit the physical gate in Phase 11.

Phase 1 is recorded in the commit titled `Record the physical validation procedure and shared CUDA recovery`.

## Phase 2 — Workload-independent execution

New notebook submissions pin `causal-lora-v1`. The [workload contract](WORKLOAD_CONTRACT.md) delegates batching, model and parameter state, gradient math, evaluation, artifact export, and the optimizer and learning-rate schedule to the workload. The coordinator still owns assignment, receipt validation, aggregate application, membership and transactional recovery. Scheduler work units have their own counter. The FP64 fixture verified an independent weighted work estimate, rejected substitution of work units for the receipt's weight, restored the learning rate and scheduler after reopen, and accepted the duplicate without a second update.

The regression suite in the pinned Linux worker passed 11 elasticity cases including the weighted fixture, 12 adaptive cases, three crash cases, the FP64 parity gate, selection, polling and historical replays. Windows installer checks and JavaScript syntax passed. A supplementary native Windows run of the Linux coordinator selection fixture hit SQLite WAL locking, and the same fixture passed in its supported Linux container. The Windows development launcher used the current checkout as its payload and the installed 0.5.0 Python runtime and worker image. Both jobs completed through the notebook client, HTTP worker and exported artifacts. Qwen recovered after the controller and Docker authority were killed after commit 1 and retained the cancelled queue entry. Its frozen and new fresh-process held-out loss was 6.3281526566. SmolLM2 selected BF16 and microbatch 4 and its fresh reload loss was 5.1963167191 on both runs. The current launcher trials took 168.391 s for injected-delay Qwen and 56.828 s for SmolLM2, versus 160.594 s and 55.437 s in the frozen trials. Each configuration was measured once and the Qwen run includes restart and injected delay. Treat these timings as regression checks without a throughput claim.

Run `verify_workload_contract.py /reference /inputs /results/run` in the pinned image with `--gpus all --network none` and `SE315_ROLLBACK_JOURNAL=1` when the output is on a Windows bind mount. As in Phase 1, mount this checkout at `/feature`, the exact submission at `/inputs`, the pinned model at `/inputs/model`, and a new writable directory at `/results`. Also mount the frozen model's job directory read-only at `/reference` to compare against its accepted receipts and adapter.

The [matched CUDA comparison](verification/workload-contract-v1.json) reproduced all three gradients, final trainable tensors, optimizer slots, PEFT weights and export loss exactly. Both allocation plans used the same example IDs, split and valid-target counts as the frozen jobs. An independent replay matched both new adapters and optimizer states bit for bit.

The final checkout also passed a repeat SmolLM2 launcher smoke and independent adapter reload after moving submitted weight validation into the workload and verifying the export module pin.

Phase 2 is recorded in the commit titled `Extract the versioned workload execution contract`.

## Phase 3 — Generic Hugging Face and LoRA

The notebook client exposes [generic causal training](GENERIC_CAUSAL.md) with an immutable Hub revision or local safetensors manifest. Model loading uses the installed Transformers and PEFT implementations. The next-token loss still assigns weight only to valid shifted labels. The controller and workers verify their pinned model files, program and tensor schema. The app exposes trainable parameters, parameter memory and the measured CUDA preflight peak. Optional numbered snapshots and evaluation records commit with the corresponding optimizer and scheduler update.

The CPU protocol suite, installer checks and notebook wheel content passed. Dataset checks exercised TXT, CSV, JSON and JSONL previews, tensor-valued tokenized examples, padding removal and a Qwen conversation mask. The initial GPT-2 CUDA run found that the pinned PEFT exporter omitted trained base-layer biases in the `lora_only` mode. The export now includes those biases in the standard PEFT safetensors file. Loading the corrected artifact against the unchanged base reproduced the stored evaluation at 6.8898763657. An independent CPU comparison of batch 3 against partitions 1 and 2 with row-seeded dropout had a maximum reduced-gradient difference of 7.45e-9.

The [three-architecture CUDA matrix](verification/generic-causal-v2.json) completed through the development Windows launcher using the pinned Linux worker. The GPT-2 Hub snapshot ran four updates through a coordinator and launcher restart, trained on masked CSV instructions with rows up to 251 tokens, and retained numbered checkpoint and evaluation snapshots at updates 2 and 4. Qwen2 and the Llama-based SmolLM2 ran as local safetensors directories with JSONL text. The matrix used batches 3 and 5 and LoRA ranks 1, 2 and 3. SmolLM2 also trained the requested layer normalization modules and all supported biases. All three exported adapters independently reloaded within the evaluation tolerance. These runs used a single physical GPU. The dataset implementation currently uses full updates for causal epochs.

Run `verify_generic_causal.py` against a development launcher payload built from the checkout and the pinned runtime. It accepts the reference Qwen and SmolLM2 asset roots, the GPT-2 Hub cache containing the exact documented revision, a sample JSONL file and a fresh output directory. It stops and restarts only its own GPT-2 controller and authority at the first committed update.

Phase 3 is recorded in the commit titled `Generalize Hugging Face causal LoRA submissions`.

## Phase 4 — General-purpose PyTorch execution

The [PyTorch API](PYTORCH_WORKLOAD.md) accepts trusted layer descriptions or supported torch modules, and supervised tensor and map-style datasets. It supports full trainable tensor snapshots, weighted mean and sum losses, global clipping, optimizer and scheduler state, complete epochs with partial updates, and safetensors model export. A custom project uses the same distributed protocol and requires each participating device owner to approve the reviewed source hash and exact worker image. Model source is validated before import. Documentation records the supported frozen BatchNorm and dropout semantics and the restrictions on mutable state and execution.

The [supervised verification](verification/torch-supervised-v1.json) checked three CPU cases against independent PyTorch loops. Cross-entropy/SGD, MSE/Adam and BCE-with-logits/AdamW covered weights, ignored labels, unequal 2/1 worker allocations and final 1-example updates, frozen BatchNorm statistics, clipping and reopen after every commit. They matched the reference parameters and the reloaded state within 1e-6 absolute and 1e-4 relative tolerance. The pinned Linux worker also passed the 11 elasticity, 12 adaptive and three crash cases, scheduler selection, FP64 parity and worker polling.

The Windows development launcher completed a trusted classifier and a separately approved custom regressor with batches 3, 3 and 1 on one RTX 5060 Ti. Both selected BF16 and reloaded their full safetensors state independently. The classifier's held-out reproduction yielded 0.7166641355 and the custom regressor's yielded 3.6466577053. Refusing approval and attempting to load tampered source both stopped before code execution in the dedicated approval drill. The approved CUDA case used the pinned Docker image with the documented capability and filesystem settings. Independent guest-owner approval and transport remain part of the later physical matrix.

Phase 4 is recorded in the commit titled `Add supervised PyTorch workloads and approved factories`.

## Phase 5 — Workload examples

The [workload examples](WORKLOAD_EXAMPLES.md) cover causal LoRA with supplied text, a full CNN on Fashion-MNIST, a configurable CSV regression MLP, and an approved custom oscillator model. Classification accuracy and regression MAE and RMSE now travel with the held-out evaluation into the dashboard. A headless Chrome session rendered the image accuracy and image work rate after reopening the completed vision job.

The verification matrix uses an actual single-GPU launcher run for inference and report checks, and an isolated two-replica CUDA run against a full CPU reference. The launcher runner kills its own worker and coordinator after update 1, then checks the retained state and reloads the exported model. In the shared-GPU run, the authority reopens with a pending receipt and the guest recomputes a deliberately discarded unsubmitted result. These runs exercise interruption and recovery on one GPU. They make no independent-device scaling claim.

The [completed matrix](verification/workload-examples.json) covers all four examples through both routes. Each launcher run resumed after update 1 and restored its exported artifact for independent evaluation. GPT-2 completed 3 updates over 12 examples and reloaded at loss 6.9270619. The CNN completed 8 updates over 384 examples and reached 39.06% on the 64-image test subset. The regression MLP completed 12 updates over 708 examples with normalized RMSE 0.7956634. The custom oscillator completed 12 updates over 159 examples with RMSE 0.6752610. Headless Chrome verified model-appropriate live report labels for all four runs. The two-replica CUDA and single-CPU comparison had a maximum gradient difference of 2.39e-7 across the matrix and a maximum parameter difference of 1.10e-7.

Use `verify_workload_examples.py launcher` for the controller checks with local dataset and development payload paths. Use its `compare` subcommand in the pinned CUDA image with a completed reference job and its staged submission mounted read-only. The reference artifact preserves the ordered examples, batch sizes, gradient weights, recovery checks and approved custom workload identity.

Phase 5 is recorded in the commit titled `Verify four end-to-end workload examples`.

## Phase 6 — Existing project integration

Project assessment reads a local Python script, notebook or bounded project tree. It identifies known Hugging Face Trainer and PyTorch patterns, reports dependencies to review and provides a drafted submission with hardware and sharing information. The launcher supports copying the draft, and the notebook API can write a separate new script. Pick This PC only to omit the shared endpoint even if an older route is stored. The [quickstart](QUICKSTART.md) connects assessment, the ready-to-run integration notebook, submission, monitoring and artifact reload.

The [integration verification](verification/project-integration.json) checked inert inspection, notebook imports across cells, Python script and directory discovery, unfamiliar dependencies, custom factory recognition and collision-safe draft saving. Headless Chrome rendered the framework, hardware requirements, sharing details and generated draft in the development launcher. A dedicated Jupyter kernel imported the built client wheel and ran the four code cells in the original integration notebook through eight CUDA updates, with the source notebook preserved byte for byte. It reloaded the exported model and obtained 0.527419 held-out loss on the two-example smoke dataset. The local-only run completed with a stale external endpoint configured in the notebook profile, confirming that the launcher ignored it.

Phase 6 is recorded in the commit titled `Assess existing projects and verify notebook integration`.

## Phase 7 — Workload-aware scheduling and performance

Admission now includes model and trainable sizes, encoded gradient traffic, input estimates and an allowance for CPU optimizer state. Device decisions use free VRAM, preflight reservations and compatible timing history. The tuner checks bounded batch candidates, reuses validated profiles, scales FP16 gradients, and falls back after overflow or CUDA allocation failure. Valid tokens still normalize the causal objective, while input tokens measure its scheduling work. Modern host workers can fetch verified input bundles. The pinned Linux selection, elasticity, supervised parity, historical selection and worker polling checks passed. An authenticated HTTP test verified two modern host updates using bundles.

The [benchmark report](PERFORMANCE.md) and [raw verification record](verification/scheduling-performance.json) include 36 paired trials at 10, 50 and 100 updates across cold and cached calibration for two payload sizes. The largest job at 100 updates achieved a cold median ratio of 0.986× and a cached median ratio of 1.096×. The four workload categories passed FP32, BF16 and FP16 quality checks. The paired loopback fetch median was 1.059 s for individual requests and 0.108 s for one bundle. The historical Qwen batch 1,024 and 2,048 replays took 57.96 s and 82.50 s, respectively, with both processes on one RTX 5060 Ti. An injected sustained slowdown shifted the guest from four to one example per update, and a real worker stop resumed the same assignment after 9.88 s. Independent GPUs and WAN conditions remain pending.

Phase 7 is recorded in the commit titled `Measure and improve workload-aware scheduling`.

## Phase 8 — Workload-aware dashboard

The existing dashboard displays validation and domain metrics, measured communication, gradient exchange, and device allocation. It includes a workload-specific integration draft, saved-run comparison, JSON and CSV reporting, model-folder retrieval and persisted cancellation history. It keeps the notebook queue and its resume flow.

The [dashboard trial](verification/dashboard.json) exercised idle configuration, active local training, a mixed queue, completed-run comparison and a failed setup in Chrome. The controller restart preserved queue order and cancellation. The vision and causal runs completed four and two CUDA updates respectively. Multi-worker allocation, departure and recovery were rendered using the recorded shared-GPU trial. Installer, queue and report checks passed.

Phase 8 is recorded in the commit titled `Generalize workload metrics and dashboard job management`.

## Phase 9 — Installation and storage

The Windows and Ubuntu installers can stage the application with `--install-only` or remove the matching release with `--uninstall`. The Windows launcher checks available space before extraction. Ubuntu checks the Python version. The asset downloader rejects partial paths outside its application cache. The disk panel reports the exact pinned image size, whether a runtime download is required, and the host and engine space budgets for cold import.

The [installation record](verification/installation-hardening.json) includes clean installs, upgrades from seeded 0.5.0 payloads, repeat Windows setup, startup, and scoped uninstall. Installed application payloads were 32,933,353 bytes on Windows and 570,718 bytes on Ubuntu WSL2. The Windows packaged guest reached pairing readiness after its Docker CUDA check. The existing 4,019,771,396-byte Docker image required no archive download. A machine without it needs the 4,011,648,851-byte verified archive. Reference model, dataset, and checkpoint sizes are recorded separately. Native Ubuntu and the peak disk usage of a fresh Docker import were unavailable in this trial.

Run `python verify_installation.py --help` for the isolated package test.

## Phase 10 — Cloud operations and recovery

The [operator guide](OPERATIONS.md) documents a persistent key, snapshots with SQLite's backup API, authenticated encryption, clean restoration, a scheduled authenticated health probe and queue reporting. The job report records successful compute, transfers, abandoned work, recovery intervals and observed attempt duration. Timing records identify missing GPU, network and billing measurements.

The [operations verification](verification/operations.json) used a fresh Windows package. A live snapshot recovered after the coordinator was killed. The first restored update committed in 24.02 s and the final weights matched the original run byte for byte. A modified archive was rejected. A synthetic four-update backup made a private Google Drive round trip, matched its original digest and restored on the source workstation into a new state directory. The local WAL test excluded an uncommitted update and scrubbed enrollment from the copy.

A five-job burst completed three jobs, retained one cancellation and reported one induced setup failure. Median start wait was 198.77 s, p95 was 265.47 s and peak depth was three. The measured run included recovery time and met the one-hour queue-start target for that workload. The 30-minute desktop observation returned 29 successful authenticated samples and one failed startup sample for 96.67% availability. It included a 24-update CUDA job. The result applies to this local pilot window. Independent machine recovery, wider service availability and actual financial consumption remain unverified.

Archive verification found two damaged bytes in a historical runtime copy. The [runtime recovery record](verification/runtime-archive-recovery.json) verifies a separate repaired copy against all 55 original release checksums. Historical files stayed in place.

Phase 10 is recorded in the commit titled `Verify encrypted recovery and pilot operations`.

## Phase 11 — Integrated package validation

The [verification matrix](INTEGRATED_VERIFICATION.md) and [machine-readable results](verification/integrated.json) cover fresh package and upgrade checks, Windows guest preflight, the protected Qwen and SmolLM2 paths, four generalized workloads, browser reports and wheel-based notebook execution. The four generalized jobs exported artifacts after a worker and coordinator restart. The notebook committed eight updates and Automatic selected the local host. The two-CUDA-replica controls on the same physical GPU matched a single CPU reference with maximum gradient and parameter differences of 2.39e-7 and 1.09e-7. The package-matched Qwen loopback run restarted the killed guest on the same assignment. Both roles contributed to two updates.

The packaged Ubuntu WSL2 app completed installation and upgrade, and the GPU was visible inside its test container. Its separate Docker engine failed the cold archive import with a content-store I/O error. Native Ubuntu and a current second physical GPU remain unavailable. The matrix identifies independently verified historical WAN and shared-GPU VM evidence by its original scope.

Phase 11 is recorded in the commit titled `Verify packaged workloads, replica parity and recovery`.

## Phase 12 — Local release and demonstration

The `0.6.0rc1` candidate contains Windows and Ubuntu installers, the notebook wheel, the exact pinned runtime archive and worker layer, product documentation, example data and scripts, a model export, benchmark and verification evidence, and SHA-256 checksums. The [demonstration runbook](DEMO_RUNBOOK.md) includes the five-minute independent-machine path and a recorded fallback with separate conclusions.

The [versioned package proof](verification/release-candidate.json) verifies installer and client hashes, package payload parity with the integrated build, clean Windows setup and upgrade, the reference Qwen and SmolLM2 runs, a generic adapter export, an included full-model CNN export, and a fresh recovery and queue drill. The candidate restored its first new CUDA commit in 23.70 s and had a p95 start wait of 229.33 s in the five-job burst. The local release remains a candidate pending independent physical-machine enrollment and native Ubuntu testing.

Phase 12 is recorded in the commit titled `Package SE-315 0.6.0rc1 with reproducible demonstrations`.

### Post-package Ubuntu recheck

The older Ubuntu WSL2 test instance still returned filesystem I/O errors. A fresh Ubuntu 26.04 WSL2 instance with a separate Docker engine installed the exact 0.6.0rc1 package, imported the verified worker from a cold image store, and ran a supervised CUDA job through export and fresh-process inference. Import took 83.89 s after archive hashing. See the [recheck measurements](verification/ubuntu-cold-recheck.json). The fresh instance uses the same physical RTX 5060 Ti as the Windows host.

The physical validation drill now ships with both the release checksum verifier and checkpoint replay. The documented replay command rebuilt the packaged candidate's Qwen adapter and optimizer bit for bit from its two accepted local receipts. The independent-machine gate remains open.

An isolated Ubuntu WSL2 account ran the original 0.5.0 installer, the 0.6.0rc1 installer, and the original installer again. The active entry point matched each version, and both installed release folders and the saved-state fixture were preserved.
