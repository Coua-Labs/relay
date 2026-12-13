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
