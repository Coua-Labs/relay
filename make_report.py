"""Render the handoff exclusively from saved measurements; never fill unknown values."""
import json
from pathlib import Path
import statistics
import subprocess


def read(name):
    return json.loads((Path('evidence')/name).read_text(encoding='utf-8-sig'))


def lines(name):
    return [json.loads(x) for x in (Path('evidence')/name).read_text().splitlines()]


if __name__=='__main__':
    evidence=Path('evidence')
    image=read('image.json'); smoke=read('image-smoke.json'); manifest=read('manifest.json')
    integration=read('integration.json'); trajectory=read('qwen-trajectory.json')
    baseline=read('benchmark/summary.json')
    cold=read('cold-guest-join.json');warm=read('warm-guest-join.json')
    commits=lines('warm-commits.jsonl')
    onboarding=[]
    for label,record,start_step in [('cold',cold,0),('warm',warm,3)]:
        commit=next(x for x in commits if x['step']==start_step)
        onboarding.append({'phase':label,'ready_seconds':record['ready_seconds'],
            'invite_to_first_commit_seconds':commit['commit_ack_unix']-record['invite_start_unix'],
            'bounded_join_wall_seconds':record['wall_seconds'],'content_bytes':record['content_bytes'],
            'image_already_loaded':record['image_already_loaded'],
            'scope':'local loopback through Docker Desktop; one shared GPU/daemon; not WAN'})
    (evidence/'onboarding-summary.json').write_text(json.dumps(onboarding,indent=2)+'\n')
    blocks=baseline['blocks']
    source=manifest['source']
    batch8_failed=read('qwen-parity-batch8-failed.json')
    fp64_short=read('qwen-parity-fp64-short-diagnostic.json')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    rows=[]
    for name in ['cpu-parity.json','gpu-parity.json','qwen-parity.json']:
        p=read(name);g=p['gradients'];d=p['parameter_deltas']
        rows.append(f"| {p['workload']} / {p['device']} / {p['precision']} | {p['valid_targets']} | {g['max_abs']:.12g} / {g['max_relative_l2']:.12g} | {d['max_abs']:.12g} / {d['max_relative_l2']:.12g} | {g['atol']:g}, {g['rtol']:g} | {'PASS' if p['pass'] else 'FAIL'} |")
    numeric='\n'.join(rows)
    trials='\n'.join(f"| {b['block']+1} | {b['valid_targets_per_second']:.3f} | {b['median_step_seconds']:.6f} | {b['p95_step_seconds']:.6f} | {b['fixed_work_35_updates_seconds']:.3f} | {b['initial_validation_loss']:.9f} → {b['final_validation_loss']:.9f} |" for b in blocks)
    onboarding_table='\n'.join(f"| {o['phase']} | {o['ready_seconds']:.3f} | {o['invite_to_first_commit_seconds']:.3f} | {o['bounded_join_wall_seconds']:.3f} | {json.dumps(o['content_bytes'])} |" for o in onboarding)
    payload=commits[-1]
    median_tps=statistics.median(b['valid_targets_per_second'] for b in blocks)
    median_step=statistics.median(b['median_step_seconds'] for b in blocks)
    text=f'''# SE-315 pilot evidence handoff — 10 November 2026

**Verdict: local pilot verified.** This verifies one Windows host, a CPU-only optimizer/coordinator, and two independent Docker GPU worker processes on the **same actual RTX 5060 Ti**. It does not establish two-computer or WAN operation. Guest hardware is being arranged; P3 and the two-GPU portions of P4 are deferred at the owner's request. Functionality passed locally. **No distributed speedup is claimed.**

## P0–P4 status

| Stage | Status and observed result | Topology | Evidence (relative to pilot repository) |
|---|---|---|---|
| P0 inventory | Host PASS; guest PENDING. Windows 11 Pro 10.0.26200; Ubuntu 24.04.4 WSL2; RTX 5060 Ti, 16,311 MiB, driver 616.92; Docker client/server 29.6.1 linux/amd64. Real FP32 Qwen forward/backward passed in the exact worker image. Tailscale absent. | One accessible PC | `evidence/inventory.json`, `evidence/image-smoke.json`, `evidence/deps-build.log` |
| P1 numerical parity | PASS for the operational microbatch: CPU FP64 SGD, GPU FP32 fixture SGD, and GPU FP32 Qwen LoRA SGD with matched microbatch 1. Qwen batch-8 versus microbatch-1 check FAILED the original tolerance; preserved separately. Unequal shifted targets under 4+4 examples; tolerances unchanged. | CPU/GPU on host, split sums versus concatenated global batch | `evidence/cpu-parity.json`, `evidence/gpu-parity.json`, `evidence/qwen-parity.json` |
| P2 local integration | PASS: six HTTP fault scenarios with FP64 fixture AdamW; exact final adapters and optimizer moments versus clean run. Real Qwen 4+4 workers committed steps 0–5; warm resume retained state; trajectory passed single-worker reference. Auth/shard isolation and corrupted-cache repair passed. | Separate coordinator + two actual GPU containers on one host; independent caches | `evidence/integration.json`, `evidence/qwen-trajectory.json`, `evidence/warm-commits.jsonl`, `evidence/artifact-auth-checks.json`, `evidence/corrupt-repair-guest-join.json` |
| P3 cross-network onboarding | PENDING. No second computer/network or private HTTPS endpoint tested. Local cold/warm paths measured below, including an absent worker image and verified archive load. | Local emulation only | `evidence/onboarding-summary.json`, `evidence/local-demo-scope.json`, `GUEST_HANDOFF.md` |
| P4 performance | PARTIAL: host-alone real LoRA baseline completed, 3 × (5 warm-up + 30 measured updates). Guest-alone and distributed matched blocks PENDING. | One actual GPU; no peer/network in baseline | `evidence/benchmark/summary.json`, `evidence/benchmark/host-solo-block-{{0,1,2}}.jsonl` |

## Numeric gates and recovery

Gradient and delta columns show maximum absolute error / maximum per-tensor relative L2 error. Full tensor names/errors are in the JSON files; no failing tensor was suppressed.

| Check | Host/guest valid targets | Gradient errors | SGD parameter-delta errors | atol, rtol | Result |
|---|---|---|---|---|---|
{numeric}

The initial full-length Qwen FP32 comparison with reference microbatch 8 versus split microbatch 1 **failed** for `base_model.model.model.layers.16.self_attn.v_proj.lora_B.default.weight`: max absolute gradient error {batch8_failed['gradients']['max_abs']:.12g}, relative L2 {batch8_failed['gradients']['max_relative_l2']:.12g}; parameter deltas passed. This result remains in `evidence/qwen-parity-batch8-failed.json`. It is not counted as a pass. A separate 32-token Qwen FP64 batch-8-versus-1 diagnostic passed with max gradient error {fp64_short['gradients']['max_abs']:.12g} (`evidence/qwen-parity-fp64-short-diagnostic.json`), supporting batch-shape FP32 sensitivity. It is a shorter diagnostic, not the 128-token workload. The full 128-token FP64 investigation was stopped after reaching about 15.9 GB GPU resident memory without producing a result. Operational Qwen parity keeps 128 tokens and both reference and workers at microbatch 1, with the original FP32 tolerances. This is an explicit restriction of the verified configuration, not a tolerance change.

Smallest preserved batch-shape failure reproduction (proposed replay, from the pilot repository; expected exit 1):

```powershell
$pilotImage = (Get-Content evidence/image.json -Raw | ConvertFrom-Json).image_id
docker run --rm --gpus all --mount "type=bind,source=$PWD/artifacts,target=/large" $pilotImage python checks.py parity --cache /large/qwen --workload qwen --precision fp32 --device cuda --reference-microbatch 8
```

CPU P1 used a single deterministic FP64 SGD update. The CPU/fixture reference used microbatch eight; the operational Qwen reference processes the concatenated eight-example list with microbatch one, matching the workers. Initial weights and masks are identical. GPU used FP32, deterministic kernels, eager attention, TF32 off, dropout zero and eval mode with autograd enabled. The Qwen parity check masks every third eligible guest label to exercise unequal counts; the real throughput workload uses unmasked 128-token windows. Loss sums use shifted labels and exclude -100. Both sums are divided once by the global valid-target count.

Fault scenarios: clean; duplicate/stale/conflicting payloads; guest killed after its first microbatch backward; host restart with one pending receipt; process death before SQL COMMIT; process death after SQL COMMIT but before acknowledgement. Every final commit list was `[0, 1, 2]`, every fault's final adapter max absolute error was **0**, and AdamW moment/step tensors matched exactly. Before-commit recovery observed step 0 with both receipts pending, then replay committed only step 0 once; after-commit recovery observed `[0]` and duplicate replay left `[0]`. The three-update concatenated AdamW reference also passed (max absolute parameter error {integration['concatenated_reference']['max_abs']:.12g}).

Real LoRA cold join committed `[0, 1, 2]`; warm host restart/rejoin continued `[0, 1, 2, 3, 4, 5]`. The six-update real trajectory's maximum absolute final-parameter error was {trajectory['comparison']['max_abs']:.12g}, maximum per-tensor relative L2 {trajectory['comparison']['max_relative_l2']:.12g}, at atol 1e-5 / rtol 1e-4. Its single-worker reference accumulates the same eight examples with microbatch 1; the separate fixture P1 reference uses concatenated microbatch 8; operational Qwen P1 uses microbatch 1.

## Measured local onboarding and traffic

| Phase | Ready seconds | Invite to first correct commit seconds | Join wall seconds (3 updates) | Downloaded content bytes by class |
|---|---|---|---|---|
{onboarding_table}

Cold means a new guest content cache and the expected worker image absent from Docker's image store. The compressed archive was fetched over the local authenticated artifact service, checked, loaded and inspected by full image ID. **The shared daemon's dependency/base layers were already cached.** This is not a fresh guest installation or WAN cold-start result. The host's cache/prerequisite preflight happened before the invite interval and is recorded in `evidence/host-prerequisite-host-join.json`. The warm interval includes a fresh worker process and CUDA preflight, with unchanged content; all image/model/tokenizer/dataset content bytes were zero. Ready and total wall durations use the launcher monotonic clock; invite-to-first-commit is derived from local Windows/WSL epoch timestamps. Neither interval measures owner hands-on WAN setup. Local runs were automated after implementation; real owner intervention count and WAN prerequisite/hands-on time remain unmeasured.

At the real job's step {payload['step']}, the serialized adapter was **{payload['adapter_bytes']:,} bytes** and the two gradient payloads totaled **{payload['gradient_bytes']:,} bytes**. Each worker receives the adapter and uploads its own gradient sum. Worker JSONL records cumulative raw adapter/gradient bytes, control JSON bytes, and HTTP body bytes separately. Base64 expansion is included in HTTP body bytes, not raw safetensors sizes. HTTP headers/TLS/IP overhead and two-direction WAN bandwidth are not measured. `artifact_checks` records each file's bytes, cache hit and elapsed checksum/download time. A deliberately corrupted guest shard was detected and repaired; this is a separate check, not the unchanged warm run.

No actual WAN route, direct/relayed path, upload/download bandwidth, fixed-work cold/warm two-GPU duration or hardware-dependent break-even is available. The measured payload sizes and host timing are inputs for that next experiment; contended one-GPU clients are not substitutes for guest compute timing.

## Real workload and host baseline

Qwen/Qwen2.5-0.5B **base**, model/tokenizer commit `{source['model_revision']}`. Salesforce/wikitext `wikitext-2-raw-v1`, commit `{source['dataset_revision']}`. Preprocessing: original row order joined by newline, no special tokens, independently pack train and validation into nonoverlapping 128-token windows, discard tails, keep first 1,024 train and 64 validation windows. Stable IDs contain dataset commit, split and window number; even and odd train windows are disjoint worker pools; validation IDs are disjoint. Full batches wrap deterministically with no shuffle; all measured runs stay within the selected first pass. Tokenizer/preparation versions and source parquet hashes are recorded in the manifest/source metadata. The tokenizer's long-sequence warning during host preprocessing concerns the pre-windowing token stream; only 128-token windows are passed to the model.

Seed 315; FP32; LoRA rank 4 on q_proj/v_proj, alpha 8, dropout 0, no trainable bias; **{smoke['trainable_parameters']:,} trainable parameters**. Global batch 8; local microbatch 1; distributed split 4+4 examples. CPU-authoritative AdamW lr 1e-4, zero weight decay, no clipping or scheduler. Baseline adapter and optimizer reset each block; identical batch membership and validation set. Each block trains 35 updates ({blocks[0]['total_training_targets']:,} valid targets); 30 measured updates cover {blocks[0]['measured_valid_targets']:,} targets. Validation has {blocks[0]['validation_targets']:,} targets. Fixture results are engineering checks and do not replace these real-model measurements.

| Host-only trial | Valid targets/s | Median step s | p95 step s | Fixed 35-update wall s | Held-out loss before → after |
|---|---|---|---|---|---|
{trials}

Median across trial throughputs: **{median_tps:.3f} valid targets/s**; median of trial step medians: **{median_step:.6f} s**. These are host-alone observations, not speedup results. Per-update data, example IDs, loss sums, compute including gradient device-to-host copies, adapter host-to-device copies and CPU optimizer time are in the trial JSONL files. The baseline's network/peer-wait bytes and time are zero by topology. Fixed 35-update wall includes raw metrics serialization; validation/model construction are excluded. Model files were already in persistent caches; a full fresh-host training startup was not timed. No guest mode order or faster-solo reference can be determined until guest hardware exists. Three repeated short blocks do not establish general convergence or statistical quality gains.

## Immutable runtime, locations and replay

Repository: `C:\\sem5\\Cloud\\Project5\\pilot`. Implementation snapshot commit: `{commit}` (later evidence-only commits may follow).

* Full worker image ID: `{image['image_id']}`; platform `{image['platform']}`.
* Archive: `C:\\sem5\\Cloud\\Project5\\pilot\\artifacts\\worker.tar.gz`; SHA-256 `{image['archive_sha256']}`; {image['archive_bytes']:,} compressed bytes; one export, {image['export_seconds']:.3f} seconds. `evidence/image.json` records the image size and export parameters.
* Pinned base: `python:3.11.12-slim-bookworm@sha256:dbf1de478a55d6763afaa39c2f3d7b54b25230614980276de5cacdde79529d0c`. Torch 2.7.1+cu128, Transformers 4.51.3, PEFT 0.15.2; all resolved versions in `requirements.lock` and inside `/requirements.resolved.txt`. Runtime package check: `evidence/pip-check.log`.
* Manifest including all model/tokenizer file SHA-256s, shard hashes/sizes and training configuration: `evidence/manifest.json`; cold and warm bounded-job versions: `evidence/manifest-cold.json`, `evidence/manifest-warm.json`.
* Sanitized inventory: `evidence/inventory.json`. Code: `train.py`, `session.py`, `worker.py`, `launcher.py`, `prepare.py`. Source digests: `evidence/source-hashes.json`.
* Numerical comparisons: `evidence/*parity.json`, `evidence/integration.json`, `evidence/qwen-trajectory.json`. Structured receipts and authoritative checkpoint/optimizer/cursor live in `C:\\sem5\\Cloud\\Project5\\pilot\\artifacts\\jobs\\qwen-local-v1\\state.sqlite`; do not share the adjacent local secret files.
* Raw structured per-step logs: `evidence/*-worker.jsonl`, `evidence/*-commits.jsonl`, `evidence/benchmark/*.jsonl`. Join/artifact timings: `evidence/*-join.json`, `evidence/onboarding-summary.json`.
* Pilot report: `PILOT_REPORT.md`; owner commands and sanitized return files: `GUEST_HANDOFF.md`; replay commands: `README.md`.

**Actually executed:** `python run_gates.py --image FULL_IMAGE_ID` (expanded exact Docker commands and exits in `evidence/gate-commands.jsonl`); `python export_image.py --output C:\\sem5\\Cloud\\Project5\\pilot\\artifacts\\worker.tar.gz`; `python local_demo.py --root C:\\sem5\\Cloud\\Project5\\pilot\\artifacts --image-id FULL_IMAGE_ID`; and the three-block `benchmark.py` invocation recorded in `evidence/executed-commands.json`. Substitute the full ID printed above. The gates ran before benchmarks. The local demo includes real create/join/status/restart/resume paths, archive loading, authorization and cache repair.

**Proposed replay, not a second execution claim:** from the repository, load the archive, then run the numerical, fresh-job create/join/status/resume and benchmark commands in `README.md`. Fault roots/job names must be new. Guest commands in `GUEST_HANDOFF.md` are proposed and have not run on a second computer.

## Recoverable issues and remaining action

The first native Windows Qwen precheck failed with `ImportError: Found an incompatible version of torchao. Found version 0.1, but only versions above 0.4.0 are supported`. Reproduction: `python checks.py parity --cache C:\\sem5\\Cloud\\Project5\\pilot\\artifacts\\qwen --workload qwen --precision fp32 --device cuda` in the existing global Windows environment. This was fixed for the pilot by using the isolated pinned container, without changing the global installation; see `evidence/preimage-qwen-parity.log` and the passing final image results. A Windows symlink privilege failure in a preliminary fixture check was fixed by local location records; the rerun passed. No numerical tolerance was widened. Preliminary errors/logs are retained and are not counted as final gates.

The first dependency-image export filled C: and failed during unpack (`evidence/deps-build.log`). The owner freed space, all pilot artifacts were moved from D: into this repository's ignored `artifacts/` directory as requested, Docker's stuck backend was restarted, and the image was recovered and verified. Two pre-existing EAACA containers were stopped with explicit owner authorization before benchmarks; their images and data were preserved. Pilot coordinator/worker/benchmark containers exit at completion; immutable artifacts, raw evidence and resumable state are retained on C:. The eager-attention warning is preserved in raw logs: the pinned model has `use_sliding_window=false`, and all operational sequences are 128 tokens, below its 32,768-token window setting; all references and modes use the same eager attention implementation.

**Single next action for the planning agent:** review and accept the local evidence, then issue the scoped P3 assignment using `GUEST_HANDOFF.md` once the trusted guest is ready. **Needed from the owner:** a second accessible NVIDIA GPU computer on a genuinely different network, its owner to execute the handoff/inventory, and owner Tailscale login/HTTPS/device-sharing/policy setup. Hardware and route remain unknown. No paid service is required. This assignment stops at the evidence handoff.
'''
    Path('PILOT_REPORT.md').write_text(text,encoding='utf-8')
    print('Wrote PILOT_REPORT.md and evidence/onboarding-summary.json from saved measurements.')
