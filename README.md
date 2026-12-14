# SE-315 GPU Pool

SE-315 is a self-hosted training utility for a student lab or small team with NVIDIA GPUs. It submits supported LoRA workloads from Python, pairs trusted lenders over a private network, and chooses whether a shared job is expected to finish sooner. Each GPU needs enough VRAM for its own model replica.

**Track A, Solutions for Cloud.** The project demonstrates pooling, provisioning, scheduling heterogeneous devices, elastic membership, checkpoint recovery, and measurement of resource usage. It provides an installable app, notebook client, and worker runtime.

- [Install and train](QUICKSTART.md) with the example script, notebook and dataset.
- [Run the workload examples](WORKLOAD_EXAMPLES.md) for language, vision, tabular regression and custom PyTorch training.
- [Understand the architecture](ARCHITECTURE.md) and [supported model and dataset settings](COMPATIBILITY.md).
- [Read release notes](RELEASE_NOTES.md), [final verification](FINAL_VERIFICATION.md) and the [five-minute demo runbook](DEMO_RUNBOOK.md).
- [Follow the engineering and benchmark record](PRODUCT_COMPLETION.md).

The Windows package and Ubuntu launcher were exercised in their documented environments. The final Windows candidate trained Qwen and SmolLM2 and recovered one Qwen job after a hard stop. The final independent-GPU and WAN runs remain pending. The historical RTX 5060 Ti and Colab T4 result was 1.134× median on the nominated fixed-split warm batch-1024 workload. See the [course submission](submission/SE315-Report.md) for conditions and other profiles.

## Historical pilot commands

Use [Train on this PC](TRAIN_ON_THIS_PC.md) for a single local GPU worker and the same CPU optimizer. The solo command uses the pinned compatibility image through Docker Desktop.

The [course submission](submission/README.md) contains the final report, slides and offline replay. The independent Windows guest test is an optional follow-up. Its [host checklist](FRIEND_HOST_CHECKLIST.md) and [guest instructions](FRIEND_README.md) use the verified Windows launcher.

A host CPU process owns an optimizer and SQLite checkpoint. Workers hold a frozen model and a trainable adapter, pull disjoint example assignments (equal halves in the baseline), and upload safetensors gradient **sums** plus shifted valid target counts. The host divides by the global count once and commits once. A receipt key is `(job, step, version, assignment)`; conflicting payload digests are rejected. Incomplete steps retain their version and persist receipts. Workers never own an optimizer.

This is a bounded trusted-user pilot. The `feature/adaptive-scheduling` branch adds an optional measured-rate scheduler and one-batch input prefetch; `main` preserves the verified equal-split baseline. SQLite is on the host local disk with `WAL` and `synchronous=FULL`; it is not on a network filesystem. Local hardware stays on Windows/Docker Desktop/WSL2. Large source files, immutable model snapshots, archives, state and independent worker caches are at `C:\sem5\Cloud\Project5\pilot\artifacts`. They are outside Git and outside the image. Code and sanitized evidence live in this directory.

Read `PILOT_REPORT.md` for observed outcomes and exact artifact IDs. Read `GUEST_HANDOFF.md` for the deferred owner/network action. No second-machine result is implied by local two-container runs.

For the new P3 host preparation, read `P3_HOST_REPORT.md`. The friend uses `dist/se315-friend.zip`: open Join.cmd and paste one private invite. No Python/Git/pip setup is needed on the guest. `p3_host.py` provides fresh-job creation, status, resume and guest-only preload packaging; `HOST_NETWORK_SETUP.cmd` finishes owner Tailscale setup locally. The guest phase remains deferred until the owner says the second machine is available. The legacy numerical and baseline replay commands below are preserved.

## Adaptive branch

Read [ADAPTIVE_REPORT.md](ADAPTIVE_REPORT.md) for measured scope, limits and exact replay commands. Normal creation accepts `--policy equal|adaptive --global-batch 8|32|64 --prefetch off|on --workers host,guest`. Defaults are equal, batch 8, prefetch off. Both worker and reference use FP32/microbatch 1; only the host CPU steps AdamW. For example (proposed fresh replay):

```powershell
python p3_host.py create --name review-replay-new --steps 6 --policy adaptive --global-batch 32 --prefetch off
python p3_host.py status --name review-replay-new
# After local Tailscale sign-in / HTTPS approval:
python p3_network.py --name review-replay-new
```

The private invites are under `private/p3/`. Run Join.cmd and paste one invite per worker. No training command is needed on the guest. Schema-2 workers download only current/one-tentative-assignment training objects; cached data grants no permission to train. Validation and raw host shards are inaccessible. The active worker list is fixed for a bounded job: a disconnect waits/retries its durable plan, rather than silently removing its examples.

The adaptive image/archive is identified in `evidence/adaptive/image.json`; the baseline record `evidence/image.json` and archive `artifacts/worker.tar.gz` are retained. `git switch main` restores baseline launchers/source. Stop feature sessions first; use their own image and job state for resume. Do not mix schema-2 state with a baseline authority. Neither branch requires force pushes, model downloads on every join, or clearing Docker data.

## Replay numerical gates in PowerShell

Run from this directory. Obtain the image ID from `evidence/image.json`; the archive is already exported and `docker image load --input C:\sem5\Cloud\Project5\pilot\artifacts\worker.tar.gz` restores it without rebuilding. `checks.py` runs inside that image.

```powershell
$pilotImage = (Get-Content evidence/image.json -Raw | ConvertFrom-Json).image_id
docker image load --input C:\sem5\Cloud\Project5\pilot\artifacts\worker.tar.gz
docker run --rm --gpus all --mount type=bind,source=C:\sem5\Cloud\Project5\pilot\artifacts,target=/large --mount "type=bind,source=$PWD\evidence,target=/evidence" $pilotImage python checks.py smoke --cache /large/qwen --workload qwen --output /evidence/image-smoke-replay.json
docker run --rm --mount type=bind,source=C:\sem5\Cloud\Project5\pilot\artifacts,target=/large $pilotImage python checks.py parity --cache /large/fixture --precision fp64 --device cpu
docker run --rm --gpus all --mount type=bind,source=C:\sem5\Cloud\Project5\pilot\artifacts,target=/large $pilotImage python checks.py parity --cache /large/fixture --precision fp32 --device cuda
docker run --rm --gpus all --mount type=bind,source=C:\sem5\Cloud\Project5\pilot\artifacts,target=/large $pilotImage python checks.py parity --cache /large/qwen --workload qwen --precision fp32 --device cuda --reference-microbatch 1
docker run --rm --mount type=bind,source=C:\sem5\Cloud\Project5\pilot\artifacts,target=/large --mount "type=bind,source=$PWD\evidence,target=/evidence" $pilotImage python integration.py --root /large/faults-replay-UNIQUE --artifacts /large/fixture --archive /large/worker.tar.gz --image-id $pilotImage --output /evidence/integration-replay.json
```

Fault run roots must be new; existing job state is never overwritten. The suite uses CPU FP64 AdamW with actual HTTP and killed coordinator/guest processes; its independent concatenated reference is separate from the FP64 SGD P1 check. `private/preimage-archive-placeholder` is used only during development; final production manifest/archive IDs are in evidence.

## Create, join, status, resume

The following is a **proposed fresh-job replay**, using the already measured workload and image. Replace `qwen-replay-UNIQUE` with a new name. Creation and service use the same immutable image. No GPU flag is given to the CPU coordinator.

```powershell
docker run --rm --mount type=bind,source=C:\sem5\Cloud\Project5\pilot\artifacts,target=/large $pilotImage python session.py create --root /large/jobs/qwen-replay-UNIQUE --artifacts /large/qwen --archive /large/worker.tar.gz --image-id $pilotImage --workload qwen --steps 6
docker run -d --name se315-pilot-authority -p 127.0.0.1:8765:8765 --mount type=bind,source=C:\sem5\Cloud\Project5\pilot\artifacts,target=/large $pilotImage python session.py resume --root /large/jobs/qwen-replay-UNIQUE
```

Privately extract the two role tokens into local files; do not print them:

```powershell
python -c "import json; from pathlib import Path; d=json.loads(Path('C:/sem5/Cloud/Project5/pilot/artifacts/jobs/qwen-replay-UNIQUE/secrets.json').read_text()); Path('private').mkdir(exist_ok=True); [(Path('private')/(r+'.token')).write_text(t) for r,t in d.items()]"
```

In separate host terminals, for a **local two-client replay**:

```powershell
python launcher.py join --url http://127.0.0.1:8765 --worker-url http://host.docker.internal:8765 --token-file private/host.token --cache C:\sem5\Cloud\Project5\pilot\artifacts\host-cache-qwen --role host --local-test --log host-replay-join.json
python launcher.py join --url http://127.0.0.1:8765 --worker-url http://host.docker.internal:8765 --token-file private/guest.token --cache C:\sem5\Cloud\Project5\pilot\artifacts\guest-cache-qwen --role guest --local-test --log guest-replay-join.json
docker run --rm --mount type=bind,source=C:\sem5\Cloud\Project5\pilot\artifacts,target=/large $pilotImage python session.py status --root /large/jobs/qwen-replay-UNIQUE
docker stop se315-pilot-authority
docker start se315-pilot-authority
```

`resume` reopens checkpoint, optimizer, cursor, immutable receipts and commit IDs from SQLite. Restarting an already completed bounded job does no more training. To extend the job, stop the authority, increase only `training.max_steps` in its local manifest, then restart. Retain both manifest versions. Run the same launchers to rejoin. This explicit manual extension is the pilot's resume interface.

For WAN use the private Tailscale HTTPS URL in both launchers, omit `--local-test` and `--worker-url`, and follow `GUEST_HANDOFF.md`. Local HTTP has an explicit opt-in and is only used through Docker Desktop's local route.

## Baseline replay

```powershell
docker run --rm --gpus all --mount type=bind,source=C:\sem5\Cloud\Project5\pilot\artifacts,target=/large --mount "type=bind,source=$PWD\evidence,target=/evidence" $pilotImage python benchmark.py --cache /large/qwen --output /evidence/benchmark-replay --blocks 3 --warmup 5 --measured 30
```

Run GPU gates and the benchmark sequentially with no other pilot GPU containers. The host-only benchmark has no network peers: its zero network/wait fields apply to this mode only. CPU optimizer time and device copies are included in step timing; model construction, validation and prerequisite setup are separate. The 35-update fixed-work wall also includes per-step metrics serialization. Cold and warm onboarding times in the report are measured local integration results and must not be added to a distributed benchmark that has not run.

## Build and preparation

The measured archive is the authoritative portable runtime. `Dockerfile.deps` records the pinned Python base digest and direct versions. `requirements.lock` records all resolved Python versions from the built runtime; `Dockerfile.rebuild` replays that lock. Container IDs can change on a rebuild, so create a fresh manifest/archive for a rebuilt image. The archive exporter refuses to overwrite an existing export.

`prepare.py qwen` is a **host-only online** preparation script, using host `huggingface_hub`, `transformers` and `pyarrow`. It records the resolved source commits before downloading and tokenizes once; the runtime is offline. Reuse the recorded snapshots/shards for exact replay. A fresh preparation resolves current source HEADs and is a new data preparation, so retain its own `source.json`. Qwen and WikiText references/licenses are preserved in their downloaded model/dataset cards.

To reconstruct the pinned source preparation into a fresh directory, pass `--model-revision 060db6499f32faf8b98477b0a26969ef7d8b9987 --data-revision b08601e04326c79dfdd32d625aee71d232d685c3` to `prepare.py qwen --root NEW_DIRECTORY`. The measured shards were tokenized with host Transformers 5.2.0; preparation package versions are recorded in `source.json`. Compare every output shard hash against the existing manifest before considering a reconstruction identical.

The initial full-length Qwen FP32 check with a microbatch-8 reference versus microbatch-1 workers exceeded the unchanged tolerance in one tensor. Its failing JSON is retained. The operational Qwen parity replay above uses microbatch 1 in the reference too, with the same concatenated eight-example global batch. The fixture still compares a physical microbatch 8 against split microbatch 1. A shorter FP64 Qwen diagnostic is supporting evidence about batch-shape sensitivity; it is not the operational workload. See the report for its errors and scope.

To reproduce that remaining batch-shape limitation, use the Qwen parity command above with `--reference-microbatch 8` (expected exit 1). To replay the shorter high-precision diagnostic, use `--precision fp64 --reference-microbatch 8 --truncate-to 32`; this is not the 128-token workload.

Credentials remain in ignored `private/` files and outside-repo job directories. Evidence must never include `secrets.json`, `.token`, `.env`, device names, private addresses or HTTPS invites. The guest sees only its assigned shard, snapshot and runtime archive; artifact requests for host or validation shards are denied.
