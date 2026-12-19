# Executed commands and replay — final runtime

Run from `C:\sem5\Cloud\Project5\pilot`. These are the substantive commands actually executed (mounts are factored into variables below; original output was redirected to `evidence/adaptive/*.log`). Replay with NEW output/run/job names; existing state is intentionally not overwritten. Cold WAN/real guest commands are explicitly proposed at the end.

Publication before engineering:

```powershell
git status --short
git branch --show-current
git rev-parse HEAD
git remote -v
gh api user --jq .login
gh repo view crankysmh47/distributed-gpu-finetuning --json url,isPrivate,defaultBranchRef
git push origin HEAD:refs/heads/main
git switch -c feature/adaptive-scheduling
git ls-remote origin refs/heads/main
```

Entry was clean on master at 291606ef0f65dd4240644db4db6d454b813564f5, with no remotes. No existing project repository was found. A private personal repository was created under crankysmh47, verified private before the first push, and main became its default branch. No unrelated history/remote or visibility was changed. The six-commit, 207-blob history audit is publication-audit.json. Feature publication uses `git push -u origin feature/adaptive-scheduling`, without force; verified final SHAs are in the handoff.

Final image, export and numerical/protocol checks:

```powershell
docker build -f Dockerfile.adaptive -t se315-adaptive-final:20261115 .
python export_image.py --image se315-adaptive-final:20261115 --output artifacts/adaptive-worker-final.tar.gz --record evidence/adaptive/image.json
docker image load --input artifacts/adaptive-worker-final.tar.gz
python verify_release.py
$adaptiveImage = 'sha256:06e731c0ec754ba6deab5da1d5496278d0f2f109214d7907ff4db168c59cea8d'
$mounts = @('--mount',"type=bind,source=$PWD\artifacts,target=/large",'--mount',"type=bind,source=$PWD\evidence\adaptive,target=/evidence")
docker run --rm @mounts $adaptiveImage python adaptive_checks.py --root /large/adaptive-checks-final-runtime --output /evidence/checks-final.json
docker run --rm @mounts $adaptiveImage python adaptive_experiments.py --root /large/adaptive-fault-final-runtime --output /evidence/faults-final-runtime --fault-check
docker run --rm --env PYTHONPATH=/app @mounts --mount "type=bind,source=$PWD\adaptive_crash_check.py,target=/checks/crash.py,readonly" $adaptiveImage python /checks/crash.py --root /large/adaptive-crash-final-runtime --output /evidence/crash-checks-final.json
```

The final archive load succeeded in 261.8605916 seconds with its exact image ALREADY installed. This validates archive loading/identity; it is not a missing-image/cold-machine onboarding measurement. Final worker/coordinator/training source hashes match the image. New host jobs retain an identical read-only coordinator.py snapshot, whose SHA is pinned in the authenticated manifest.

Final timing runs, executed sequentially:

```powershell
docker run --rm @mounts $adaptiveImage python adaptive_experiments.py --root /large/adaptive-cpu-final-runtime --output /evidence/cpu-final-runtime --device cpu --blocks 3 --steps 18 --batches 32 --slow
docker run --rm --gpus all @mounts $adaptiveImage python adaptive_experiments.py --root /large/adaptive-qwen32-final-runtime --source /large/qwen --output /evidence/qwen32-final-runtime --device cuda --blocks 1 --steps 3 --batches 32 --missing
docker run --rm --gpus all --env PYTHONPATH=/app @mounts --mount "type=bind,source=$PWD\compare_adaptive_jobs.py,target=/checks/compare.py,readonly" $adaptiveImage python /checks/compare.py --roots /large/adaptive-qwen32-final-runtime --output /evidence/gradient-delta-comparisons-final.json
python collect_adaptive_evidence.py
python summarize_adaptive.py
```

CPU scope: FP64 fixture with real autograd plus .002 s/valid-target service delay; guest multiplier4 at steps4–11, restored at12. GPU scope: two processes sharing one physical RTX5060Ti, FP32/microbatch1; missing inputs are real absent files with injected20ms/file local HTTP latency. No two-computer performance conclusion follows. The earlier timing passes were repeated after removing timing-only SQLite syncs and separating coordinator lock wait from download time; superseded raw records remain under artifacts/adaptive-initial-timing-evidence and adaptive-intermediate-evidence.

Host-only kernel baselines actually measured (three blocks, defaults5 warm-up/30 measured, sequential):

```powershell
$solo32Image = 'sha256:22c444e69753f670cfe7757e6265938dc8962b6fa675792935c20ae5ce6dbe13'
$solo64Image = 'sha256:6daedc1ea027aa388a0de98372c8bfbba5d73fd6fe5ef5d1b5c64d2e8bb6ef6a'
docker run --rm --gpus all @mounts $solo32Image python benchmark.py --cache /large/qwen --output /evidence/solo-b32 --global-batch 32
docker run --rm --gpus all @mounts $solo64Image python benchmark.py --cache /large/qwen --output /evidence/solo-b64 --global-batch 64
```

Their numerical/benchmark kernels are identical to the final release. Records: solo-runtime.json, solo64-runtime.json, release-verification.json. The first batch64 attempt failed before any update because development image22c444 was no longer loaded after retagging. The repaired run pinned the runtime and completed all blocks; its error remains solo-b64-first-attempt.log. The original batch8 measurements are historical, not a new matched trial. The optional old image was restored with `docker image load --input artifacts/adaptive-worker-release.tar.gz` and pinned as se315-solo32-runtime:20261115.

Earlier real-Qwen numerical checks used image6daedc, unchanged mathematical kernels, and `adaptive_experiments.py` with roots `/large/adaptive-qwen8-final6`, `adaptive-qwen32-final6`, `adaptive-qwen64-final6`, source `/large/qwen`, device cuda, blocks1/steps3/batches8,32,64; batch32 included `--missing`. The initial12-case gradient/delta replay is gradient-delta-comparisons.json; final six-case batch32 replay is gradient-delta-comparisons-final.json. Initial data/metrics are retained locally, excluded from final timing conclusions.

Final normal end-user rehearsal (both launcher commands ran concurrently in separate host processes):

```powershell
python p3_host.py create --name adaptive-final-smoke --port 8766 --steps 2 --local-test --policy adaptive --global-batch 32 --prefetch on
python p3_host.py preload
python p3_host.py bundle
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Join-SE315.ps1 -InviteFile private\p3\adaptive-final-smoke-guest.invite -Cache artifacts\adaptive-launcher-cache\guest -LocalTest -WorkerUrl http://host.docker.internal:8766
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Join-SE315.ps1 -InviteFile private\p3\adaptive-final-smoke-host.invite -Cache artifacts\p3-cache\host -LocalTest -WorkerUrl http://host.docker.internal:8766
docker run --rm --gpus all @mounts $adaptiveImage python reference_job.py --job /large/jobs/p3-adaptive-final-smoke --output /evidence/launcher-reference-final.json
docker stop se315-p3-authority-adaptive-final-smoke
python p3_host.py resume --name adaptive-final-smoke
python p3_host.py status --name adaptive-final-smoke
python p3_host.py resume --name adaptive-final-smoke
python p3_host.py stop --name adaptive-final-smoke
python p3_host.py stop --name adaptive-review
python p3_host.py create --name adaptive-final --steps 6 --policy equal --global-batch 8 --prefetch off
python verify_staged.py
python p3_network.py --name adaptive-final
python paired_benchmark.py
```

The fresh adaptive-final job stays at step/version0, no receipts/GPU workers, equal4+4 original preset for the first physical join. Serve CLI explicitly reports that Serve is disabled on the tailnet, exits124 after a25-second approval wait, and wrapper exits2. No endpoint or approval URL appears in evidence.

Resolved preliminary launcher failures: Docker Desktop was stopped during the pause; restart retained step0/empty receipts. `p3_host.py resume` now restarts only its verified owned stopped container and is idempotent when running. Windows PowerShell5.1 `File.Replace(tmp,dest,$null)` raised "The path is not of a legal form" while replacing a bad cache file; `[NullString]::Value` fixes this, and a verified completed temporary file is reused with zero second download. Successful actual-image rehearsals followed. `-PrepareOnly` against the completed initial adaptive-launcher job returned expected JOB_COMPLETE before large downloads/false Ready. Whole-archive provenance checking now uses streaming SHA256, avoiding a multi-gigabyte single-read allocation; both baseline archive and its preload copy streamed to the original515969... SHA without modification.

Final checks include Python compilation, PowerShell parser checks, `git diff --check`, whole-history/candidate secret/data audit, baseline preservation checks, remote privacy/default-main/SHA verification. Exact numerical and byte counters are in the JSON/JSONL evidence, not inferred from command durations.

**After owner approval, actually executed:** `python p3_network.py --name adaptive-final` configured private Serve and tested HTTPS. The first Windows probe returned URLError while the worker passed; a direct Windows diagnostic and repeat normal invocation passed, without changing proxy or TLS configuration. The final result has both authenticated HTTPS checks true and wrote private host/guest invites. State remains step/version0, no receipts, no GPU workers. New logs are network-after-approval*.log and current tailscale-stage.json; private URLs remain excluded.

**Proposed, NOT executed:** real friend Join.cmd/host training join; the15-job/three-block matrix in two-host-plan.json. See ADAPTIVE_GUEST_HANDOFF.md. Distinct guest hardware, WAN route/throughput, cold onboarding, human actions/time, heterogeneous parity/recovery and independent-GPU speedup remain pending. No friend Docker data will be cleared.
