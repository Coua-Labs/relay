# P3 host preparation handoff — 10 November 2026

**HOST PARTIAL.** The Windows friend launcher is packaged and rehearsed against disposable sessions on the one RTX 5060 Ti host. Windows administrator consent for the Tailscale installer is still pending; there has been no owner sign-in or HTTPS enablement. No usable private endpoint exists yet. **The real guest phase was not run; P3 is not complete.** P4, larger microbatches and balancing remain deferred.

Repository: `C:\sem5\Cloud\Project5\pilot`. Base commit: `bbbe74f94ca13c41d1cf94b828e69eebba7fce45`. The checkout was clean at entry. The original pilot report, manifest, raw benchmark trials/summary, numerical kernels, worker, checks and reference remain byte-identical. See `evidence/p3/baseline-preservation.json` and `host-prep-audit.json`. The original microbatch-8 failure/reproduction is preserved.

| Host task | Observed result | Evidence under evidence/p3 |
|---|---|---|
| Frozen assets/preset | PASS: actual image ID, archive SHA and model/tokenizer/shard hashes checked. Original FP32, microbatch 1, global batch 8 split 4+4, seed 315 and AdamW configuration retained. Staged initial adapter SHA equals the baseline. | staged-create.json, staged-initial-state.json, host-prep-audit.json |
| End-user join | PASS locally in Windows PowerShell 5.1: four small files, one hidden invite, no clone/Python/pip/training commands. Automatic verification, container route check, real CUDA smoke and worker launch by full image ID. | rehearsal-guest.log, rehearsal-host.log, final-launcher-smoke.json |
| Readiness/leave | PASS locally: host sees GPU/driver, phase and sticky Ready observation. Stop left the global step uncommitted; warm rejoin plus local host worker committed it once. Cache retained. | stop-before.json, stop-after.json, owner-stop-result.json, warm-rejoin-status.json, final-launcher-status.json |
| Numerical consistency | PASS locally: two-update and stop/rejoin one-update trajectories matched the single-worker microbatch-1 reference at unchanged atol 1e-5 / rtol 1e-4. | rehearsal-reference.json, warm-rejoin-reference.json |
| Isolation/slow transfer | PASS: unauthenticated 401; guest requests for host/validation/traversal paths 403. Status responded in 0.025920 s while an archive stream remained open. | artifact-and-progress-checks.json |
| Private HTTPS | PARTIAL: winget downloaded Tailscale 1.104.5 and verified the installer hash; installation awaits local Windows approval. Host/worker HTTPS checks have not run. Local HTTP container connectivity passed. | tailscale-stage.json, network-command.log |
| Real two-computer P3 | DEFERRED as instructed. No second GPU/network, WAN route/bandwidth, heterogeneous parity or WAN interruption measured. | GUEST_HANDOFF.md |

## Measured host-only rehearsals

One host, one GPU, one Docker daemon; the exact image was already installed. The first run copied verified model/shard files from the offered preload directory on this PC. It did not measure physical USB/LAN throughput. The peer was started later, so first-commit time includes that wait. These are engineering observations, not WAN onboarding or speedup results.

| Guest-role rehearsal | Invite accepted to Ready | First observed joint commit | Wall | Network static bytes | Locally preloaded bytes |
|---|---:|---:|---:|---:|---:|
| Preloaded, 2 updates | 24.370 s | 70.132 s | 72.677 s | 0 | 1,001,325,421 |
| Warm rejoin, 1 update | 23.116 s | 58.822 s | 59.995 s | 0 | 0 |
| Final shipped-script smoke | 23.003 s | Not applicable | 34.036 s | 0 | 0 |

The final smoke used the shipped launcher SHA and actual image ID; it ran on an already completed disposable job and added no optimizer update. Ready/first-observed-commit use a monotonic clock from invite acceptance. One-second polling adds observation latency. Prompt time is separate in the final launcher. Actual prerequisite installation and owner hands-on time are unmeasured. The agent supplied private invite files and invoked Stop once; there was no friend interaction or friend hands-on measurement.

The earlier Stop rehearsal's timing fields are excluded: a development timer-placement bug was fixed before the measured warm rejoin and final smoke. Its lifecycle evidence is valid: before and after stop, step/version 0, committed `[]`, pending `[guest]`. Warm rejoin reused that receipt; final committed `[0]`, version 1. This stopped a waiting worker after an accepted receipt, not a heterogeneous worker mid-backward. The two-update session ended `[0,1]`. Each real update had disjoint 4+4 assignments, 508 valid targets per role, matching versions and adapter digest.

Two-update reference comparison: maximum parameter absolute error **3.46801243722e-7**, maximum per-tensor relative L2 **3.20665324472e-5**. Stop/rejoin comparison: **7.74398358772e-8 / 1.37271422632e-5**. Both pass unchanged tolerances. No baseline benchmark was rerun.

Each join tested three 1,094,464-byte application payloads in each direction. Raw samples are in the join JSONs. These are local HTTP request/response-inclusive payload measurements, not WAN bandwidth or link capacity. Probe traffic is separate from static files; immutable worker JSONL retains raw adapter/gradient and base64 HTTP-body counters. Final per-attempt filenames prevent warm joins overwriting cold evidence.

## Runtime, files and launcher changes

* Worker image unchanged: `sha256:8c7a011fa9f62887c0af347d1b91ab99d38780092a51f9e62f9c87a4cb97e41c`, linux/amd64.
* Existing archive: `artifacts/worker.tar.gz`, 4,011,635,963 bytes; SHA `51596936a27588883dd6b604757d47ac652322f2ac8b01d5da13c0524d0d2d98`. No rebuild, re-export or Docker data clearing.
* New job model/source/file hashes equal the original `evidence/manifest.json`. Staged initial adapter SHA: `11cf6acba149c2bf436593c14be5083e541f34c71048a2ed4f97caf5a545332c`.
* Friend package: `dist/se315-friend.zip`, **9,435 bytes**, SHA `f301470534222268ed781d7a4646a7f02a8784bba6f1a52b2c92557a2df4935d`. Four files: Join.cmd, Stop.cmd, Join-SE315.ps1, FRIEND_README.md. No credentials/invite.
* Guest-only USB/LAN folder: `artifacts/p3-preload`. Static cold content remains **5,012,959,873 bytes before 1,511 metadata bytes**. Host/validation shards are excluded. Preloaded runs are labelled preloaded; cold WAN time stays pending. Because the image was already installed, the new native launcher's missing-image import branch was not exercised in this rehearsal.
* Prepared-laptop and fresh Windows/NVIDIA paths are in the one-screen `FRIEND_README.md`: conservative driver policy 572.61+, 3 GiB free VRAM and acceptance by real CUDA smoke; Docker Linux/WSL2; Tailscale/private HTTPS TCP 443. No separate CUDA Toolkit or guest Python/Git/pip. After prerequisites, reserve 20 GiB free for a new image on cache/Docker drives; 5 GiB policy with the exact image installed. Prerequisite installations consume additional space/time.

The new Windows path is Join-SE315.ps1 plus Join.cmd/Stop.cmd. The old launcher.py remains for baseline reproduction. Checks run before large transfers. Files are verified before atomic cache replacement. Specific prerequisite/auth/checksum failures give remedies. Stop.cmd touches only launcher-labelled guest containers and signals downloads to leave. Image import may finish before the stop is noticed; verified files stay cached. Use Stop.cmd before closing the console; abrupt process termination can skip cleanup. Normal exit/stop removes transient env credentials.

The stdlib-only host controller is p3_host.py. session.py adds optional `/client` readiness/heartbeat and bounded `/probe` endpoints behind `--launcher-events`, preserving Ready metadata across heartbeats. Artifact streams no longer hold the optimizer/status lock. AST comparison confirms Authority initialization/assignment/submission/commit math is unchanged. The CPU authority mounts this updated module read-only into the reused image; its hash is recorded in the staged job's host.json. Worker-image training scripts are untouched.

Recoverable rehearsal friction: PowerShell 5.1 array flattening initially joined Docker arguments incorrectly; fixed, then normal entry passed. A timer-placement bug was fixed and excluded from timing claims. Ready metadata initially disappeared on heartbeat; merging observations now preserves it. Publishable evidence and the friend ZIP were scanned against all generated role tokens/invites.

## Actual commands and owner handoff

Exact successful/pending commands and results, including both role launchers and numerical checks, are in `evidence/p3/commands-tried.json`. Key commands actually tried:

```powershell
python p3_host.py create --name rehearsal-v1 --port 8766 --steps 2 --local-test
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Join-SE315.ps1 -InviteFile private\p3\rehearsal-v1-guest.invite -Cache artifacts\p3-cache\guest -Preload artifacts\p3-preload -LocalTest -WorkerUrl http://host.docker.internal:8766
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Join-SE315.ps1 -Stop
python p3_host.py create --name staged --port 8765 --steps 6
python p3_host.py status --name staged
python p3_network.py --name staged
python p3_host.py preload
python p3_host.py bundle
```

The current CPU service `se315-p3-authority-staged` listens on loopback port 8765 at original step/version/cursor 0. No GPU worker remains. Disposable authorities/workers were stopped; state/evidence retained. Previously authorized old EAACA containers were stopped without deleting their data. The Tailscale installer/Windows consent prompt remains pending locally. No real guest invite was published outside this PC.

**Single next human action: open HOST_NETWORK_SETUP.cmd here and finish local Tailscale installation/administrator approval, sign-in and HTTPS enablement if requested.** It runs p3_network.py, stages private Serve, checks authenticated HTTPS from Windows and the exact worker image, and writes endpoint/invites only under ignored private/p3. Device sharing/TCP 443 policy must be set for the identified friend. If container DNS/route fails, the sanitized result records it; TLS is not bypassed. [Official Serve command](https://tailscale.com/docs/reference/tailscale-cli/serve).

**Proposed, not executed:** future host-worker and friend one-invite commands are in GUEST_HANDOFF.md. Run the real guest phase only when the owner says the second machine is available. Independent-network access, actual direct/relay path and bidirectional WAN throughput, cold WAN onboarding, heterogeneous parity, controlled mid-compute interruption/rejoin, owner hands-on time and P3 completion remain unmeasured.
