# Adaptive branch: deferred two-computer join

The current operator steps are in [the friend host checklist](FRIEND_HOST_CHECKLIST.md). The preparation below records the earlier rehearsal. Generate the next invite when the independent guest is available.

**HOST PREPARED.** Engineering checks passed locally. After the owner's Serve approval, private HTTPS authenticated successfully from Windows and the exact worker image. HTTPS invites are ready under ignored `private/p3/`. Independent-network reachability and the real guest remain untested/deferred; this does not complete P3.

Fresh job: `artifacts/jobs/p3-adaptive-final`, CPU authority `se315-p3-authority-adaptive-final`, loopback port 8765, steps 0–5, FP32/microbatch 1, batch 8 split 4+4 with equal allocation, prefetch off. It is at version/step 0 with no receipts or GPU workers. Its full sanitized manifest is `evidence/adaptive/manifest.json`. The original batch-8 baseline remains on `main`.

Host network approval is complete. Optional status command, from this directory:

```powershell
python p3_host.py status --name adaptive-final
```

When the second physical GPU on another network is available, share this host device with that trusted owner, restrict access to TCP 443, and tell the implementation agent to begin P3. Approval links, endpoint and invites stay local under ignored `private/p3/`. No Funnel is enabled. To recheck the host endpoint later, run `python p3_network.py --name adaptive-final`. The initial Windows probe returned URLError; its repeat passed using the normal entry point without a proxy/configuration change. See `evidence/adaptive/network-after-approval*.log`.

After the owner reports that the second physical GPU on another network is available, send `dist/se315-friend.zip` (current size and SHA-256 in `evidence/adaptive/friend-bundle.json`) and the guest invite through the trusted private channel. The zip contains four files and no credentials. The friend extracts it, opens **Join.cmd**, and pastes the invite. No Git, Python or pip is required. The launcher checks GPU, free space and connectivity, verifies files/image, runs a real CUDA backward, reports Ready and trains unattended. **Stop.cmd** or Ctrl+C leaves and retains caches. The one-screen prepared/fresh Windows paths and remedies are in **FRIEND_README.md**. [Docker's GPU setup](https://docs.docker.com/desktop/features/gpu/) requires Windows NVIDIA drivers and the WSL2 backend.

Offer `artifacts/adaptive-final-preload` as `preload/` beside Join.cmd by USB/LAN. It contains the verified new archive and pinned model/tokenizer/source metadata, **no training or validation shard**. Total static payload is 5,011,250,232 bytes plus 1,511 metadata bytes. Training examples are authorized per current/one-tentative assignment. Record any use as preloaded; cold WAN time remains pending. Never clear the friend's existing Docker data. Reserve 20 GiB for a new image on both relevant drives (5 GiB with this exact image installed); owner installations/sign-in are separate prerequisites.

When the guest phase is authorized, start the host through the same launcher:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Join-SE315.ps1 -InviteFile private\p3\adaptive-final-host.invite -Cache artifacts\p3-cache\host
python p3_host.py status --name adaptive-final
```

These are **proposed WAN-phase commands, not executed**. `p3_network.py` writes HTTPS invites only after both endpoint probes pass. If the authority is stopped, `python p3_host.py resume --name adaptive-final` restarts its verified owned container, retaining the database. `python p3_host.py stop --name adaptive-final` stops/removes only that coordinator container, retaining job state.

Collect distinct physical GPU/driver/image IDs; direct/relayed route and application probes; prerequisite/manual time separately; invite-to-Ready and first correct commit; cache condition; static, input, adapter, gradient and control bytes separately. Keep endpoints and invites out of evidence. Use `compare_adaptive_jobs.py`/`reference_job.py` with the original tolerances. Interrupt before an accepted result and rejoin its exact durable assignment; compare final parameters to clean execution and verify one commit per step. No such heterogeneous/WAN check has run yet.

`paired_benchmark.py` has prepared `evidence/adaptive/two-host-plan.json`: three varied-order blocks for host-only compute, guest-only compute, equal, adaptive, adaptive+prefetch, each 5 warm-up + 30 measured updates. All use the host CPU authority and identical durability; the guest-only mode therefore includes its host link. Choose the faster measured solo mode as reference and retain both. The kernel-only solo measurements in the report omit SQLite commits and must not substitute for these matched protocol baselines. Record manual invite actions per bounded job; multi-job unattended orchestration is not implemented. Run this matrix only in a later authorized two-host session.

For a later warm benchmark, prime caches through separate authorized single-worker jobs over the same global IDs on each machine, outside measured blocks. Reset the adapter/optimizer for every measured trial. Cache priming never authorizes validation or host_only records for the guest.
