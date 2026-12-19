# P3 operator handoff — guest remains deferred

**Historical baseline handoff (main, 10 November). On `feature/adaptive-scheduling`, use [ADAPTIVE_GUEST_HANDOFF.md](ADAPTIVE_GUEST_HANDOFF.md) for the current staged job and [FRIEND_README.md](../../FRIEND_README.md) for the friend. The baseline instructions below are preserved for rollback.**

Send the friend `dist/se315-friend.zip` and its SHA-256 from `evidence/p3/friend-bundle.json`. It contains Join.cmd, Stop.cmd, Join-SE315.ps1 and the one-screen FRIEND_README.md. No repository checkout, Python installation or manual pip packages are needed on the friend PC. Send the one invite separately through your trusted private channel, only when the owner tells the implementation agent the guest is available.

## Current host

Fresh bounded job: `artifacts/jobs/p3-staged`, original Qwen preset, step/version 0, six-update limit. CPU authority: `se315-p3-authority-staged`, loopback port 8765. No host GPU worker is left running. Worker image/archive/model/shards are reused unchanged. The CPU authority mounts the updated session.py for optional readiness/probe endpoints; training/aggregation/optimizer code and worker-image contents are unchanged. The module hash is recorded under the staged job's host.json.

**Owner network action:** open `HOST_NETWORK_SETUP.cmd` on this PC. Finish the pending Tailscale installation/Windows approval and sign in locally. If requested, enable HTTPS certificates in the tailnet's DNS settings and run the shortcut again. It stages private Serve, checks authenticated HTTPS from Windows and the exact worker image, and writes the endpoint/invites under ignored `private/p3/`. Never enable Funnel. No auth URL, endpoint or invite is copied into evidence.

Once a friend is identified, share this host device with that trusted owner and restrict access to its TCP 443 service using tailnet policy. This independent-network access remains untested. Installation/sign-in/HTTPS enablement are human prerequisites, not measured guest onboarding.

Host commands, from `C:\sem5\Cloud\Project5\pilot`:

```powershell
python p3_host.py status --name staged
python p3_network.py --name staged
# Only after the owner says the second machine is available:
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Join-SE315.ps1 -InviteFile private\p3\staged-host.invite -Cache artifacts\p3-cache\host
```

The friend opens Join.cmd and pastes `private/p3/staged-guest.invite` supplied privately. Both use the authenticated HTTPS origin from their invite; the token is never an argument or URL query. Host status includes sticky Ready time, GPU/driver, cache condition, current phase and last observed time. A running/complete/left phase preserves the preceding Ready observation.

If this CPU authority was stopped, `python p3_host.py resume --name staged` resumes it. To stop it without deleting state: `python p3_host.py stop --name staged`. Existing completed jobs are not overwritten; create a new job using `python p3_host.py create --name NEWNAME --steps 6` and stage its network endpoint with `python p3_network.py --name NEWNAME`.

## Preload and cache conditions

`artifacts/p3-preload` contains the existing archive plus only the guest's model/tokenizer/source metadata and training shard. Copy this folder as `preload` beside Join.cmd by USB or trusted LAN. It excludes host/validation shards and all credentials. `python p3_host.py preload` reuses these verified files; it does not export/build an image. A run using it is labelled preloaded, never cold WAN. Nothing prunes Docker images or clears the friend's caches.

The launcher checks local NVIDIA identity/free VRAM, driver, Docker Linux/WSL2, Tailscale state, manifest authentication and free disk before large files. It verifies file hashes before atomic cache replacement, inspects the full image ID, verifies container network access, then runs the exact-image Qwen FP32/microbatch-1 CUDA smoke. Stop.cmd stops only launcher-labelled guest containers and signals active downloads to leave. Cache files remain; transient env credentials are removed on normal exit/stop.

## Evidence to collect when the guest is available

This host-only preparation does not complete P3. The launcher records per-attempt monotonic invite-accepted-to-Ready and first-observed-commit time, all static file sources/bytes, image IDs, three 1,094,464-byte application probes in each direction, sanitized direct/relay observations and control JSON bytes. Probe throughput includes request/response latency; it is not an iperf/link-capacity measurement. Update bodies use base64; keep raw tensor, HTTP-body and probe bytes separate. One-second commit polling adds observation latency. Prompt time is separate; installation/manual hands-on time still needs owner recording.

The next assignment must establish distinct physical GPUs/networks, validate assignments/counts/versions and adapter deltas at unchanged atol 1e-5 / rtol 1e-4 against reference_job.py, then orchestrate a controlled guest interruption/rejoin while the friend is away. The local Stop rehearsal stopped a worker waiting on an incomplete global step after its receipt was accepted; it does not establish heterogeneous mid-compute/WAN recovery. Keep P4, balancing and larger microbatches deferred. The original microbatch-8 failure and reproduction remain in README.md and PILOT_REPORT.md.
