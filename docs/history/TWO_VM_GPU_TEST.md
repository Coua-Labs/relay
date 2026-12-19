# Project5 local GPU-sharing experiment

## What the test established

App Sandbox 0.1.15 ran two independently bootable Ubuntu 26.04.1 guests against one Windows CPU coordinator. The guests had different VM IDs, Linux machine IDs, and private IP addresses. Both reported the same RTX 5060 Ti GPU UUID and 16,311 MiB of VRAM. The test measured two independent workers sharing one GPU. Claims about WAN speedup draw on the separate RTX and Colab T4 runs. [VM topology](../../evidence/local-vm/topology.json) · [Existing WAN results](../../submission/SE315-Report.md)

| Check | Observed result |
|---|---|
| Individual CUDA | Both pinned worker containers completed a Qwen FP32 forward/backward pass on CUDA, with 508 valid targets per pass. |
| Shared GPU | Over 39.06 seconds of overlapping activity, A completed 85 passes and B completed 86. The host sampled 8,060 MiB peak use on the shared GPU. |
| Distributed protocol | The 4+4 split committed six updates. Each update used two receipts on the same adapter version, eight distinct examples, and 1,016 valid targets. The ordered batches matched the one-VM reference. |
| Numerical parity | The first aggregate gradient differed from the one-VM reference by at most `3.73e-9`. The final adapter differed by at most `5.67e-7`. All comparisons passed `atol=1e-5`, `rtol=1e-4`. |
| Recovery | VM B powered off at version 2 while only A’s receipt was pending. The coordinator held that state throughout the outage. Using the same job, role, and cache, B retried and completed the run. The run ended at version 6 with exactly 12 receipts and a final adapter identical to the uninterrupted two-VM run. |

The Windows Docker Desktop control also passed its CUDA check, six-update run and sequential replay. The VM comparisons above use a separate one-VM reference. [Host control](../../evidence/local-vm/host-control.json) · [Concurrent CUDA](../../evidence/local-vm/concurrent-cuda.json) · [Receipts, parity and recovery](../../evidence/local-vm/protocol-and-recovery.json)

## Shared-card timing

Each run committed the same 6,096 valid targets. Both VMs stayed booted in both modes. Input caches were warm, and all six runs fetched zero example bytes. Whole-job timing includes worker startup. The single-worker runs used A. In each paired run B started after A’s first receipt.

| Block | Order | One VM | Two VMs | Later commit median, one / two |
|---|---|---:|---:|---:|
| 1 | One then two | 51.27 s | 70.01 s | 1.754 / 1.887 s |
| 2 | Two then one | 50.26 s | 67.20 s | 1.759 / 1.886 s |
| 3 | One then two | 38.29 s | 57.98 s | 1.748 / 1.859 s |

At the paired median, two VMs took **36.6% longer end to end** and **7.2% longer per later commit**. Shared-card peak memory was 4,847–4,875 MiB for one VM and 7,866–7,891 MiB for two. Every timed pair passed the same numerical tolerance. These figures describe the staged launch sequence and these two guests sharing a physical card. [Paired times, memory samples and parity](../../evidence/local-vm/paired-timing.json)

## Adaptive scheduler under an injected delay

In one matched 16-update pair, the guest incurred 10 ms of extra time per valid target during updates 5–11, with the same batch size and ordered examples in both jobs. Both jobs started with fresh example caches and preloaded model assets. Equal allocation finished in **113.61 s**. Adaptive allocation finished in **95.20 s** under the same delay policy, an observed **1.19×** ratio. The scheduler reduced the guest’s share from four examples to one and returned it to four after the delay cleared. Both trajectories passed the numerical comparison. [Per-update allocations and timings](../../evidence/local-vm/adaptive-delay.json)

## Batch-8,192 prefetch comparison

Each case committed the same two disjoint batches of 8,192 examples, for 16,384 examples and 2,080,768 valid targets per run. The paired cases fixed the split at 4,096 examples per VM. All cases used fresh example caches, the same preloaded model and worker image, and individual HTTPS requests. Each guest reached the Windows coordinator through its own local SSH reverse tunnel. The network had no injected latency. Both guests used Docker Engine 29.1.3. Tailscale was absent from both guests.

| Case | Whole-job time | Speed relative to one VM | Second-update input wait |
|---|---:|---:|---:|
| One VM, prefetch off | 31m 14s | 1.00× | 387.04 s |
| Two VMs, prefetch off | 22m 18s | 1.40× | 191.29 s in A, 188.42 s in B |
| Two VMs, prefetch on | 18m 36s | 1.68× | 0.008 s in each VM |

Both workers fetched all 4,096 of their second-update examples before submitting their first gradient. Together they fetched 10.4 MB ahead of the first commit. Prefetch reduced two-VM whole-job time by **3m 42s**, or **16.6%**, and produced an identical final adapter to the prefetch-off pair. The one-VM and two-VM adapters passed the existing FP32 tolerance. The larger workload gained time from concurrent input retrieval and from overlapping the second batch’s transfer with the first batch’s computation. Whole-job time included worker startup. The three cases are one local comparison at this workload size. [Receipt audits, timings and prefetch traces](../../evidence/local-vm/batch8192-prefetch.json)

## Local setup

- Branch `codex/two-vm-gpu-test` starts from `47919cb`.
- Signed App Sandbox 0.1.15 is staged at `D:\Project5-VM-Test\AppSandbox\appsandbox.exe`. Start it with `--headless` from an Administrator PowerShell to expose its local API.
- Use the Ubuntu 26.04.1 desktop AMD64 image in `D:\Project5-VM-Test`. Canonical lists SHA-256 `601e30fbf5d97759367c632e2c33630665039b7e2158fd068403da3ccf1bda1f`.
- A used a SATA-backed 40 GB virtual disk and 8 GiB of RAM. B used a checksum-verified copy of the prepared base disk on NVMe and 6 GiB of RAM. B received a new machine ID, hostname, SSH host keys, and App Sandbox VM registration. Both guests used four virtual cores, NAT, and the explicitly selected RTX 5060 Ti.
- Windows kept the CPU coordinator on loopback. A certificate-pinned HTTPS proxy bound to the App Sandbox NAT interface and forwarded requests to it. The two worker containers authenticated with distinct roles and kept separate caches.
- Pass `/dev/dxg` into each worker container. Bind `/usr/lib/wsl` and `/opt/appsandbox/wsl-deps` read-only and add their library directories to `LD_LIBRARY_PATH`. The second path supplies `libdxcore.so`, which the CUDA loader needs inside the Debian-based pinned image.

## Provisioning and runtime faults

The first SATA install exhausted App Sandbox’s five-minute first-boot deadline while installing compiler packages. I saved and verified a full disk backup, extended the disposable guest’s deadline to 15 minutes, and repaired the interrupted `dpkg` transaction before resuming. A separate fresh NVMe install hit an Ubuntu snapshot download error. The second working guest came from the recovered disk, with a fresh registration and machine identity. Windows also restarted once before the scored tests, recording bugcheck `0x12B`. The cause of that restart is unresolved.

Starting both CUDA warm-ups together produced an allocation error even though PyTorch reported 12.52 GiB free. I staggered initialization and used a barrier for the successful overlapping run. After the forced restart in the recovery test, the first worker reconnect hit `CUBLAS_STATUS_ALLOC_FAILED`. The next attempt reused the same credentials and cache and completed the original pending update. The experiment demonstrates repeatable local protocol behavior under this launch sequence and application-level retry.

## Verification commands

Run from the repository root. Use a fresh job name for each run and retain the job directories for audit.

```powershell
python vm_test_audit.py artifacts/jobs/p3-vm-solo-reference
python vm_test_audit.py artifacts/jobs/p3-vm-pair-correctness
python vm_test_audit.py artifacts/jobs/p3-vm-pair-recovery
```

For a fresh run, use `p3_host.py create` with six steps, batch eight, equal policy, and prefetch off. Launch the `host` role inside A. For the paired run, launch the `guest` role inside B once A’s first receipt is pending. Run the audit after the job finishes. Compare the ordered-batch digests, first aggregate gradient, and final adapter against a matched single-worker run.

For recovery, power off B while a known step has only A’s durable receipt. Save that pending state and restart B with the original credential and cache. Require six commits and both receipts at each step after rejoin. Run warm-input solo and paired timing blocks with the second VM booted in both modes, and alternate the order.

The [guest launch helpers](../../vm_test) use `~/project5` in each guest. Place the trusted coordinator certificate at `vm-test.crt` and set `PILOT_URL`, `PILOT_ROLE`, and `PILOT_TOKEN` in a private `worker.env` there. `guest-preload.py` verifies the image and model against the authenticated manifest. `guest-worker.sh train <job-name>` starts the project worker. For a single CUDA probe, run `guest-worker.sh probe <job-name> 1 0` against a fresh assignment. The [numeric comparator](../../vm_test/compare-jobs.py) runs in the pinned image with `PYTHONPATH=/app`, the host artifacts directory mounted at `/large`, and the reference and candidate job names as positional arguments.

The two test guests are powered off with their disks preserved. The temporary firewall rule and HTTPS test listeners were removed. Local run logs are under `D:\Project5-VM-Test\runs`.
