# Authenticated assignment bundles

In one matched three-update batch-2,048 comparison, the RTX plus T4 with bundled inputs and prefetch reached 1.276× RTX-only whole-job speed.

The optional guest route emits one ordered JSON bundle for a currently authorized assignment or authorized prefetch preview. Each object retains its existing ID, length and SHA-256. The worker verifies every object before writing any of the fetched objects. Workers still submit results through the original assignment/version/digest replay checks. The host continues to use its original input path.

The CPU FP64 fixture passed 12 optimizer/replay checks, including duplicate, restart and stale-plan behavior. In the local HTTP contract check, all 420 objects matched byte for byte. The server returned 401 for bad authentication and 403 for the host role or an unknown plan. A repeated authorized read returned identical data.

[local-replay-checks.json](../../evidence/adaptive/input-bundle/local-replay-checks.json) · [loopback-contract.json](../../evidence/adaptive/input-bundle/loopback-contract.json)

## Colab CPU delivery

The timed interval covered input retrieval and verification after assignment discovery. Bytes are HTTP response bodies. Both paths verified identical bytes of the same 420 examples.

| Input path | Requests | Body bytes | Seconds |
|---|---:|---:|---:|
| individual | 420 | 531,906 | 385.541 |
| bundle | 1 | 532,327 | 2.298 |

Bundle delivery was 167.80× faster.
[cpu-comparison.json](../../evidence/adaptive/input-bundle/cpu-comparison.json)

## Matched fresh-data T4 comparison

The two-worker cases use the same three frozen global batches, fixed 1,628 RTX / 420 T4, identical ordered assignments and an empty guest example cache. Model assets and host input caches are ready before the clock. The clock includes authority and worker launch, updates, evidence retrieval and authority teardown. No automatic probe is charged in this fixed-assignment isolation test.

| Mode | Whole-job seconds | Whole-job targets/s | Guest input requests | Guest body bytes | Guest data-ready wait s |
|---|---:|---:|---:|---:|---:|
| rtx-only | 417.63 | 1868.35 | 0 | 0 | 0.00 |
| individual-off | 1626.56 | 479.72 | 1260 | 1,603,280 | 1297.51 |
| bundle-off | 337.09 | 2314.74 | 3 | 1,604,543 | 7.46 |
| bundle-on | 327.29 | 2384.06 | 3 | 1,604,543 | 2.53 |

With prefetch off, bundling changed whole-job speed by 4.825×. With bundling held constant, prefetch changed whole-job speed by 1.030×.
The faster bundled T4 mode (bundle-on) reached 1.276× RTX-only whole-job speed for the same work.
Each mode processed 780,288 valid targets over three commits. The coordinator checked sample coverage, adapter version and target counts. Replay was exercised separately in the local fixture. The strict heterogeneous numerical result from the original parity experiment remains in its original evidence.

[t4-comparison.json](../../evidence/adaptive/input-bundle/t4-comparison.json)

## Conditional A100 comparison

A100 has no measured result. Its run is conditional on a substantial measured improvement in input delivery.

The A100 gate requires at least a 50% reduction in both CPU delivery time and T4 guest input wait, with at least 10 seconds of T4 wait eliminated across the three updates.

The initial A100 request returned without an approval link. The retry after CPU teardown and both rounds of standard and high-memory resume attempts were rejected by Colab as Service Unavailable. No A100 session or approval link was created, so A100 timing remains pending.
[a100-allocation.json](../../evidence/adaptive/input-bundle/a100-allocation.json)

T4 account-wide debit was 1.05 units. The recorded post-stop rate was 0.00/hr. The account window may include other allocations.
[t4-cleanup.json](../../evidence/adaptive/input-bundle/t4-cleanup.json)

## Replay

Run from the pilot repository in PowerShell. Create only the runtime needed for the next stage. Open its private Tailscale shortcut and approve the new device before starting that stage. The runners release their runtime on exit.

```powershell
.\New-BundleRuntime.ps1 -Kind cpu
python -u bundle_cpu.py
.\New-BundleRuntime.ps1 -Kind t4
.\Start-BundleGpu.ps1 -Kind t4
.\New-BundleRuntime.ps1 -Kind a100
.\Start-BundleGpu.ps1 -Kind a100
python bundle_report.py
```

Completed GPU trials are reused from the evidence ledger. Use a separate evidence directory or preserve the existing evidence before collecting a fresh repetition. Approval links stay in the private directory.
