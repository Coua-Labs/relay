# Batch 2,048 bundled automatic scheduling

Every trial covers the same three frozen batches with the same initial adapter, FP32 and microbatch 1. Guest example caches start empty, model caches start warm, and the PC supplies training inputs through the authenticated bundle route. Whole-job timing includes job setup, input delivery, updates, evidence retrieval and coordinator teardown. Automatic timing also includes the two startup updates and the example-cache reset before the measured training batches. GPU allocation, Tailscale approval and initial model setup are outside these boundaries. The three T4 blocks rotate trial order and enable prefetch during training.

- .\New-BundleRuntime.ps1 -Kind l4 returned Service Unavailable.
- .\New-BundleRuntime.ps1 -Kind t4 returned Service Unavailable.
- .\New-BundleRuntime.ps1 -Kind t4 -HighMemory returned Service Unavailable.

[allocation.json](../../evidence/adaptive/bundle-scheduler/allocation.json)

## L4 comparison

No measured trials.

## T4 comparison

No measured trials.

## Replay

After the selected runtime is allocated, approve its Tailscale URL before running its benchmark.

```powershell
.\New-BundleRuntime.ps1 -Kind l4
.\Start-BundleGpu.ps1 -Kind l4

# T4 fallback
.\New-BundleRuntime.ps1 -Kind t4
.\Start-BundleGpu.ps1 -Kind t4 -Matched
```
