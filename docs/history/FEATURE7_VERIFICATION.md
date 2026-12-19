
# Feature 7 verification and handoff

The installer payloads were built from `41e1ef6` on private branch `feature/intelligent-gpu-selection`, based on `3970cb1`. The worker image remains pinned to `sha256:9cfa492a70ab7dfdae168bbedbf177fc2523920291ef5ab1fff064bb608624fa`. The 20 GiB cold Docker import budget and prior checkpoint and enrollment formats remain supported. [Restricted Drive release](https://drive.google.com/drive/folders/1pDWhBHhnv_atQfWhi6kUezBSOJlKA9Ny)

| Package | SHA-256 |
| --- | --- |
| Windows `SE315-Setup.exe` | `f8b1068294cf3f7f9be5631be47d1373ca45eb29ae18c65530932ed4a5521066` |
| Ubuntu 26.04 `SE315-Ubuntu-x64.run` | `57d9331234ee6666f8439caf16c3f5b5dd4f5924e910cbf2cc2c05b8106ee04d` |
| Python `gpu_pool-0.2.0-py3-none-any.whl` | `a40d6af1d439bb91639acafef7c4d2815311d6421b161e2f82d54d44c4834252` |

Drive reports matching hashes and owner-only access. To distribute one installer privately, add the recipient as a Viewer on that file and send its link. Windows opens the downloaded EXE. On Ubuntu run `sh ~/Downloads/SE315-Ubuntu-x64.run` and subsequently open **SE-315** from Applications.

## Workflow

1. Open **SE-315 → Automatic → Open session**. Choose the prepared host artifacts if prompted. A configured private route enables **Copy pairing link**. In **Advanced**, a host can choose the existing tunneled HTTPS route and trusted certificate or private Tailscale Serve.
2. Each guest opens **Lend my GPU**, pastes their own one-use link and clicks **Lend when free**. After that guest enrolls, the host can copy a new link for another guest. On a first-time Tailscale route the owner may need to sign in and accept the device share.
3. In the host app, click **Start with available devices** whenever ready. Automatic may use only the host. **Shared session** lets the host choose ready guests, while **This PC only** uses the optimized local runner.

For a notebook, download the wheel and install it in the actual kernel with `%pip install "/path/to/gpu_pool-0.2.0-py3-none-any.whl"`. For a script use `python -m pip install "/path/to/gpu_pool-0.2.0-py3-none-any.whl"`. Under **Open notebook or project**, choose and save **Automatic** once. Then submit the supported trainer and start the pending job from the GUI.

```python
import gpu_pool
job = gpu_pool.fit(trainer)
result = job.wait()
print(result["execution_plan"], result["receipts"], result["adapter_path"])
```

`fit()` returns a durable job handle. `wait()` waits for training and adapter export. The notebook stages a maximum of 65,536 rows and 32 MiB per submission. Batch sizes 8, 32, 64, 128, 256, 512, 1024, 2048 and 8192 accept positive explicit update counts within the staged dataset and submission limits. Training uses the pinned recipe and original ordered full batches.

## Selection and timing

The CPU coordinator accepts separately authenticated device reports while the first assignment is withheld. Starting writes a single membership record and the initial assignment together in SQLite. Unselected roles retain their enrollments and cannot request assignments, bundles or asset bodies. The existing optimizer, weighting and receipt protocol use the committed membership on resume. Automatic filters unknown identities, duplicate physical GPU UUIDs and reports older than 15 seconds. Guest readiness follows the selected device's VRAM reserve and sustained idle window. Manual selection can use shared GPU capacity explicitly, with an unavailable performance estimate for that group.

The estimate sums the slowest startup, serial missing-asset delivery at the measured rate, the requested updates, and recorded adapter export time when applicable. The update estimate takes the maximum predicted worker completion and adds coordinator aggregation and optimizer time. Worker completion combines valid targets divided by measured rate, verified input wait exposed after prefetch, adapter and result transport, and a shared host upload penalty. The coordinator uses accepted receipt samples. At least three non-injected observations are required for a cached compute rate. Compatibility checks GPU identity, driver, worker image, recipe and valid target density. Records expire after 14 days. The bounded network probe exchanges at most 64 KiB in each direction, plus a small status request. The project does not run a training calibration or apply calibration gradients.

The default requires 10% estimated benefit, with a larger margin when uncertainty warrants it. This sits above the small or unfavorable fixed WAN effects at batch 512 and below the repeatable 11–13% whole-job savings at batch 1024. It is a conservative starting point. The 2048 replay shows that selecting the faster group and predicting the elapsed time are separate tests. The completion screen reports measured wall time since selection, including pauses, with predictions explicitly marked as estimates.

No evidence supports treating the two lab VMs as independent GPUs. Historical fresh batch-8192 clocks were 18m12s for the optimized Windows solo run and 18m36s for the two-VM prefetched run. Their timing boundaries differ. Remote-only execution, live membership changes, explicit GPU partition detection, and independent-GPU installed verification are outside the verified release. Short probes approximate path capacity and do not classify relay topology. Cache preflight checks presence and size. Selected assets still go through mandatory hash verification. Dynamic GPU calibration, richer startup telemetry and cost prediction for unseen recipes remain limited.

## Verification

| Scenario | Result |
| --- | --- |
| Installed Windows duplicate-device test | Two packaged app instances used private HTTPS on one prepared physical RTX 5060 Ti. The guest paired, reported the same UUID, stayed on standby and allocated no SE-315 CUDA memory or asset downloads. The host committed both updates in 54.65 s. |
| Installed Windows notebook, prepared RTX 5060 Ti | The Downloads-installed app and Jupyter kernel used the same job. The last rebuild adjusted GUI text and kept the verified notebook and training payloads. Two CUDA updates, prefetch on, two host receipts. Training through adapter export took 61.07 s from selection. Fresh-process PEFT evaluation reproduced loss 5.6722345. |
| Installed Windows Stop and resume | Stopped after update 2, reopened and finished with the same plan, job and checkpoint. SQLite retained one host receipt for each of three updates. |
| Ubuntu 26.04 WSL2, prepared OS with fresh app state | Ran the package from Downloads, verified the generated Applications entry, reopened the installed launcher and loaded the Automatic UI. GPU training in this distro was outside this smoke test. |
| Five enrolled logical devices, CPU fixture | Started host and one synthetic fast guest at 1/7. Duplicate-UUID, slower and unavailable devices remained outside membership. The selected guest fetched verified bundles and a prefetch preview. Standby access was denied. Both updates were committed once, plans survived process restarts, and the checkpoint matched the CPU full-batch reference at `atol=1e-12`, `rtol=1e-12`. |
| Cold assets, stale timing and unavailable GPUs | Simulated missing bytes, an expired timing record and all guests unavailable each shifted selection back to solo. A separate installed run with a raised reserve stopped at the Docker GPU-probe check on two attempts, so unavailable-device selection is verified in the fixture only. |
| Native two-VM installed run | App Sandbox elevation was canceled. The fixture and same-PC Windows verification are separate checks. Both prepared VMs use the same physical RTX 5060 Ti. |

CPU profiling checked 270 small affine decisions against exhaustive search. Complete subset selection for eight candidates took about 8–10 ms at batches 8, 64, 512, 1024, 2048 and 8192 on this host. The measured affine split alone took approximately 0.1 ms. Larger adaptive updates use the bounded affine candidate and nearby exact-row evaluations, while the original small exact search remains available. [CPU evidence](../../installer/evidence/feature7/cpu-fixture.json)

| Historical held-out comparison | Selected | Predicted seconds | Observed seconds for measured comparator | Error |
| --- | --- | ---: | ---: | ---: |
| Overnight batch 32, 64, 128 | RTX-only in 9/9 blocks | 58.13–109.80 | 56.12–111.23 | −3.15 to +2.02 s |
| Batch 512 comparators | RTX-only | 126.17 | 119.66 | +6.51 s |
| Batch 1024 fresh confirmation | RTX + T4 in 3/3 | 344.82 | 336.47–342.76 | +2.07 to +8.35 s |
| Batch 2048 warm blocks 2 and 3 | RTX + T4 in 2/2 | 798.31 | 1083.25–1090.97, including historical automatic probe | −292.67 to −284.94 s |

These are group-level replays using measurements available before each evaluated block. Suggested allocations can differ from the observed comparator. The 2048 historical warm fixed split reached 954.19–954.85 s on the held-out blocks. Equal-start adaptive took 1331.51–1338.62 s and RTX-only took 1171.78–1190.32 s. All measured policy comparators and the hindsight winner are in the replay JSON. At 2048 with fresh data, the one matched bundle comparison recorded 1626.56 s individual, 337.09 s bundled, 327.29 s bundled with prefetch and 417.63 s RTX-only. That comparison has no independent matched block for prediction scoring. The 67.82 s adapter request sample is covered directly in the estimator regression. The median remains below 0.03 s when two normal samples accompany it. Previously documented strict heterogeneous parity failures still apply. [Replay JSON](../../installer/evidence/feature7/wan-replay.json) · [Overnight report](OVERNIGHT_WAN_RESULTS.md) · [Fixed-split confirmation](FULLSPEED_WAN_RESULTS.md) · [Batch 2048 report](BATCH2048_WAN_RESULTS.md) · [Bundle report](INPUT_BUNDLE_WAN_RESULTS.md)


[Device selection screenshot](../../installer/evidence/feature7/automatic-device-selection.png) · [Guest standby screenshot](../../installer/evidence/feature7/guest-standby.png) · [Selected plan screenshot](../../installer/evidence/feature7/automatic-selected-plan.png)

The [staging check](../../installer/evidence/feature7/notebook-staging.json) preserved row order across both worker pools at every supported batch, including two 8192-example batches and seven updates at batch 8. It used synthetic rows and checked staging rather than GPU wall time.

The Windows duplicate-device test exercised four host clicks and two guest clicks plus one pasted link through the installed interfaces. The harness supplied loopback HTTPS and its certificate under Advanced for this prepared test. It manually primed the standard Ubuntu 26.04 Docker probe image after the initial pull failed. No invite value is recorded in the evidence.
