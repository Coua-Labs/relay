# Feature 8 elastic GPU participation

**Branch** `feature/elastic-gpu-participation`, based on `d92d7d9`. The existing worker image remains pinned at `sha256:9cfa492a70ab7dfdae168bbedbf177fc2523920291ef5ab1fff064bb608624fa`. Existing checkpoint directories use their pinned coordinator modules. The Feature 7 checkpoint regression exercises the legacy planning and receipt path without upgrading its membership contract.

## Train and lend

- **Host** Open **Automatic** or **Shared session**, choose **Open session**, and click **Start with available devices**. Use **Copy pairing link** at any point before the job completes when a private route is configured. Manual shared sessions have an **Allow to train** action for late arrivals. Automatic uses eligible, measured hardware and excludes duplicate physical GPU UUIDs. **This PC only** keeps the existing optimized local execution and does not need a private route.
- **Guest** Choose **Lend my GPU**, paste the link, and click **Lend when free**. The device may stay on standby. **Pause lending** releases the worker and can be reversed with **Resume lending**. **Stop lending** persists the owner's decision and requires an explicit rejoin. Closing the browser window leaves consent active. Restarting the installed app attempts the saved enrollment when consent was retained.
- **Notebook** Install `gpu_pool-0.3.0-py3-none-any.whl` into the notebook kernel with `%pip install /path/to/gpu_pool-0.3.0-py3-none-any.whl`. Existing `gpu_pool.fit(trainer)` and `job.wait()` calls continue to work. The optional `job.participation` view includes active and standby roles, current allocation, recent durable events, estimated remaining duration where supported, recovery state and receipt counts. The completed result retains the membership event log. [Notebook example](../../installer/examples/train.ipynb)

The owner can optionally choose **Auto-pause when detectable**. On native Linux, this requires NVIDIA's compute-process table, a numeric CUDA memory report, and the ability to match the worker PID to Docker's host PID. Three consecutive samples with at least 1,024 MiB attributed to other CUDA processes trigger a recoverable pause. Sampling runs about every three seconds. GPU utilization alone never triggers an active worker pause. When that attribution is unavailable, including Windows and GPU-PV VMs, use **Pause lending**. Outside process IDs are neither persisted nor shown.

## Lifecycle and leases

Enrolled devices start by waiting for their selected GPU to pass the existing idle and memory checks. After readiness they can stay on standby or enter the elected group. Selected devices load and verify assets and run CUDA smoke in the profiling phase, then enter active training. Optional optimization waits for an update boundary. Manual removal can abandon an unfinished attempt. Owner pause, stop and failure can immediately invalidate a pending attempt. A temporarily disconnected device remains enrolled and can report readiness again. **Revoked** is terminal for that enrollment and subsequent private requests are rejected. An owner stop persists independently of the app window. Existing verified cache files remain usable.

An authenticated control-plane heartbeat is sent every two seconds while the launcher is waiting, downloading or supervising the worker. A coordinator monitor runs once per second. The default lease timeout is 15 seconds and the host can configure 6–180 seconds. Coordinator restart gives time for workers to report again. An alive worker is permitted to process a long assignment. The stall safeguard requires no accepted receipt for the dispatched generation for at least 30 minutes, or five times the available estimate when larger. CUDA process failure, a broken private route and an explicit owner stop use separate state. Recovery retries use backoff.

## SQLite and recovery contract

A single coordinator lock serializes heartbeat-driven membership changes, receipt acceptance and optimizer commits. SQLite records the generation, selected roles, current plan and membership event in one transaction. A plan digest includes job ID, update, generation and ordered example assignments. The assignment digest further binds worker role and ordered examples. The adapter version and digest, valid-target count and gradient schema are verified before receipt insertion.

All required current-generation receipts are committed once, with the CPU AdamW update and new state in the same SQLite transaction. If a worker goes away after its gradient was accepted and the remaining required receipts are already present, the coordinator commits. Otherwise it archives metadata for abandoned receipts, invalidates the current and tentative prefetch plans, and replays the whole uncommitted batch. The global example set, label masks, starting adapter and optimizer state remain the same. This release uses whole-attempt replay. Verified example cache entries remain usable after a change. Removed and standby devices cannot request new training input or model objects. Prior downloads stay on the device.

An incomplete update can temporarily have zero active workers. A previously enrolled guest can cover the job if there are no host-only inputs and the manual policy authorizes that guest. Host-only work waits for the host when needed. The CPU authority remains on its original machine.

## Selection and cost

The existing estimator scores eligible groups at update boundaries with the remaining update count. Mandatory recovery bypasses the optional 45-second cooldown. Automatic participation needs compatible timing evidence. An unmeasured guest can be admitted explicitly in **Shared session**. The candidate pool is capped at eight logical devices, so exact group enumeration examines at most 128 host-containing subsets. The existing bounded per-worker batch allocator handles large workloads. Membership changes can require restarting a worker container with the cached model. The remaining-time estimate therefore retains startup costs for a proposed new group. The matched live test must be used to determine actual interruption cost.

Feature 7's cached batch-2048 prediction used 798.31 s. Earlier block 1 shows residual time beyond synchronized computation, adapter transport, gradient ingress and basic optimizer service. Timings from block 1 alone add a per-update residual. The revised prediction is 956.32 s. Held-out block 2 and 3 training-only clocks were 982.00 s and 1001.63 s. The remaining error was −25.69 s and −45.32 s. The historical workflow also included a separate CUDA calibration and teardown. When those clocks are included, error rises to −126.93 s and −134.66 s. Feature 8 does not run that extra calibration. The aggregate evidence cannot attribute the entire residual to a single operation. [Preserved Feature 7 evidence](../../installer/evidence/feature7/wan-replay.json) · [Feature 8 replay](../../installer/evidence/feature8/wan-residual.json)

## Reproduction

From the checkout, use the existing pinned worker image. These commands require no network or GPU allocation.

```powershell
$src = (Get-Location).Path
$image = 'sha256:9cfa492a70ab7dfdae168bbedbf177fc2523920291ef5ab1fff064bb608624fa'
docker run --rm --network none --mount "type=bind,source=$src,target=/feature,readonly" $image python /feature/check_elastic.py
docker run --rm --network none --mount "type=bind,source=$src,target=/feature,readonly" $image python /feature/check_execution.py
docker run --rm --network none --mount "type=bind,source=$src,target=/feature,readonly" $image python /feature/benchmark_elastic.py
python replay_elastic.py
python installer/build.py --out ./dist/feature8 --base-archive /path/to/adaptive-worker-final.tar.gz --python-zip /path/to/python-3.13.12-embed-amd64.zip
```

The deterministic CPU suite checks late join, explicit leave, simultaneous expiry, fully unavailable recovery, abandoned receipts, obsolete gradients, duplicates, long live compute, optimization in both directions, persisted stop and revocation, rollback during membership change, and forced exits before and after SQLite optimizer commit. Fixture gradients and AdamW state are checked against a separate full-batch FP64 reference at the existing `1e-12` tolerances. Independent RTX/T4 strict parity and the Feature 6 stock CPU Trainer comparison remain as published.

In the matched in-process fixture, five uninterrupted and five interrupted four-commit jobs completed. Timeout used an injected seven-second advance, excluded from wall time. Median transition was about 3.04 ms and the median heartbeat handler about 0.06 ms. Uninterrupted jobs took about 94 ms and interrupted jobs about 70 ms because the surviving subset ran fewer serial model constructions in the fixture. These are CPU fixture costs. Away from loopback or on a contested GPU, replay can add the remaining compute and downloads of a whole update. [CPU benchmark](../../installer/evidence/feature8/cpu-benchmark.json)

## Private packages and installed verification

[Owner-only Drive release](https://drive.google.com/drive/folders/17rsg8JGxvE6O7tfHbT8XZywvospuc_8D). The installer payloads were built from `148fb67`. Drive returned matching SHA-256 values and owner-only permissions.

| Package | SHA-256 |
| --- | --- |
| Windows `SE315-Setup.exe` | `fc8e1da8b598da2baf1cac4aa593194909a7c34cdd235f4f7a1eb29eb626187e` |
| Ubuntu 26.04 `SE315-Ubuntu-x64.run` | `034687f7040fc26dac1920d89b15ba2b8ae73a19f8f7979ad24f305b40ac5702` |
| Python `gpu_pool-0.3.0-py3-none-any.whl` | `b60e174a8c981a7cb223d180483346646c91e14eae154f7b6ca5b1360bd4b631` |

Double-click the Windows download or run `sh ~/Downloads/SE315-Ubuntu-x64.run` on Ubuntu. The guest needs only one installer and one pairing item per job. The final Windows payload was installed from Downloads and its local GUI service responded. An earlier build of the same training and failover runtime completed two host CUDA commits with prefetch in 56.09 seconds from election. The Ubuntu package was checked from Downloads and reopened through the installed launcher in WSL2 and on the prepared Ubuntu VM that came online. The wheel installed into the existing Jupyter environment from Downloads and exposed `Job.participation`. [Windows evidence](../../installer/evidence/feature8/windows-result.json) · [Windows planning](../../installer/evidence/feature8/windows-devices.png) · [Windows result](../../installer/evidence/feature8/windows-selected-plan.png)

A separate installed run on that earlier build used Windows as the host and a native Ubuntu VM as the guest. Both used the same physical RTX 5060 Ti. The host started alone, copied a pairing link while training, and admitted the guest under **Shared session**. At the pause, membership generation 2 replayed the unfinished third update on the host. The same guest resumed with its saved enrollment and rejoined at generation 3. All six updates finished in 316.07 seconds. The accepted split sequence was 64/0, 32/32, 64/0, 32/32, 32/32, and 24/40. There were six host receipts and four guest receipts. Independent replay matched the final adapter and AdamW state bit for bit and verified all 48,768 targets. This was an intentionally slowed shared-hardware exercise. [Installed result](../../installer/evidence/feature8/hybrid-result.json) · [Independent replay](../../installer/evidence/feature8/hybrid-audit.json) · [Active workers](../../installer/evidence/feature8/hybrid-elastic-shared.png) · [Membership history](../../installer/evidence/feature8/hybrid-membership-history.png)

The explicit pause-to-commit interval was 76.77 seconds, including restarting the surviving worker, CUDA smoke verification, and replaying the batch. No accepted receipt was abandoned in that installed episode. In-flight computation and wire bytes that had not reached receipt metadata are unmeasured. The five interrupted CPU comparisons measure the transaction and correctness path. The installed run did not measure a sudden network timeout or establish independent-GPU speedup. No paid resources were used.

A batch-128 notebook trial exposed the inherited launcher allowlist for 8, 32 and 64. The final package uses the same supported batch set as the notebook staging validator. The guest asset regression checks all nine permitted batch sizes, through 8192.

## Final two-VM notebook run

The rebuilt Ubuntu packages ran on both prepared virtual machines. They report the same physical RTX 5060 Ti. The submitted batch-128 notebook job used a private HTTPS route and explicit **Shared session** to exercise both aliases. After an initial setup timeout, the installed app resumed the same checkpoint. A shared update completed, the guest paused, and the host repeated the unfinished update. An early worker exit after readmission triggered a second replay. The guest contributed again before the original six-update job completed.

The final SQLite checkpoint contains six host and three guest receipts, one optimizer commit per update, and exactly 128 examples per update. Independent replay reproduced both the adapter and AdamW state bit for bit, using the checkpoint's persisted parameter order for optimizer slots. A separate Python process loaded the exported PEFT adapter and reproduced the recorded evaluation loss of 6.064575. The notebook and dashboard refer to the same durable job. The final GUIs ran the matching published installer payload. [Two-VM evidence](../../installer/evidence/feature8/vm-elastic-result.json) · [Active group](../../installer/evidence/feature8/vm-elastic-active.png) · [Recovery](../../installer/evidence/feature8/vm-membership-history.png) · [Completed](../../installer/evidence/feature8/vm-elastic-completed.png)

In that controlled run, pause-to-durable-solo-commit took 119.91 seconds. The 524.61-second clock since initial selection includes a stopped interval, worker restarts, deliberate host delay, and adapter export. It is unsuitable as a clean throughput comparison. Sudden laptop power loss, native-Linux automatic competing-process detection, and independent-GPU scaling remain unverified on installed hardware. Multiple disconnections, stale receipts and crash recovery passed deterministic fixtures. The supported cold Docker import budget remains 20 GiB.
