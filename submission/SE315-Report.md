# Distributed GPU training over the internet

When can a borrowed GPU finish the same fine-tuning job sooner?

Annan Khan · 506644 · BESE-15 · SE-315 Cloud Computing

## Findings

- With warm inputs, the first repeatable whole-job win was at batch **1,024**. The fixed 856 RTX / 168 T4 split won all three fresh pairs, with **1.134×** median paired speedup. [Paired runs](evidence/confirmation.json)
- At batch **2,048** with cached inputs, measured-start automatic scheduling won all three pairs against RTX-only, with **1.078×** median paired whole-job speedup including probes. [Cached runs](evidence/cached-auto.json)
- With fresh inputs at batch **2,048**, bundled delivery and prefetch reduced one fixed-split, three-update job to **327.29 s** from **417.63 s** RTX-only. [Fresh-input trials](evidence/fresh-training.json)

The study uses a Windows RTX 5060 Ti and a Google Colab Tesla T4. It measures the time to complete matched training work. Time to reach a chosen quality target remains unmeasured.

<!-- page -->

# 1. System design

The host stores the source training corpus and held-out validation data. A CPU coordinator selects the ordered global batch, gives each active GPU a disjoint list of example IDs, and serves the current adapter and only the authorized inputs. Both workers compute from the same adapter version. The guest starts the private HTTPS connection over Tailscale. The RTX worker uses the host route.

<!-- architecture -->

Each worker accumulates gradients of the **sum** of valid next-token losses over its assigned examples and returns that gradient sum and the valid-target count. At the coordinator, **global gradient = sum of worker gradient sums / sum of worker valid-target counts**. A target is counted only if its shifted label is unmasked. This weighting matters even when the workers have the same number of examples, since their unmasked targets can differ.

The CPU applies one AdamW update after all assigned workers submit matching receipts. The job, step, adapter version and assignment identify each receipt. Exact repeats are idempotent and conflicting or stale submissions are rejected. The checkpoint, optimizer state, cursor and receipts advance together. Retry after interruption uses the stored plan and version.

The automatic scheduler chooses a feasible split using measured compute and exposed exchange time. It can start from two measured probe updates, then revise the allocation at commit boundaries. The input bundle route authenticates the guest and checks plan eligibility. It sends the assigned objects in order with the original IDs, sizes and SHA-256 digests. The worker verifies all bundle objects before installing them in its cache. With prefetch enabled, one eligible next-batch preview can be staged during computation. Training waits for the committed plan and its adapter version. [Delivery and replay checks](evidence/local-replay-checks.json)

<!-- page -->

# 2. When did borrowing the T4 save time?

The matched comparisons used Qwen2.5-0.5B and rank-4 LoRA on q_proj and v_proj, alpha 8 and zero dropout. The preset kept FP32, microbatch 1, 128-token windows, and CPU AdamW at 0.0001 with zero weight decay. RTX and T4 processed the same ordered global examples as their solo reference within each comparison. The crossover tests used warm caches and prefetch off.

## Small batches lost

At batch 128, the calibrated two-GPU split achieved only **0.430×** median paired warm throughput versus RTX-only. Median whole-job times were 110.7 s RTX-only and 223.8 s fixed 127/1. At batch 32, even one guest example required a full adapter and gradient exchange. Those transfers took **17.07 s** against **0.167 s** of T4 compute. Adapter and gradient payloads were each **1,094,464 bytes** per worker per update. [Small-batch pairs](evidence/small-batch.json) · [Batch-32 calibration](evidence/calibration-32.json)

At batch **512**, calibration at 464 RTX / 48 T4 reached **1.042×** warm throughput but **0.966×** whole-job speed. At batch 256, the 255/1 candidate reached 0.841× warm and 0.839× whole-job speed. [Full-speed calibration](evidence/calibration.json)

## Batch 1,024 crossed over

The fixed 856/168 split won every fresh paired run. Each job had two warm-up and four measured updates. Pair order rotated. Whole-job timing includes launch, warm-up and evidence retrieval.

| Pair | RTX-only wall | RTX + T4 wall | Whole-job speedup |
| --- | ---: | ---: | ---: |
| 1 | 386.14 s | 336.47 s | 1.148× |
| 2 | 385.22 s | 339.72 s | 1.134× |
| 3 | 386.11 s | 342.76 s | 1.126× |

Median paired speedups were **1.134× whole job** and **1.189× warm**. The representative update at batch 1,024 shows both receipts arriving by 49.651 s and a 50.551 s commit response. The worker durations and coordinator envelope imply at least 23.744 s of compute-service overlap for that update. This larger batch gave the RTX enough computation to overlap with T4 processing and exchange. [Confirmation](evidence/confirmation.json) · [Overlap trace](evidence/overlap.json)

<!-- page -->

# 3. Did automatic scheduling work?

## A 67.82 s timing error moved work the wrong way

The original scheduler added the RTX's **67.82 s assignment-request residual** to its estimate of transfer service for the current update. The residual exceeded the coordinator's current-step interval to RTX receipt, so part of it occurred before that interval. The original estimate also mixed the current download with the previous upload. Its smoothed transfer estimate became 38.27 s for RTX and 19.95 s for T4. Despite the higher RTX compute rate, it moved the next RTX/T4 split from **31/1 to 27/5**.

Replay reproduced all **105** historical decisions. On the same input, the revised policy kept **31/1**. It pairs ingress and assignment timing from the same update, uses synchronized compute time, and uses a five-sample median after a three-sample bootstrap. The Windows-published port showed spikes that did not recur after switching to the Docker bridge. The evidence leaves the exact subsystem that caused the spikes unresolved. [Decision replay](evidence/scheduler-replay.json) · [Timing diagnostic](evidence/timing-diagnostic.json)

## Cached batch 2,048 included startup probes

The pinned corpus supplied nine disjoint full batches at this size. All modes used the same batch order and initial adapter. Automatic ran two 32/32 probe updates in a separate job, estimated a starting split and restarted training at version zero. Its starting guest shares were 436, 464 and 539. Probe work is charged to wall time and excluded from the training target count.

| Block | RTX-only wall | Automatic wall | Whole-job speedup |
| --- | ---: | ---: | ---: |
| 1 | 1,145.29 s | 1,062.12 s | 1.078× |
| 2 | 1,190.32 s | 1,083.25 s | 1.099× |
| 3 | 1,171.78 s | 1,090.97 s | 1.074× |

Automatic won all three pairs, with **1.078×** median paired speedup. Its clock includes both authority teardowns. The other modes stop timing before teardown. The independent fixed allocation ran faster in these cached blocks and its 731.76 s calibration cost was reported separately. [Primary blocks](evidence/cached-auto.json) · [Fixed calibration](evidence/fixed-2048-calibration.json) · [Training manifest](evidence/training-manifest.json)

In **one controlled WAN trial**, injected post-backward delay slowed the RTX for eight of twenty updates. Adaptive shifted work toward the T4 after four delayed commits and back toward the RTX after the first restored commit. It returned to 31/1 by the last update. The complete job took **695.7 s fixed** and **633.2 s adaptive**, or **1.099×**. [Changing-load run](evidence/changing-load.json)

<!-- page -->

# 4. What changed with fresh host data?

## One authorized bundle replaced 420 requests

The Colab CPU delivery test retrieved the same **420 verified examples** from the host under the same assignment. Timing covered retrieval and verification after the assignment had been discovered. Authentication checks rejected invalid credentials and unauthorized roles or plans.

| Delivery path | Requests | Response body bytes | Time |
| --- | ---: | ---: | ---: |
| Individual | 420 | 531,906 | 385.54 s |
| Bundle | 1 | 532,327 | 2.30 s |

The number of round trips changed by orders of magnitude while the response-body size stayed close. This was a delivery measurement on a CPU runtime. [CPU delivery measurement](evidence/cpu-delivery.json)

## Bundled fresh-input training

This was **one matched three-update comparison at batch 2,048**. Every two-GPU case used the same fixed **1,628 RTX / 420 T4** example lists. The model cache was warm and the guest example cache was empty at the start of each case. The job clock includes CPU authority and worker startup, fresh input delivery, updates, evidence retrieval and authority teardown.

| Mode | Whole job | Guest requests | Guest data-ready wait |
| --- | ---: | ---: | ---: |
| RTX-only | 417.63 s | 0 | 0.00 s |
| RTX + T4, individual | 1,626.56 s | 1,260 | 1,297.51 s |
| RTX + T4, bundled | 337.09 s | 3 | 7.46 s |
| RTX + T4, bundled and prefetched | 327.29 s | 3 | 2.53 s |

Bundling accounted for most of the improvement. With bundles held constant, prefetch saved another **9.80 s** of whole-job time. The fastest two-GPU configuration reached **1.276×** RTX-only whole-job speed in this comparison. Repeated fresh-data trials combining bundles with automatic scheduling remain open. [Matched training measurements](evidence/fresh-training.json)

<!-- page -->

# 5. Correctness and limits

## Protocol correctness and numerical parity

The six-update WAN run consumed input adapter versions 0 through 5 and committed versions 1 through 6. Each step covered the intended eight windows exactly once, with 508 valid targets per worker. Both workers used the same committed adapter version for each assignment. Reapplying the recorded receipts reproduced the CPU checkpoint bit for bit. A separate local fixture exercised stale, conflicting and duplicate receipts, restart and replay. [Six-update audit](evidence/six-update-audit.json) · [Fixture](evidence/local-replay-checks.json)

The original strict FP32 cross-device AdamW adapter-delta gate **failed** with the original atol **1e-5** and rtol **1e-4**. Three tensors failed in the one-update run. The maximum absolute delta error was **2.8813e-5** against the matched RTX reference. The original comparison recorded gradient parity passing. The diagnostic replay preserved the committed adapter bit for bit and measured differences between RTX and T4 gradients. Small gradient differences near zero were amplified by AdamW, whose epsilon was 1e-8. At update six, maximum parameter drift was **7.9582e-5** and eight tensors failed the same strict criterion. [Original parity](evidence/original-parity.json) · [Diagnostic replay](evidence/parity-diagnosis.json) · [Six-update audit](evidence/six-update-audit.json)

On the same **64 held-out windows** (8,128 valid targets) evaluated on the RTX, loss started at **3.073161001280537**. After six updates it was **3.064788870924101** RTX-only and **3.0647888521509845** WAN. This short comparison shows close held-out losses under one matched workload. It leaves long-run quality and time to a target loss open. [Held-out evaluation](evidence/six-update-audit.json)

## Interpreting the results

- **Warm throughput** counts valid targets per second inside the measured update window. **Whole-job speed** divides matched solo wall time by two-GPU wall time under the stated boundaries. Startup and input delivery can reverse a warm-throughput result.
- The confirmed crossover is specific to this RTX/T4 pair, workload, private WAN path and cache condition. Batch 1,024 was the smallest repeatable win in the tested full-speed range. Different batch sizes also change how many optimizer updates are performed per example.
- Colab returned **Service Unavailable** for A100 and L4 allocations and for the requested T4 repeat. Results for those attempts remain unavailable. The independent Windows friend-laptop test and cold onboarding timing are optional follow-ups. [A100 allocation](evidence/a100-allocation.json) · [L4 and T4 allocation](evidence/l4-t4-allocation.json)

Use the bundled offline demo to replay the recorded comparisons. The ZIP includes the evidence files linked from this report.
