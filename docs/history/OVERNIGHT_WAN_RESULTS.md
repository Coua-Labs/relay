# Overnight WAN scheduler and crossover results

**Verdict.** The closest two-GPU median was 0.430× RTX-only at batch 128 (fixed). RTX-only led at every completed batch size.

## Original allocation diagnosis

All 105 historical assignments replayed exactly. Host and guest worker logs agreed with the receipt role, assigned IDs, completed valid targets and adapter version. Host was the RTX 5060 Ti Docker worker. The authenticated guest identified itself as a Tesla T4.

| Block, observed step | RTX/T4 before | RTX assignment component | Transfer EMA RTX / T4 | Original next | Revised next on same inputs |
|---|---:|---:|---:|---:|---:|
| 1, 4 | 31/1 | 67.82 s | 38.27 / 19.95 s | 27/5 | 31/1 |
| 2, 5 | 16/16 | 69.03 s | 38.88 / 17.16 s | 12/20 | 20/12 |
| 3, 5 | 16/16 | 68.22 s | 38.49 / 16.61 s | 12/20 | 20/12 |

In block 1, the controller interpreted a 67.82 s RTX assignment-request residual as transfer service. Its EMA reached 38.27 s for RTX versus 19.95 s for T4 despite estimated compute rates of 1,967 versus 716 valid targets/s. It moved 31/1 to 27/5 because its model reduced the predicted slowest finish from 40.27 s to 40.01 s. The revised replay kept 31/1.

The first measured splits after warm-up were 27/5, 16/16, and 16/16 across the three historical blocks. The audit records both the state that selected those splits and the subsequent uneven decisions.

The original compute-service clock includes adapter installation, synchronized backward, result serialization and deliberate delay. Barrier polling is tracked separately after submission. The accepted assignment RPC excludes queue and service time measured inside the handler. Its residual can include delays outside the handler. The traces show receipt order and worker-local durations, but do not establish overlapping CUDA intervals or the precise cause of the 68 s spikes. The legacy transfer estimator also combined the current download with the prior upload. The revised opt-in policy pairs current assignment with current ingress, uses a five-sample median and a three-sample bootstrap, and bases compute on synchronized gradient time plus deliberate delay. An isolated 68 s spike now passes the focused regression. Sustained latency still enters the estimate.

The earlier 2,252.65 targets/s measured in-process model work and CPU AdamW. The WAN-suite RTX-only result of 1,221.47 included assignment and receipt handling, serialization, durable commits and its worker route. GPU compute was similar, about 1.75 s in the WAN suite versus a 1.78 s earlier in-process update. Overnight ratios use only contemporaneous same-path baselines.

[105-step replay and timing evidence](../../evidence/adaptive/overnight/historical-replay.json)

The RTX request residuals exceeded the coordinator's full current-step time to result receipt in all three worked decisions. An assignment must finish before its result can arrive, so at least 10.1, 19.7, 11.4 seconds respectively lay before the current commit interval. This uses elapsed durations and causal ordering without aligning machine clocks.

The timing diagnostic also compares the unchanged equal split at warm batch 32. RTX assignment p95 was 69.61 s through the earlier Windows-published port (39 of 90 samples over 1 s) and 4.1 ms over the overnight Docker bridge (0 of 21 over 1 s). This before/after comparison identifies a path where the spikes did not recur. It does not identify the underlying subsystem or exact GPU overlap.

[Elapsed-clock diagnostic](../../evidence/adaptive/overnight/timing-diagnostic.json)

## Fixed calibration

Two warm-ups and four measured updates per split. The fastest two-worker calibration is selected, with ties favoring more RTX work. Receipt offsets use the coordinator clock and include data sent before the receipt. They are not raw cross-machine timestamp differences.

| Batch | RTX/T4 | Targets/s | s/update | RTX compute s | T4 compute s | RTX receipt s | T4 receipt s | Whole job s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 32/0 | 1227.6 | 3.31 | 1.860 | — | 2.075 | — | 48.0 |
| 32 | 31/1 | 206.0 | 19.73 | 1.849 | 0.167 | 2.063 | 18.397 | 152.4 |
| 32 | 30/2 | 205.1 | 19.81 | 1.735 | 0.323 | 1.933 | 18.450 | 144.7 |
| 32 | 28/4 | 201.0 | 20.22 | 1.620 | 0.660 | 1.815 | 18.791 | 146.9 |
| 32 | 24/8 | 194.7 | 20.87 | 1.447 | 1.351 | 1.620 | 19.510 | 149.8 |
| 32 | 16/16 | 180.9 | 22.46 | 1.016 | 2.634 | 1.142 | 20.826 | 161.3 |
| 64 | 64/0 | 1645.5 | 4.94 | 3.335 | — | 3.717 | — | 55.2 |
| 64 | 63/1 | 412.5 | 19.70 | 3.480 | 0.171 | 3.868 | 18.338 | 143.6 |
| 64 | 60/4 | 402.9 | 20.17 | 3.390 | 0.645 | 3.766 | 18.763 | 146.7 |
| 64 | 56/8 | 386.3 | 21.04 | 3.096 | 1.464 | 3.460 | 19.647 | 151.2 |
| 64 | 48/16 | 366.6 | 22.17 | 2.652 | 2.524 | 2.959 | 20.703 | 164.4 |
| 64 | 32/32 | 330.1 | 24.62 | 1.905 | 5.033 | 2.124 | 23.312 | 176.8 |
| 128 | 128/0 | 1865.9 | 8.71 | 6.743 | — | 7.495 | — | 77.8 |
| 128 | 127/1 | 803.3 | 20.24 | 6.843 | 0.210 | 7.595 | 18.651 | 145.4 |
| 128 | 124/4 | 787.2 | 20.65 | 6.668 | 0.844 | 7.398 | 19.250 | 149.4 |
| 128 | 112/16 | 713.5 | 22.78 | 6.048 | 2.971 | 6.703 | 21.445 | 170.4 |
| 128 | 96/32 | 616.4 | 26.37 | 5.227 | 6.494 | 5.796 | 24.973 | 186.7 |
| 128 | 64/64 | 514.2 | 31.61 | 3.461 | 11.675 | 3.852 | 30.275 | 214.0 |

Batch 32 selected 31/1. It saved 0.011 s of RTX compute and -16.421 s end to end per step (positive is faster).

Batch 64 selected 63/1. It saved -0.145 s of RTX compute and -14.764 s end to end per step (positive is faster).

Batch 128 selected 127/1. It saved -0.100 s of RTX compute and -11.523 s end to end per step (positive is faster).

One guest example still transferred a 1,094,464-byte adapter and a 1,094,464-byte gradient. The measured guest download plus upload took 17.07 s and its example took 0.167 s to compute. **Prediction:** under fixed transfer and linear RTX compute, perfect overlap and zero coordinator overhead would still require about 296 RTX examples per update to outrun that one-example guest branch. This is a necessary condition.

**Network prediction for batch 128:** the solo update took 8.49 s. After reserving 0.21 s for one T4 example, an optimistic guest exchange budget is 8.28 s, versus 17.17 s observed. This requires at least 2.07× faster application exchange before extra coordinator work.

## Fresh paired throughput

Three warm-ups and seven measured updates per mode and block were declared before running. Global batches, initialization and prefetch-off warm-cache state match within a batch size. RTX used the same Docker bridge path in all overnight modes. T4 used private HTTPS. Whole-job wall includes startup, warm-up and log retrieval. Calibration costs are above.

Cold onboarding is separate. The earlier Colab smoke fetched 999,602,892 bytes of pinned model, tokenizer and metadata from the host over private HTTPS. Overnight used the same pinned files, verified in a preloaded cache, and placed only the benchmark’s training examples in the guest cache before timing. Each completed trial recorded zero training-object misses. No cold WAN time is included in the tables.

| Batch | Mode | Final RTX/T4 per block | Targets/s per block | Median targets/s | Median wall s | Median paired / equal | Median paired / RTX |
|---:|---|---|---|---:|---:|---:|---:|
| 32 | solo | 32/0, 32/0, 32/0 | 1318.7, 1324.5, 1314.2 | 1318.7 | 56.6 | 7.247× | 1.000× |
| 32 | equal | 16/16, 16/16, 16/16 | 181.9, 182.8, 181.9 | 181.9 | 249.9 | 1.000× | 0.138× |
| 32 | fixed | 31/1, 31/1, 31/1 | 203.3, 206.7, 206.7 | 206.7 | 223.8 | 1.131× | 0.156× |
| 32 | adaptive | 31/1, 31/1, 31/1 | 200.1, 201.6, 199.8 | 200.1 | 234.3 | 1.100× | 0.152× |
| 64 | solo | 64/0, 64/0, 64/0 | 1647.0, 1649.9, 1648.5 | 1648.5 | 75.0 | 5.013× | 1.000× |
| 64 | equal | 32/32, 32/32, 32/32 | 328.5, 330.7, 319.5 | 328.5 | 274.7 | 1.000× | 0.199× |
| 64 | fixed | 63/1, 63/1, 63/1 | 413.6, 413.7, 413.8 | 413.7 | 223.2 | 1.259× | 0.251× |
| 64 | adaptive | 63/1, 63/1, 63/1 | 391.4, 390.5, 392.7 | 391.4 | 245.7 | 1.191× | 0.238× |
| 128 | solo | 128/0, 128/0, 128/0 | 1914.5, 1904.5, 1914.4 | 1914.4 | 110.7 | 3.702× | 1.000× |
| 128 | equal | 64/64, 64/64, 64/64 | 515.8, 521.4, 517.1 | 517.1 | 341.0 | 1.000× | 0.270× |
| 128 | fixed | 127/1, 127/1, 127/1 | 822.8, 823.1, 822.6 | 822.8 | 223.8 | 1.591× | 0.430× |
| 128 | adaptive | 127/1, 127/1, 127/1 | 726.8, 726.6, 727.8 | 726.8 | 276.5 | 1.408× | 0.380× |

![Throughput plot](../../evidence/adaptive/overnight/throughput.png)

## Changing availability

Real WAN controlled post-backward delay used six normal, eight delayed and six restored updates. Both began at 31/1. Whole-job wall was 695.7 s fixed and 633.2 s adaptive (1.099×).
Adaptive RTX allocation by phase was [31, 31, 31, 31, 31, 31], [31, 31, 31, 31, 27, 23, 19, 16], and [12, 16, 20, 24, 28, 31]. All transition steps are included.
Adaptive RTX service rate was 1697 → 76 → 1614 valid targets/s including the injected delay. The first shift came at zero-based step 10 after four delayed commits. It first shifted work back at step 15 after one restored commit, and returned to 31/1 at step 19. This is one fixed/adaptive pair.

![Allocation plot](../../evidence/adaptive/overnight/allocation.png)

## Correctness, budget and demo

Completed trials checked disjoint membership, matching versions, valid target counts, finite losses and one commit per step. The original six-step protocol pass and strict parity failure at atol 1e-5 and rtol 1e-4 are unchanged. Its initial / RTX final / WAN final held-out losses remain 3.073161001280537 / 3.064788870924101 / 3.0647888521509845.

on-b128-1-fixed reproduced its CPU AdamW checkpoint bit for bit. RTX held-out loss over 8,128 targets was 3.0731610013 → 3.0468093279.

on-b128-1-solo reproduced its CPU AdamW checkpoint bit for bit. RTX held-out loss over 8,128 targets was 3.0731610013 → 3.0468092303.

on-b128-1-adaptive reproduced its CPU AdamW checkpoint bit for bit. RTX held-out loss over 8,128 targets was 3.0731610013 → 3.0468093767.

on-b128-1-equal reproduced its CPU AdamW checkpoint bit for bit. RTX held-out loss over 8,128 targets was 3.0731610013 → 3.0468093166.

on-delay-fixed reproduced its CPU AdamW checkpoint bit for bit. RTX held-out loss over 8,128 targets was 3.0731610013 → 3.0245129968.

on-delay-adaptive reproduced its CPU AdamW checkpoint bit for bit. RTX held-out loss over 8,128 targets was 3.0731610013 → 3.0245130982.

These are short-run losses on the same 64 validation windows.
[receipt-validation.json](../../evidence/adaptive/overnight/receipt-validation.json)

Colab displayed 393.53 → 389.09 units, a 4.44 account-wide debit over 3.53 h. Other account activity limits T4 attribution. Post-stop burn was 0.00/h.
[t4-cleanup.log](../../evidence/adaptive/overnight/t4-cleanup.log)

For the instructor, run this on the experiment host with the saved traces:

    python overnight_audit.py

It replays all 105 decisions. Block 1 prints original 31/1 to 27/5 and revised 31/1. The saved trace and plots provide an offline demo.

On a checkout without the original host logs or model, open the linked historical-replay JSON and inspect worked_transition for each block. The two PNGs and completed trial ledger are already included in the branch.

Branch experiment/wan-scheduler-crossover, source snapshot 5210a3381832a867f37922c95886efb1243f1acf. The detached run used python -u overnight.py. Run python overnight_report.py to regenerate this report from finished records.

[plan.json](../../evidence/adaptive/overnight/plan.json) · [local trial ledger](../../evidence/adaptive/overnight/completed.jsonl) · [guest HTTPS proof](../../evidence/adaptive/overnight/t4-https.log) · [runner](../../overnight.py)
