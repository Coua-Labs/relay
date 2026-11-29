# Overnight WAN scheduler and crossover results

**Verdict.** Historical scheduler replay verified. Fresh three-block results are pending.

## Original allocation diagnosis

All 105 historical assignments replayed exactly. Host and guest worker logs agreed with the receipt role, assigned IDs, completed valid targets and adapter version. Host was the RTX 5060 Ti Docker worker. The authenticated guest identified itself as a Tesla T4.

| Block, observed step | RTX/T4 before | RTX assignment component | Transfer EMA RTX / T4 | Original next | Revised next on same inputs |
|---|---:|---:|---:|---:|---:|
| 1, 4 | 31/1 | 67.82 s | 38.27 / 19.95 s | 27/5 | 31/1 |
| 2, 5 | 16/16 | 69.03 s | 38.88 / 17.16 s | 12/20 | 20/12 |
| 3, 5 | 16/16 | 68.22 s | 38.49 / 16.61 s | 12/20 | 20/12 |

In block 1, the controller interpreted a 67.82 s RTX assignment-request residual as transfer service. Its EMA reached 38.27 s for RTX versus 19.95 s for T4 despite estimated compute rates of 1,967 versus 716 valid targets/s. It moved 31/1 to 27/5 because its model reduced the predicted slowest finish from 40.27 s to 40.01 s. The revised replay kept 31/1.

The original compute-service clock includes adapter installation, synchronized backward, result serialization and deliberate delay. Barrier polling is tracked separately after submission. The accepted assignment RPC excludes queue and service time measured inside the handler. Its residual can include delays outside the handler. The traces show receipt order and worker-local durations, but do not establish overlapping CUDA intervals or the precise cause of the 68 s spikes. The legacy transfer estimator also combined the current download with the prior upload. The revised opt-in policy pairs current assignment with current ingress, uses a five-sample median and a three-sample bootstrap, and bases compute on synchronized gradient time plus deliberate delay. An isolated 68 s spike now passes the focused regression. Sustained latency still enters the estimate.

The earlier 2,252.65 targets/s measured in-process model work and CPU AdamW. The WAN-suite RTX-only result of 1,221.47 included assignment and receipt handling, serialization, durable commits and its worker route. GPU compute was similar, about 1.75 s in the WAN suite versus a 1.78 s earlier in-process update. Overnight ratios use only contemporaneous same-path baselines.

[105-step replay and timing evidence](evidence/adaptive/overnight/historical-replay.json)

## Fixed calibration

Two warm-ups and four measured updates per split. The fastest two-worker calibration is selected, with ties favoring more RTX work. Receipt offsets use the coordinator clock and include data sent before the receipt. They are not raw cross-machine timestamp differences.

| Batch | RTX/T4 | Targets/s | s/update | RTX compute s | T4 compute s | RTX receipt s | T4 receipt s | Whole job s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 32/0 | 1227.6 | 3.31 | 1.860 | — | 2.075 | — | 48.0 |
| 32 | 31/1 | 206.0 | 19.73 | 1.849 | 0.167 | 2.063 | 18.397 | 152.4 |

## Fresh paired throughput

Three warm-ups and seven measured updates per mode and block were declared before running. Global batches, initialization and prefetch-off warm-cache state match within a batch size. RTX used the same Docker bridge path in all overnight modes. T4 used private HTTPS. Whole-job wall includes startup, warm-up and log retrieval. Calibration costs are above.

| Batch | Mode | Final RTX/T4 per block | Targets/s per block | Median targets/s | Median wall s | Median paired / equal | Median paired / RTX |
|---:|---|---|---|---:|---:|---:|---:|

![Throughput plot](evidence/adaptive/overnight/throughput.png)

## Changing availability

The dashed lines are a modeled controlled-rate replay. No complete measured changing-load pair was available.
[controlled-model-replay.json](evidence/adaptive/overnight/controlled-model-replay.json)

![Allocation plot](evidence/adaptive/overnight/allocation.png)

## Correctness, budget and demo

Completed trials checked disjoint membership, matching versions, valid target counts, finite losses and one commit per step. The original six-step protocol pass and strict parity failure at atol 1e-5 and rtol 1e-4 are unchanged. Its initial / RTX final / WAN final held-out losses remain 3.073161001280537 / 3.064788870924101 / 3.0647888521509845.

Fresh receipt replay and validation are pending.

For the instructor, run this on the experiment host with the saved traces:

    python overnight_audit.py

It replays all 105 decisions. Block 1 prints original 31/1 to 27/5 and revised 31/1. The saved trace and plots provide an offline demo.

Branch experiment/wan-scheduler-crossover, source snapshot 57a6a178b64babe2534310a0802b0931199f737f. The detached run used python -u overnight.py. Run python overnight_report.py to regenerate this report from finished records.

[plan.json](evidence/adaptive/overnight/plan.json) · [local trial ledger](evidence/adaptive/overnight/completed.jsonl) · [guest HTTPS proof](evidence/adaptive/overnight/t4-https.log) · [runner](overnight.py)
