# Full-speed RTX 5060 Ti / Colab T4 crossover

**Verdict.** The T4 reduced whole-job wall time in all three pairs at batch 1024, the smallest batch with a confirmed repeatable win in this experiment. Median paired speedups were 1.189× warm and 1.134× whole job.

The fixed-work comparison uses pinned Qwen2.5-0.5B with LoRA rank 4, alpha 8, dropout zero, FP32, microbatch 1, 128-token windows, CPU AdamW at 1e-4 with zero weight decay, warm caches and prefetch off. Both workers ran without artificial delay or imposed contention. RTX uses the coordinator Docker bridge. The T4 uses private Tailscale HTTPS.

## Calibration

| Batch | Guest examples | RTX-only targets/s | Two-GPU targets/s | Warm speedup | Whole-job speedup | RTX compute saved per step | Commit time saved per step |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 1 | 2006.5 | 1687.7 | 0.841× | 0.839× | -0.012 s | -3.061 s |
| 256 | 16 | 2006.5 | 1459.8 | 0.728× | 0.794× | 0.731 s | -6.068 s |
| 512 | 24 | 2115.8 | 2202.3 | 1.041× | 0.961× | 1.250 s | 1.208 s |
| 512 | 48 | 2115.8 | 2203.6 | 1.042× | 0.966× | 2.346 s | 1.225 s |
| 512 | 72 | 2115.8 | 2050.2 | 0.969× | 0.958× | 3.740 s | -0.983 s |
| 1024 | 96 | 2169.4 | 2380.0 | 1.097× | 1.037× | 4.878 s | 5.306 s |
| 1024 | 168 | 2169.4 | 2578.2 | 1.188× | 1.117× | 8.631 s | 9.505 s |
| 1024 | 224 | 2169.4 | 2503.9 | 1.154× | 1.110× | 11.651 s | 8.010 s |

Selection: batch 1024 with 168 guest examples. Highest same-batch measured calibration warm speedup. The predeclared candidates were retained.

## Measured dispatch and receipt ordering

Batch 512, step 1. Coordinator elapsed time is measured from its first dispatch. Dispatch write completion marks the socket write, and receipt means the result body was read and parsed.

| Worker | Dispatch start s | Dispatch write end s | Result headers s | Result body ready s | Worker compute s | Adapter download s | Gradient upload s |
|---|---:|---:|---:|---:|---:|---:|---:|
| host | 0.000 | 0.003 | 28.411 | 28.412 | 24.548 | 0.006 | 0.015 |
| guest | 0.431 | 0.434 | 13.234 | 26.628 | 8.956 | 2.839 | 14.784 |

The result handler completed after commit at 29.750 s. CPU aggregation, AdamW and durable checkpoint took 1.217 s. The sum of worker-local synchronized compute durations implies at least 3.754 s overlap in their measured compute-service intervals. This bound uses elapsed durations within a common coordinator dispatch-to-commit envelope.

Batch 1024, step 2. Coordinator elapsed time is measured from its first dispatch. Dispatch write completion marks the socket write, and receipt means the result body was read and parsed.

| Worker | Dispatch start s | Dispatch write end s | Result headers s | Result body ready s | Worker compute s | Adapter download s | Gradient upload s |
|---|---:|---:|---:|---:|---:|---:|---:|
| host | 0.000 | 0.003 | 49.650 | 49.651 | 44.832 | 0.005 | 0.015 |
| guest | 0.228 | 0.230 | 33.613 | 47.062 | 29.462 | 2.867 | 15.109 |

The result handler completed after commit at 50.551 s. CPU aggregation, AdamW and durable checkpoint took 0.774 s. The sum of worker-local synchronized compute durations implies at least 23.744 s overlap in their measured compute-service intervals. This bound uses elapsed durations within a common coordinator dispatch-to-commit envelope.

[All diagnostic clock measurements](../../evidence/adaptive/fullspeed/overlap-diagnostic.json)

## Fresh paired confirmation

The two modes ran in rotating order, with two warm-ups and four measured updates per job. Warm speed uses the coordinator update clock and whole-job time includes authority startup, worker startup, warm-up and evidence retrieval.

| Pair | RTX-only wall s / warm targets/s | RTX+T4 wall s / warm targets/s | Warm speedup | Whole-job speedup | RTX compute saved / commit time saved per step |
|---:|---:|---:|---:|---:|---:|
| 1 | 386.14 / 2164.1 | 336.47 / 2578.9 | 1.192× | 1.148× | 8.863 / 9.666 s |
| 2 | 385.22 / 2174.0 | 339.72 / 2576.7 | 1.185× | 1.134× | 8.581 / 9.350 s |
| 3 | 386.11 / 2165.9 | 342.76 / 2575.9 | 1.189× | 1.126× | 8.705 / 9.557 s |

The two-GPU jobs also spent a median 8.09 s less outside the measured updates in these pairs. That interval includes setup, warm-up and evidence retrieval.

## Revised adaptive follow-up

RTX allocations by update were [512, 512, 512, 640, 768, 852, 854, 856, 856, 857]. The fixed comparison used 856 RTX examples. Adaptive achieved 0.837× fixed warm throughput and 0.751× fixed whole-job speed over the matched longer trial.
Adaptive first reached within 16 examples of the calibrated allocation after 5 committed updates.
The final three update medians were 51.46 s adaptive and 50.59 s fixed.

[Per-update allocation and timing](../../evidence/adaptive/fullspeed/adaptive.json)

## Scope and correctness

All 19 completed trials and 89 updates were checked for exact disjoint coverage, valid-target totals, matching versions, finite loss and one commit. The coordinator checks finite gradient tensors. Serialized adapter and gradient sizes were each 1,094,464 bytes per worker at all tested batches. At batch 1,024, the frozen training set supplies one unique full-set batch per update. The confirmed crossover satisfied the experimental gate at 1,024. A 2,048-example run would additionally require extending the frozen window set.

These are fixed same-batch workloads. Time to reach a target validation loss across different batch sizes remains a separate experiment. The previous strict cross-device parity failure is preserved.

fs-b2-1024-0 replayed its recorded receipts to a bitwise-identical CPU AdamW checkpoint. RTX held-out loss over 8,128 targets was 3.0731610013 → 3.0561161567.

fs-b2-1024-168 replayed its recorded receipts to a bitwise-identical CPU AdamW checkpoint. RTX held-out loss over 8,128 targets was 3.0731610013 → 3.0561162881.

fs-final-fixed-1024-168 replayed its recorded receipts to a bitwise-identical CPU AdamW checkpoint. RTX held-out loss over 8,128 targets was 3.0731610013 → 3.0426292870.

fs-final-adaptive-1024 replayed its recorded receipts to a bitwise-identical CPU AdamW checkpoint. RTX held-out loss over 8,128 targets was 3.0731610013 → 3.0426294785.

Colab account balance fell from 389.09 to 387.30 units (1.79 account-wide) over 1.59 h, including allocation attempts. Post-cleanup burn was 0.00/hr.
[t4-cleanup.log](../../evidence/adaptive/fullspeed/t4-cleanup.log)

Executed runner: python -u fullspeed.py. Regenerate the report with python fullspeed_report.py. Raw worker and coordinator event traces are stored locally under the job names in the ledger. The authenticated worker used the pinned image source and native Colab environment.

[plan.json](../../evidence/adaptive/fullspeed/plan.json) · [completed.jsonl](../../evidence/adaptive/fullspeed/completed.jsonl) · [calibration.json](../../evidence/adaptive/fullspeed/calibration.json) · [confirmation.json](../../evidence/adaptive/fullspeed/confirmation.json) · [receipt-validation.json](../../evidence/adaptive/fullspeed/receipt-validation.json) · [representative-manifest.json](../../evidence/adaptive/fullspeed/representative-manifest.json) · [t4-https.log](../../evidence/adaptive/fullspeed/t4-https.log)
