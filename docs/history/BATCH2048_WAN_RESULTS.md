# Batch-2,048 automatic scheduling experiment

**Verdict.** Automatic won 3/3 warm-cache whole-job pairs, with median speedup 1.078× versus RTX-only.

The published batch-1,024 result remains the reference at 1.134× median whole-job speedup for the calibrated 856/168 split. [Batch-1,024 report](FULLSPEED_WAN_RESULTS.md).

The pinned source produced 2,517,233 tokens and 19,665 distinct full 128-token windows. It supports only **9** disjoint complete batches at 2,048. The primary plan assigns each of those batches once per job. Each batch contains 260,096 valid shifted targets. The original training prefix matches, and the held-out validation file was copied byte-for-byte.

[training-manifest.json](../../evidence/adaptive/batch2048/training-manifest.json) · [training-manifest.sha256](../../evidence/adaptive/batch2048/training-manifest.sha256) · [plan.json](../../evidence/adaptive/batch2048/plan.json)

## Primary warm-cache comparison

Both physical GPUs used pinned Qwen LoRA in FP32 at microbatch 1. The timed jobs used identical starting adapter, ordered batches and CPU AdamW settings. The warmed guest cache contained the feasible equal-start guest tails; all cached comparisons checked for zero input misses and all timed optimizer commits covered the manifest sequence.

Equal-start uses the existing robust scheduler. Automatic measures a separate two-update 32/32 probe from the same checkpoint, computes a starting split from per-example compute and exchange times, then trains from the version-zero checkpoint. The automatic wall clock includes both launches, the probe, and both local authority teardowns. The other clocks end after evidence retrieval and before local authority teardown, a conservative boundary for automatic. Probe examples are excluded from the measured training targets. Fixed runs use an independent calibration and charge its cost separately.

| Block | Mode | Whole-job seconds | Updates 2+ targets/s | Guest allocations by update | Probe job seconds |
|---:|---|---:|---:|---|---:|
| 1 | solo | 1145.29 | 2097.0 | 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.00 |
| 1 | equal-start | 1318.61 | 1901.5 | 1024, 1024, 1024, 768, 512, 391, 376, 374, 367 | 0.00 |
| 1 | automatic | 1062.12 | 2517.8 | 436, 436, 436, 396, 388, 392, 396, 405, 407 | 77.29 |
| 1 | fixed | 962.98 | 2515.7 | 416, 416, 416, 416, 416, 416, 416, 416, 416 | 0.00 |
| 2 | solo | 1190.32 | 2005.2 | 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.00 |
| 2 | equal-start | 1338.62 | 1879.4 | 1024, 1024, 1024, 768, 512, 425, 417, 397, 394 | 0.00 |
| 2 | automatic | 1083.25 | 2461.9 | 464, 464, 464, 430, 414, 398, 399, 399, 404 | 76.77 |
| 2 | fixed | 954.19 | 2538.7 | 416, 416, 416, 416, 416, 416, 416, 416, 416 | 0.00 |
| 3 | solo | 1171.78 | 2039.9 | 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.00 |
| 3 | equal-start | 1331.51 | 1880.3 | 1024, 1024, 1024, 768, 512, 486, 484, 466, 457 | 0.00 |
| 3 | automatic | 1090.97 | 2427.3 | 539, 539, 539, 477, 447, 421, 426, 419, 420 | 64.81 |
| 3 | fixed | 954.85 | 2544.4 | 416, 416, 416, 416, 416, 416, 416, 416, 416 | 0.00 |

Median whole-job times in seconds were solo 1171.78, equal-start 1331.51, automatic 1083.25, fixed 954.85.

Paired automatic/RTX-only wall ratios were 1.078×, 1.099×, 1.074×.
[primary.json](../../evidence/adaptive/batch2048/primary.json)

The independent fixed calibration selected 1632/416 RTX/T4 at a total cost of 731.76 s. The second update selected the candidate, with the first update excluded from that ranking.
[fixed-calibration.json](../../evidence/adaptive/batch2048/fixed-calibration.json)

| T4 examples | Calibration whole-job s | Second-update targets/s |
|---:|---:|---:|
| 320 | 256.57 | 2371.7 |
| 416 | 231.42 | 2637.5 |
| 512 | 243.77 | 2359.5 |

## Fresh training input delivery

This separate comparison uses the same three successive manifest batches in all modes. Each T4 run started the training job with no cached examples, including those fetched by its startup probe. The model remained cached.

| Mode | Whole-job s | Guest training input bytes | Guest probe input bytes | Guest data-ready wait s | Guest allocations |
|---|---:|---:|---:|---|---|
| solo | 420.66 | 0 | 0 |  | 0, 0, 0 |
| off | 1877.41 | 1,864,466 | 81,114 | 490.38, 441.86, 439.70 | 489, 489, 489 |
| on | 1442.36 | 1,603,280 | 81,114 | 367.38, 289.46, 291.62 | 420, 420, 420 |

Fresh off versus its matched RTX-only wall clock was 0.224×.
Prefetch on versus off was 1.302×. Prefetch on versus RTX-only was 0.292×.
Prefetch overlapped worker computation for 151.84 s and invalidated 0 tentative plans. The independent startup probes assigned different T4 shares. The wall-clock difference reflects both scheduling and prefetch.

[fresh.json](../../evidence/adaptive/batch2048/fresh.json)

## Correctness, evidence and cleanup

Coverage, valid-target totals, version, commit uniqueness, no injected delay, and adapter/gradient sizes were checked in the live runner. The coordinator rejects nonfinite gradients. The original strict cross-device parity failure remains preserved. This experiment measures equivalent fixed work and does not compare time to a validation-loss target.

b48-b0-solo-pair replayed bit for bit. RTX held-out loss over 8,128 targets was 3.0731610013 → 3.0461306647.

b48-b0-equal-start-r2 replayed bit for bit. RTX held-out loss over 8,128 targets was 3.0731610013 → 3.0461306459.

b48-b0-automatic replayed bit for bit. RTX held-out loss over 8,128 targets was 3.0731610013 → 3.0461306384.

b48-b0-fixed replayed bit for bit. RTX held-out loss over 8,128 targets was 3.0731610013 → 3.0461307398.

b48-fresh-off replayed bit for bit. RTX held-out loss over 8,128 targets was 3.0731610013 → 3.0650814049.

b48-fresh-on replayed bit for bit. RTX held-out loss over 8,128 targets was 3.0731610013 → 3.0650813711.

Account-wide Colab debit across allocation attempts was 7.13 units. The latest active window was 4.92 h. Post-stop burn was 0.00/h.
[t4-cleanup.log](../../evidence/adaptive/batch2048/t4-cleanup.log)

Earlier replacement lifecycle: Replacement T4 approval was not observed within ten minutes.
[retry-lifecycle.log](../../evidence/adaptive/batch2048/retry-lifecycle.log)

The first runtime was lost before its equal-start trial committed. Recovered trials used the phone-approved replacement and a fresh paired RTX-only baseline.
[initial-runtime-loss.json](../../evidence/adaptive/batch2048/initial-runtime-loss.json)

Executed commands: python batch2048_data.py and python -u batch2048.py. Regenerate this report with python batch2048_report.py. Raw manifests, logs and optimizer evidence are stored under the trial names in the ledger.

[completed.jsonl](../../evidence/adaptive/batch2048/completed.jsonl) · [t4-https.log](../../evidence/adaptive/batch2048/t4-https.log) · [warm-cache.json](../../evidence/adaptive/batch2048/warm-cache.json) · [receipt-validation.json](../../evidence/adaptive/batch2048/receipt-validation.json) · [initial-receipt-validation.json](../../evidence/adaptive/batch2048/initial-receipt-validation.json)
