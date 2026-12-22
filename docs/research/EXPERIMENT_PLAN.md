# Experiment plan for reducing synchronization stalls

**Hypothesis.** Reduce exposed global-update overhead by 70% while maintaining quality and recovery guarantees. This is an experimental target. The [historical WAN measurements](../BENCHMARKS.md) used 0.6.0rc2 and are context only.

## Establish the baseline

Instrument [Session commit code](../../session.py) around receipt arrival, gradient decode and reduction, optimizer arithmetic, state copy, serialization, SQLite commit, broadcast and next useful forward pass. The existing optimizer_commit_seconds timer starts after reduction and includes persistence. Use monotonic clocks locally and trace IDs across machines. Synchronize GPU timing only at measurement boundaries.

Report separately the wait for the last useful contribution and the time after it when the next step cannot progress due to global work. Count overlapping intervals once on the job critical path. Also report idle GPU-seconds by reason. Do not sum those as elapsed time.

For matched work define E as total exposed global-update seconds. Report 1 - E_candidate / E_baseline when the baseline is positive. Reducing 100 minutes to 30 saves 70% of that component. With 100 additional minutes unchanged, the job falls from 200 to 130 minutes, a 35% reduction.

## Run in order

| Stage | Change one factor | Required control |
| --- | --- | --- |
| 1 | Overlap independent input staging and recovery snapshots | Preserve durable commit and replay semantics |
| 2 | Parallelize reduction or partition optimizer state if arithmetic dominates | Compare weights, moments, clipping, schedules and restart behavior |
| 3 | Test [periodic local updates](ASYNCHRONOUS_TRAINING.md) at 1, 2, 4, 8, 16 and 32 steps | Compare synchronous and fixed-weight accumulation at matched examples |
| 4 | Introduce bounded lag and coordinator backpressure | Track stale rejections, queue growth, drift and wasted work |
| 5 | Adapt the interval to measured waiting, drift and queue depth | Beat the best fixed setting on held-out network traces |

Start with a small supervised model and Qwen LoRA. Include balanced and skewed data, equal and slow workers, stable and variable links, and the [failure drills](ADAPTIVE_CHECKPOINTING.md). Simulated workers can validate logic. Report performance on independent hardware separately.

Before running, freeze dataset splits, sample budgets, evaluation cadence, target quality, tolerance, timeout and seeds. Use at least three paired seeds per shortlisted configuration. Save per-run results, including failures. Compare wall time to target, fixed-work quality, peak VRAM, energy or GPU-hours where available, network bytes and recovery loss. Report runs that miss the target explicitly. Reject changes that double-count inputs, break resume, grow the queue without bound or trade away the agreed quality threshold.
