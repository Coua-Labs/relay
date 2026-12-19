# Scheduling and performance

The scheduler uses the staged model and example sizes, trainable bytes, encoded gradient traffic and estimated CPU optimizer state. It considers device memory, measured preflight reservations, compatible timing history, measured transfer rates, round trips and outstanding cache misses. Its remaining-work estimate includes model setup, calibration, time spent waiting for inputs, synchronization and observed recovery overhead. A device with insufficient memory or a duplicate physical GPU identity is excluded from automatic lending. Completion estimates require compatible observations.

Generic workloads calibrate candidate microbatches on the worker within its configured limit. The cache binds the validated precision and microbatch to the workload, model, device, runtime and worker implementation. Reuse also checks available VRAM. FP16 retries at lower loss scales when gradients overflow, and a non-finite mixed-precision result retries in FP32. CUDA allocation failure during work retries with microbatch one. Optimizer reductions and parameter updates stay in FP32. The default remains standard FP32.

## Matched CUDA trials

One RTX 5060 Ti ran a prewarmed local CUDA process with a real SQLite authority. Each pair used identical inputs, initial state and batch 16. The baseline used FP32 at microbatch 4. The tuned path used Auto and selected BF16. Each cell is the median baseline-to-tuned wall time ratio of three paired trials under the indicated calibration-cache condition. The timed interval covers authority creation, GPU model setup, calibration, training commits and evaluation. Docker process startup and application submission are outside this interval.

| Trainable parameters | Updates | Cold calibration | Cached calibration |
| ---: | ---: | ---: | ---: |
| 2,185 | 10 | 1.003× | 1.130× |
| 2,185 | 50 | 1.226× | 1.177× |
| 2,185 | 100 | 1.271× | 1.356× |
| 173,185 | 10 | 1.023× | 1.008× |
| 173,185 | 50 | 1.073× | 1.067× |
| 173,185 | 100 | 0.986× | 1.096× |

The larger 100-update job took about 1.4% longer at the cold median. The largest held-out loss difference across the paired trials was 0.000576. In this prewarmed process the measured calibration stage took 13–27 ms with a cold calibration cache and 0.17–0.29 ms with a validated cache entry. These timings describe the two measured tensor workloads. The earlier 15-second first-use calibration belongs to a different runtime and model setup.

FP32, BF16 and FP16 each completed the numerical quality check for causal LoRA, vision, tabular regression and the approved custom example. The largest relative gradient norm error was 1.862%, from BF16 on vision. The largest measured held-out loss difference from FP32 was under 0.000231. The controlled fault fixture exercised unscaling retries, FP32 fallback and recovery at microbatch one.

On the small workload at 10 updates, the single-run local, equal, fixed and automatic runs took 0.179 s, 0.234 s, 0.244 s and 0.219 s. Equal and fixed runs used two logical replicas executing sequentially on the same device. Automatic selected the local GPU because the reported physical identity was shared. These four runs validate execution policies on available hardware.

## Communication and historical replays

Three loopback pairs fetched the same 1,024 assigned Qwen examples into empty caches. Input delivery took a median 1.059 s over 1,024 individual requests and 0.108 s over one bundled request. Bundling delivered 1,303,785 bytes versus 1,302,760 bytes individually. Reuse of a verified cache made zero input requests. This supports using the existing verified batch endpoint for modern host workers too. The measurement aggregates socket setup, server work, verification and cache writes. It leaves the independent contribution of persistent connections unresolved.

The small paired benchmark encoded 18,296 raw tensor bytes per update into 24,400 base64 bytes, including the upload and download. The larger benchmark encoded 1,386,344 raw bytes into 1,848,464 bytes. The scheduler budgets that expansion. Immutable model files reuse the verified cache, and input prefetch overlaps the next assigned fetch with computation when the plan remains valid. Safetensors and verified batches preserve the exact content. Binary framing and persistent connections remain candidates for a separate measurement on independent machines.

The historical inputs ran again with two separate CUDA processes on the same GPU and real loopback HTTP. The archived WAN evidence retains its original hardware and network scope. The two local large-batch runs are individual replays, with no paired network speed comparison. Raw measurements are in [the Phase 7 record](../../verification/scheduling-performance.json).

## Reproduce the measurements

Use the pinned worker image and mount the repository read-only at `/feature`. Mount a new writable results directory. Pass `--gpus all` for CUDA modes and use `--network none` for the isolated loopback runs.

- `python verify_execution_performance.py local --output /results/paired` runs the matched synthetic tensor benchmark and the four allocation modes.
- `python verify_execution_performance.py precision --inputs /inputs --reference /reference --output /results/precision` runs the numerical modes. Mount the Phase 5 submission and its matching job directory read-only and repeat per workload.
- `python verify_historical_replay.py --qwen /historical/qwen --qwen-2048 /historical/qwen-2048 --output /results/historical` uses the preserved Qwen input roots. Add `--only wire` for the paired fetch profile, which runs on CPU.

The case records include exact workload counts, byte counters, held-out evaluations and the measured timing scope. CUDA worker compute times are summed per process and can overlap on the shared device.
