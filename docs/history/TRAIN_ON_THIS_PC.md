# Train on this PC

Run from the feature checkout on the Windows RTX 5060 Ti host. Docker Desktop must be running with its Linux/WSL2 engine. Reuse the compatibility image and the existing image export and Qwen artifacts.

```powershell
python p3_host.py train --artifacts C:\sem5\Cloud\Project5\pilot\artifacts --batch 8 --steps 2
```

This launches one local GPU worker with prefetch on. It starts the existing CPU coordinator on the container’s loopback interface and uses Docker with networking disabled. The terminal prints the GPU, prefetch setting, commit progress, and Windows checkpoint path. Use `--prefetch off` for a comparison. For the pinned expanded data, add `--asset-set qwen-2048 --batch 8192`. Use a fresh `--name` for each job. Model files stay in the verified artifact directory. Individual verified examples persist in the local cache across jobs.

## Original 8,192-example result

The original 31m14s run used VM A with four vCPUs, 8 GiB of RAM, one worker process, fresh example cache and prefetch off. The worker fetched individually authorized examples from the Windows coordinator over certificate-pinned HTTPS forwarded over one local SSH reverse tunnel. The complete job performed two optimizer updates, covering the same ordered 16,384 examples as the pair. The worker spent 375.77 s and 387.04 s waiting for inputs before each update. Timing began just before worker launch after coordinator setup and tunnel checks, and ended when the worker exited. Checks, telemetry transfer, and coordinator teardown were outside that interval. The original 22m18s and 18m36s cases used two worker processes, one per VM and forwarding lane, with aggregate eight vCPUs and 14 GiB of RAM.

The two VMs reported the same GPU UUID and 16,311 MiB capacity. The local App Sandbox source requests the selected adapter through GPU-PV with the same setting for either VM. Neither that setting nor the saved traces proves equal effective GPU scheduling or partition access between one VM and the pair. The final Windows solo comparison uses the full visible physical RTX without an App Sandbox VM. [Original evidence](../../evidence/local-vm/batch8192-prefetch.json)

## Rotated VM comparison

Each case used the pinned image, Qwen FP32, microbatch 1, CPU AdamW, two batch-512 updates, a fresh per-worker example cache and a preloaded model. Both VMs remained booted. VM A had four vCPUs and 8 GiB RAM. D also used VM B’s four vCPUs and 6 GiB RAM. All configurations shared one physical RTX 5060 Ti. Two-worker trials started the second process after the first assignment request. A, B and C used the A forwarding lane. D used one forwarding lane per VM. Timing used the historical worker-launch-to-exit interval.

| Block | Run order | A one, off | B one, on | C two in one VM, on | D two VMs, on |
|---:|---|---:|---:|---:|---:|
| 1 | A B C D | 196.84 s | 126.54 s | 176.33 s | 137.20 s |
| 2 | B D A C | 133.27 s | 102.88 s | 144.19 s | 91.80 s |
| 3 | C D B A | 124.73 s | 102.91 s | 193.10 s | 141.66 s |

One worker with prefetch won against A and C in all three blocks. Median paired A/B wall speedup was **1.295×**. B’s second-update exposed input wait fell to about 0.001 s, versus 22.87–23.34 s for A. With two processes in VM A, the median paired C/B wall-time ratio was **1.400×** and peak physical VRAM rose from about 4.7 GiB to 7.6 GiB. D beat C in every block, with C/D **1.363×** at the paired median. The extra resources and separate forwarding lanes in D prevent attributing the difference to VM separation alone. B beat D in two of three blocks. One worker with prefetch is the default on this hardware. [Per-step timings and receipts](../../evidence/solo-training/vm-trials-512.json)

A follow-up would have allocated eight vCPUs and 14 GiB to VM A for B and C, matching D’s combined allocation. The first attempt reached the VM’s booted state before SSH was ready. The retry had a competing GPU workload in VM A and was stopped before a scored update. The VM resource settings stayed at their original values. [Diagnostic record](../../evidence/solo-training/vm-resource-diagnostic.json)

## Full Windows solo run

With the two App Sandbox VMs stopped during training, one local worker saw the full RTX 5060 Ti with 16,311 MiB of VRAM. The model was already present and the example cache started empty. The new path kept the CPU coordinator and worker in the same container. The queue used authenticated loopback, with Docker networking disabled.

| User-visible measurement | Result |
|---|---:|
| Command start to usable checkpoint after Docker exit | **1,091.95 s** |
| Time to first commit | 633.97 s |
| Time from first to second commit | 454.45 s |
| Exposed input wait, first / second update | 119.024 s / 0.015 s |
| Synchronized GPU compute, first / second update | 469.15 s / 452.76 s |
| Total time spent fetching input bodies, including prefetch | 247.98 s |
| Total example bytes fetched | 20,816,754 |
| Sampled peak physical GPU memory in use | 4,606 MiB |

The Windows job finished **781.68 s earlier** than the recorded 31m14s one-VM run and **24.11 s earlier** than the recorded prefetched two-VM run. It recovered about **103%** of the historical 757.56 s gap in this observation. The Windows measurement includes coordinator setup and Docker teardown. The older VM measurements start after coordinator setup and end before its teardown. The runtime and input routes also differ. Use the rotated batch-512 trials for the comparative default choice, and the Windows result to describe elapsed time on this PC. [Windows timing](../../evidence/solo-training/native-8192.json)

The two updates committed one receipt each, with all 8,192 assigned examples and 1,040,384 valid targets per update. Ordered batch digests and the initial adapter matched the historical one-VM job. The checkpoint was reproduced bit for bit from its receipts. The first gradient, first adapter delta, final adapter and final delta had zero observed error against the historical one-VM job. All nine batch-512 comparisons against A passed the existing tolerances of atol 1e-5 and rtol 1e-4. The complete Windows checkpoint is `artifacts/jobs/p3-pc-feature1-8192/state.sqlite` in the host artifact directory. [Coverage audit](../../evidence/solo-training/native-receipt-audit.json) · [Checkpoint replay](../../evidence/solo-training/native-replay.json) · [Numerical comparisons](../../evidence/solo-training/parity.json)

## Replay the local lab comparison

The comparison runner uses the existing App Sandbox lab and its certificate-pinned relay tools. Start both existing guests before running it. Use a fresh output path and job prefix for a repeat.

```powershell
python vm_test/solo-benchmark.py --pilot C:/sem5/Cloud/Project5/pilot --lab D:/Project5-VM-Test --output D:/Project5-VM-Test/runs/feature1-repeat --prefix f1repeat --batch 512
```
