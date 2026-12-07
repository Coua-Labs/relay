# SE-315 Feature 3.1 release verification

The two installers were built with source commit `51433b8898b5cae7e0585a26366c2ff8baa836ea` and run from Downloads-style directories outside the checkout. The prepared Windows host and existing Ubuntu 26.04 VMs already had Docker and the model available. The VMs share one RTX 5060 Ti and connect through private HTTPS over their SSH tunnels. The 20 GiB cold disk budget is unchanged.

## Release identity

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `SE315-Setup.exe` | 11,034,112 | `7977050f5ea32b2f0e5eb44bf3443b7073fa37e9858c8e825ac956b13a9ab306` |
| `SE315-Ubuntu-x64.run` | 76,112 | `ec7a2fc267e35020bcb97fcfceeacc5efeacc43005d143ab6ba175e4a894dd7a` |

The shared runtime is `linux/amd64` image `sha256:9cfa492a70ab7dfdae168bbedbf177fc2523920291ef5ab1fff064bb608624fa`. Both downloads include the OCI layer archive and metadata. Docker on Ubuntu loaded the layer from the installed package and inspected the exact image ID. The bundle client inside the image at `/app/input_bundle.py` had SHA-256 `e9f956f09d121fe1948a73b17124d8e7edb31627c702fbf2851cee6cc8061afc`. The worker uses this image without a checkout source mount. The original large worker archive remains the pinned base and is reused by the optimized solo path.

## Windows shortcut

The installed Start shortcut points to a copy of the verified download. The initial solo run hit contention on the shared GPU. After releasing that GPU memory, Resume finished the same batch-8 Qwen checkpoint in 49.09 seconds with one worker, prefetch on, two commits and two accepted receipts.

## Ubuntu shared GUI

The Linux installer was fetched over the private lab HTTPS route, checked on each VM and launched through the installed Applications command. The host finished its CUDA smoke check before the guest started CUDA. The first attempt was interrupted when the host VM went offline. The repeat used the existing VM disks and caches with Windows Docker Desktop paused.

| Trial | Committed allocation | Guest requests | Guest input body bytes | Guest exposed wait | Start to finish |
| --- | --- | ---: | ---: | ---: | ---: |
| Automatic, fresh bundles, one-batch lookahead | 4 + 4 on both updates | 2 | 10,426 | 48.6 ms | 274.11 s |
| Automatic, controlled guest slowdown | 4 + 4, 4 + 4, 4 + 4, 5 + 3, 6 + 2 | 3 for final plans | 15,611 for final plans | 46.77 ms | 152.81 s from invite verification |
| Fixed equal, fresh individual requests | 4 + 4 on both updates | 8 | 10,416 | 194.43 ms | 199.38 s |
| Fixed equal, fresh verified bundles | 4 + 4 on both updates | 2 | 10,426 | 45.70 ms | 179.83 s |
| Fixed equal, verified cache from the bundled run | 4 + 4 on both updates | 0 | 0 | 1.59 ms | 175.58 s |
| Automatic, four successive fresh batches | 4 + 4 on all four updates | 4 | 20,758 | 21.51 ms | Final state verified after a late Stop |
| Automatic, stop and rejoin after prefetch | 4 + 4, 4 + 4, 4 + 4, 5 + 3 | 2 | 10,426 | 49.76 ms | 242.05 s |

Both live worker containers and the coordinator reported the exact shipped image ID. The host allocation agreed with the durable plans and four accepted receipts. Reopening the host window kept the same job. The two warm-up updates both used the same 4 + 4 split.

The controlled run injected 0.035 seconds per valid guest target. The screenshot records the resulting 6 + 2 split, five commits and the shared GPU. SQLite contained ten accepted receipts and agreed with every displayed allocation. Two additional requests prefetched wider tentative batches. The guest used only the eligible cached examples once the allocator reduced its split. The test harness retried copying the invite after reading stale clipboard contents, so the timing starts at the successful verification attempt.

The fixed pair kept batch size, allocation, ordered global input IDs, guest model cache and prefetch settings equal. Each case began with an empty guest example cache. The earlier shared smoke run had already warmed the host cache for those IDs. Job wall time includes startup and asset verification. The two runs check the effect on request count and do not establish a speedup.

The four-update run used the default settings and measured no injected slowdown. The final recorded decision kept 4 + 4. The first Stop recovery attempt overlapped the final receipt, and the guest correctly received a completed-job message when it tried to rejoin.

The recovery repeat briefly paused the scoped host worker to hold the test window open. The installed guest app stopped after commit 1 with step 2 prefetched, reopened, verified the same invite and rejoined at step 1. The checkpoint path and job stayed the same. The host ran one worker attempt, the guest ran two, and the final database contained four distinct commits and eight receipts. The final two guest batches reused verified input files.

Read-only replay in the exact image verified disjoint, complete coverage and valid-target weighting for the four-update default run, the controlled imbalance run and the stop/rejoin run. All three reproduced their final adapters and AdamW state bit for bit. Windows Docker Desktop and the authorized, temporarily paused inference server were restored. The inference endpoint returned HTTP 200.

## HTTP and optimizer checks in the packaged image

These FP64 CPU fixture jobs ran the actual installed runtime in Docker on Ubuntu with an isolated loopback coordinator. The fixed jobs used the same two sets of example IDs, allocation, input cache conditions and one-batch prefetch. Timings describe this fixture.

| Trial | Commits | Guest input requests | Guest input body bytes | Guest exposed wait | Job wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed 4 + 4, fresh individual requests | 2 | 8 | 723 | 5.9 ms | 1.669 s |
| Fixed 4 + 4, fresh verified bundles | 2 | 2 | 733 | 1.1 ms | 1.418 s |
| Fixed 4 + 4, fully cached | 2 | 0 | 0 | 0.3 ms | 1.368 s |
| Adaptive with injected guest slowdown | 5 | 3 for committed batches | 1,121 for committed batches | 3.3 ms | 3.673 s |
| Stopped guest after step-2 prefetch, reopened authority and rejoined | 3 | 1 after rejoin for committed batches | 388 after rejoin | 0.3 ms | 5.212 s |

The controlled fixture applied 0.03 seconds per valid guest target. After three 4 + 4 commits the scheduler recorded 5 + 3 and 6 + 2. The final two assignments reused the eligible prefetched examples and submitted only the final plans. The recovery fixture kept the same job and active plan and reused both cached batches after rejoining. All five trials had disjoint, complete global batches and two receipts per commit. Independent valid-target-weighted aggregation reproduced the adapters and AdamW state bit for bit.

An HTTP check verified a four-example fresh bundle with one request and 379 bytes, zero requests and zero bytes on a full cache hit, and one 103-byte request after corrupting one cached file. The coordinator rejected unauthorized roles, bad tokens, unknown plans, protected shards and invalid subset indexes.
