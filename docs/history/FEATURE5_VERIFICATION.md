# SE-315 Feature 5 verification

The release was built from commit `8abce41` on `feature/lend-when-idle`. The branch starts at `6a7d250`. Feature 4 installers, enrollments and the shared worker image were preserved.

| Installer | Bytes | SHA-256 |
| --- | ---: | --- |
| `SE315-Setup.exe` | 11,045,376 | `e9cf1509dacbcec6a408db8d9a335910a0a18fcb9d548532aa10c23e85b408dd` |
| `SE315-Ubuntu-x64.run` | 86,843 | `ff1f518421745391869a130972b3a8da34e6fe12c49f83ece2a29b3fb6db22e8` |

Drive returned the same SHA-256 values and owner-only permissions. [Private releases](https://drive.google.com/drive/folders/13ZvDNpzIdm1bFZZkMaloGjIOM1OM6I1y)

## Installed Ubuntu applications

Both prepared Ubuntu 26.04 VMs downloaded the final Ubuntu artifact from a private HTTPS relay and verified its hash outside the repository. They shared one physical RTX 5060 Ti. Existing private SSH tunnels, pinned Docker layers and a verified model cache were available. The host passed CUDA and posted its first receipt before the guest tried to start. A separate bounded CUDA container held free VRAM below the default 3 GiB threshold. The test removed only that container.

| Check | Observed result |
| --- | --- |
| One-code preview | Pasting one pairing link showed the preview. The guest worker was absent before consent. |
| Busy and waiting | The guest reported 0.1 GiB free with 3.0 GiB required. The host received the connected guest's GPU-wait heartbeat. |
| Stop while waiting | Stopped in 0.62 s. The guest remained stopped for the 12-second observation after the competing container released VRAM. |
| Automatic start | An explicitly re-armed lending attempt stayed queued under a new contention workload and began CUDA verification 8.23 s after VRAM release. No additional click or paste was supplied at release. |
| Stop and reopen | Stop while the training container was active removed the named guest worker in 3.67 s. Reopening the guest app stayed stopped. Clicking Rejoin continued the same enrollment and checkpoint. |
| Device and checkpoint | CUDA reported the selected hardware UUID inside the guest. Four updates each committed 4 + 4 with two receipts, verified bundles, one-batch prefetch and Automatic allocation. Read-only replay matched adapters and AdamW state bit for bit. |

Times run from the release command returning to the observed CUDA verification state, or from clicking Stop to the installed GUI reporting stopped and Docker reporting no guest worker. The controlled test briefly paused the scoped host worker to hold the recovery window open. [Waiting screenshot](../../installer/evidence/feature5/waiting.png) · [Lending screenshot](../../installer/evidence/feature5/lending.png) · [Result](../../installer/evidence/feature5/ubuntu-result.json)

## Installed Windows Start shortcut

The launcher was run from a Downloads-style directory. The Start shortcut resolved to a byte-identical installed copy. On a prepared Windows 11 machine, the solo job completed two batch-8 updates in 67.55 seconds with one worker and prefetch enabled. SQLite held exactly two host receipts. The first attempts encountered Docker GPU and image probe errors after an engine restart. Once the same engine and pinned image passed the probe, a retry through the same shortcut completed. [Windows result](../../installer/evidence/feature5/windows-result.json) · [Windows screenshot](../../installer/evidence/feature5/windows-solo.png)

## Telemetry and scope

Windows and both virtualized Ubuntu guests reported GPU UUID, memory and aggregate utilization via `nvidia-smi`. The VMs exposed the same utilization and free-memory measurements from the shared physical device. The Ubuntu VM GPU path used GPU-PV through `/dev/dxg`. Bare-metal Ubuntu and a Windows friend lending through Tailscale were outside this verification matrix. Multi-GPU UUID selection, an interrupted idle window and unknown measurements were exercised with deterministic samples via `python installer/check_gpu.py`.

A direct Docker Desktop probe on Windows also selected the physical UUID and CUDA reported exactly one visible device with that UUID. NVIDIA documents unsupported NVML measurements and platform differences, which is why the app treats missing samples as unknown. [NVIDIA SMI reference](https://docs.nvidia.com/deploy/nvidia-smi/) · [CUDA on WSL limitations](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)

The 20 GiB cold-import budget is unchanged. See [availability rules](LENDING.md).
