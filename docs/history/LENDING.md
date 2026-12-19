# Lend when free

Open SE-315, choose **Lend my GPU**, paste the private pairing link and review the job. Select a GPU if the PC has more than one. Click **Lend when free** to authorize this job on that GPU. The default is the only available device on a single-GPU PC. The app remembers the selected UUID.

The app checks free VRAM and whole-device utilization with `nvidia-smi` every two seconds. The default requires at least 3 GiB free and utilization at or below 15% for six continuous seconds of samples. A busy sample resets the quiet interval. **Advanced settings** adds a memory reserve above 3 GiB or changes the quiet interval. The driver, CUDA capability, and total VRAM checks still apply.

Free VRAM and utilization can be unavailable under some drivers. When utilization is unknown and the memory requirement passes, **Start on this GPU now** lets the owner make that decision. When free VRAM is unknown, the app keeps waiting. These are whole-device measurements. They can include activity from Windows, another VM, or the host worker when it shares the physical GPU.

SE-315 uses the selected UUID for CUDA smoke and training. Where available, the CUDA device UUID is checked inside the worker. A CUDA out-of-memory error triggers a new check with bounded backoff. After training starts, SE-315 stops applying the idle threshold, so its own GPU utilization does not pause training. It stops only its own worker container.

**Stop lending** cancels a waiting start or releases the current worker. Closing the window leaves the current decision active. After Stop, open SE-315 and choose **Rejoin saved job** to lend again without pasting the link. The host keeps the same worker membership and waits for a guest receipt when an enrolled guest is waiting for its GPU.

The supported cold-install storage budget is 20 GiB. See [pairing and platform prerequisites](PAIRING.md).
