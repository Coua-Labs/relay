# Join SE-315 — Windows/NVIDIA

**Prepared laptop:** unzip these four files, open **Join.cmd**, and paste the one private invite (hidden). No Git, Python, pip packages or training commands are needed. Checks, downloads and training run unattended; the host sees Ready. You can step away after starting it. Follow any displayed remedy if a check fails.

**Fresh laptop — owner setup first:**

1. Install a current NVIDIA Windows driver (**572.61+** is this pilot's conservative policy). GPU 0 needs **3 GiB free VRAM**; the real FP32 CUDA check is the final acceptance test. Install/update WSL2 (`wsl --install` if absent, then `wsl --update`); reboot if requested.
2. Install/start Docker Desktop with **Linux containers / WSL2**. Wait for its engine. No separate CUDA Toolkit or Linux NVIDIA driver is needed.
3. Install Tailscale, sign in locally and accept the host's device share. The private HTTPS service on **TCP 443** must work from Windows and Docker. The host supplies access. Then open **Join.cmd** and paste the invite.

**Download/disk (adaptive branch):** cold static files total **5,011,250,232 bytes (~5.01 GB / 4.67 GiB)** plus 1,511 metadata bytes. Only assigned training examples download afterward; each step also exchanges an adapter and gradient (1,094,464 raw bytes each, larger JSON bodies). Small connectivity probes are separate. Prerequisite installations are additional, untimed downloads. Reserve **20 GiB free on the cache and Docker data drives** for a new image (5 GiB with the exact image installed). GPU, disk and basic connectivity checks happen before large downloads. The authenticated manifest gives the current byte count.

**Save time:** ask for the host's verified **preload** folder by USB/LAN; place it beside Join.cmd. It contains the runtime/model/tokenizer and source metadata, with no training or validation shard. The launcher fetches only authorized input examples. Checksums still run. This is recorded as **preloaded**; cold WAN time stays pending. Never clear existing Docker data for this test.

**Leave:** use **Stop.cmd** or Ctrl+C before closing the window. Caches remain for rejoining. Docker image import may finish before a stop is noticed; no training starts afterward.

Logs/cache: `%LOCALAPPDATA%\SE315\cache`. Return only this job's `p3-join-*.json`, `p3-smoke-*.json`, `p3-worker-*.jsonl`. Keep invites out of screenshots; never send `.env` files. Installation, sign-in and hands-on time are recorded separately from unattended join time.

Official setup: [Docker GPU/WSL2](https://docs.docker.com/desktop/features/gpu/), [Tailscale Windows](https://tailscale.com/download/windows).
