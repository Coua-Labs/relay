# Join the SE-315 GPU test

For the installed SE-315 app, follow [one-code pairing](installer/PAIRING.md). After installing, select **Lend my GPU**, paste the private pairing link, and click **Join** after reviewing the preview.

## Legacy Windows launcher ZIP

These steps are for an x64 Windows PC with an NVIDIA GPU. You can do steps 1–4 ahead of the test. When the host is ready, you will receive `se315-friend.zip`, a Tailscale device-share link, and a separate private SE-315 invite.

1. **Check the GPU.** Open PowerShell and run `nvidia-smi`. It should show your NVIDIA GPU. This launcher needs driver `572.61` or newer and at least **3 GiB free GPU memory**. Update the Windows driver if needed. [NVIDIA drivers](https://www.nvidia.com/Download/index.aspx)
2. **Set up WSL2.** If WSL is missing, open PowerShell as Administrator, run `wsl --install`, and restart Windows. Run `wsl --update` once WSL is installed. [Microsoft instructions](https://learn.microsoft.com/en-us/windows/wsl/install)
3. **Start Docker Desktop.** In Settings → General, enable **Use the WSL 2 based engine**. Use Linux containers and wait for Docker Desktop to show the engine is running. In PowerShell, `docker info --format '{{.OSType}}'` should print `linux`. A first run needs **20 GiB free** on the cache and Docker drives and downloads about **5.01 GB** of project assets: a 4.01 GB compressed worker image, about 1.00 GB of model, tokenizer and metadata, and the assigned inputs during training. Allow about **5 GiB** for the cache if the exact image is already loaded. If space is short, tell the host before joining. A USB/LAN preload saves Internet transfer and still needs the disk space. Docker uses the Windows NVIDIA driver. Git, Python and a separate CUDA Toolkit are unnecessary. [Docker GPU setup](https://docs.docker.com/desktop/features/gpu/)
4. **Connect Tailscale.** Install Tailscale for Windows and sign in with your own account. Accept the host's device-share link in your browser using the same account. Stay connected to Tailscale. Use a different Internet connection from the host for the test. [Tailscale setup](https://tailscale.com/docs/install/windows)
5. **Extract and join.** Extract `se315-friend.zip` into a normal folder and open `Join.cmd` from that folder. If the host gave you a `preload` folder, put it beside `Join.cmd` before opening it. Open the private `.invite` file in Notepad, copy its entire line, paste it at the prompt, and press Enter. The pasted text is hidden.
6. **Report `Ready`.** Leave the window open and keep the PC plugged in and awake with Docker and Tailscale running. The launcher verifies files, runs a GPU check, and prints `Ready`. Tell the host when you see it. Training then runs automatically once both workers are connected. Report `[complete]` when you see it.
7. **If it stops or errors**, send the host the displayed error text, with the invite kept private. To leave, open `Stop.cmd` or press Ctrl+C in the join window. If the host asks you to rejoin, use the same `Join.cmd` and invite. Verified downloads stay cached. Keep your existing Docker data.

If the host asks for logs, paste `%LOCALAPPDATA%\SE315\cache` into File Explorer and share only this run's `p3-join-*.json`, `p3-smoke-*.json`, and `p3-worker-*.jsonl` files.
