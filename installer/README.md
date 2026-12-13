# SE-315 installer handoff

Windows x64 users open `SE315-Setup.exe`. The launcher installs per user and adds **SE-315** to the Start menu. Ubuntu 26.04 x86-64 users download `SE315-Ubuntu-x64.run` and run this from their Downloads directory.

```sh
sh ./SE315-Ubuntu-x64.run
```

Ubuntu adds **SE-315** to Applications and installs `~/.local/bin/se315`. Both launchers remember the last role. Use the change-role option to choose again. Download and install are possible without a GitHub account, a repository checkout, or Git.

## Private delivery

Follow [one-code pairing](PAIRING.md) to start a shared Feature 4 session. For an existing Feature 3.1 job, reuse its saved or original invite.

Keep the file’s Drive **General access** set to **Restricted** and add the recipient as a **Viewer**. Send the file link and the checksum through a trusted channel. Once the recipient has installed SE-315, send one private pairing item for the job. It can carry the host device share for a new Tailscale guest or the trusted PEM for an existing private SSH tunnel.

Windows SmartScreen can ask the recipient to approve the unsigned executable. The owner can verify the hash before opening it with the following Windows command.

```powershell
Get-FileHash -Algorithm SHA256 .\SE315-Setup.exe
```

## Where the files come from

| Required file or runtime | Source |
| --- | --- |
| Launcher, coordinator source, release preset and verification metadata | The download contains a fixed set of project source files and manifest metadata. |
| Python | Windows includes the SHA-256-pinned Python.org x64 embedded runtime. Ubuntu reuses its system Python or installs the Ubuntu package. |
| Docker and GPU support | Windows uses WinGet for Docker Desktop and Windows WSL for the Linux engine. Ubuntu uses its `docker.io` package and NVIDIA’s official Container Toolkit packages when the selected native engine needs them. The App Sandbox VMs use their existing GPU-PV device and libraries. |
| Runtime GPU probe image | The already-loaded pinned worker or a small official Ubuntu image from Docker Hub. |
| Guest image, model, tokenizer and metadata | The authorized coordinator sends them after invite validation. A verified preload can provide the same bytes. The launcher checks SHA-256 and the full Docker image ID. |
| Guest training inputs | The same coordinator sends individually authorized example objects during smoke and training. |
| Host model, data and worker export | A prepared workspace or an explicitly selected, writable host artifact folder. The installer verifies the exact release and imports the worker export when needed. |

The downloads omit model weights, example data, Docker images, job directories, invites and credentials. The guest installer can reach **Ready to join** before connecting to a training authority. In Windows guest mode the app first tries the invite’s HTTPS route. It uses Tailscale setup only when a Tailscale origin is unreachable. Ubuntu keeps its working SSH tunnel; the installer runs its worker with host networking so the local endpoint is reachable.

## Host source

On a prepared host, select the existing `pilot` workspace. On a host without a checkout, give it a writable folder containing this structure, copied privately from the prepared host.

```text
SE315-Host/
  adaptive-worker-final.tar.gz
  qwen/
    source.json
    model/
    data/
      host.json
      guest.json
      validation.json
```

Copy the pinned files from the original `pilot/artifacts` folder. The installer reads the existing archive in place and stores new coordinator jobs under `jobs/` in the selected artifact folder. The `qwen/source/` raw download directory and prior jobs are unnecessary. Keep this host artifact folder private.

Choose **Train on this PC** for solo training with cached host assets. **Host a shared session** uses the saved route or defaults to private Tailscale Serve on Windows. For a prepared SSH tunnel, the lab route can be supplied in the application state before launch or entered under **Advanced**. Keep the host awake and the job running until it finishes.

## Disk and retries

The supported starting budget is **20 GiB** on the Docker storage volume for a cold import, with existing verified cache bytes credited where they already occupy that volume. An image that is already loaded needs roughly **5 GiB** for the remaining guest cache on a fresh cache drive. The app checks the active Docker data volume, Docker’s internal filesystem, and the selected cache volume. A cache drive cannot compensate for a Docker data volume shortfall. If needed, use Docker Desktop’s own disk image location setting to move its managed data disk, or have the host provide a verified preload on another drive. The preload archive can be imported directly from its drive. Reopening after a failed run preserves the partial download and resumes it on this release’s coordinator. Older coordinators restart the partial asset and reuse finished files.

The earlier sizing measured about **15.01 GiB** of component bytes on one drive before import overhead and Windows reserve. It did not establish a supported cold-install peak. With **18 GiB** free on one volume, a cold install starts **2 GiB** short of the supported budget. An advertised **18 GB** of free space is about **16.76 GiB**, or **3.24 GiB** short.

## Operator actions

| Setup area | Automatic | When an owner acts |
| --- | --- | --- |
| Launch and role | Install the app, add its shortcut, remember the role | Open the download and choose the role. Approve the unsigned executable if Windows prompts. |
| Runtime | Detect devices and volumes, reuse or install Docker dependencies, verify GPU access | Approve UAC or sudo, accept Docker Desktop’s first-run terms if shown, or restart after WSL or driver setup. |
| Private route | Try the existing route, install and start Tailscale when required on Windows | Sign in to Tailscale and accept the device share. SSH-tunnel users supply their existing route or trusted CA if needed. |
| Guest assets | Resume or reuse files, verify hashes and image identity, run CUDA smoke and join | Paste the invite and choose an alternate cache or supplied preload if space is short. |
| Host assets | Verify the pinned folder, load the image when needed, start or resume the bounded job | Select the prepared workspace or private host asset source. |

Runtime references: [Python embedded package](https://www.python.org/downloads/release/python-31312/) · [Windows WSL install](https://learn.microsoft.com/en-us/windows/wsl/install) · [Docker Desktop GPU support](https://docs.docker.com/desktop/features/gpu/) · [Docker Engine on Ubuntu](https://docs.docker.com/engine/install/ubuntu/) · [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) · [Tailscale on Windows](https://tailscale.com/docs/install/windows).

## Check setup and storage

Open **First-run checks and storage** to review the operating system, NVIDIA driver, Docker, RAM and free space. Opening a training or lending role runs the existing CUDA and private-route checks. The disk figures separate the worker archive, model files, notebook submissions and checkpoint folders.

A local-only notebook job can use its verified Docker image without an archive on disk. Cold installation and sharing a session still require the pinned archive. When the exact Docker image is present, the app can remove a verified `worker.tar.gz` from its default guest cache. This action leaves model files, checkpoints, adapters, custom cache folders and Docker images in place.

## Upgrade or remove the launcher

Open the newer download as you would on first install. It sets the shortcut to the newer payload and reuses your application data. Exit the existing controller after its active operation finishes before opening the new version. The package version appears in the title bar. Install the matching notebook wheel in your notebook environment.

To remove the launchers, first let training finish or stop it from the app. Remove the **SE-315** Start menu shortcut on Windows, or the **SE-315** application entry and `~/.local/bin/se315` link on Ubuntu. The immutable payload folders are under the app data `releases` folder. Keep the parent app data directory or back it up if you need settings and checkpoints. Removing a launcher does not remove Docker or user data.

## Rebuild

Run `python installer/build.py --out PATH --base-archive PATH_TO_ADAPTIVE_WORKER_FINAL_TAR_GZ` on Windows. Add `--linux-only` to build Ubuntu only. The build verifies the existing worker archive against the pinned size and SHA-256 before assembling the shared worker layer. Run `python -X utf8 installer/check_assets.py` for the resume regression check.
