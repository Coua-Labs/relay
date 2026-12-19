# SE-315 graphical app

Open **SE-315** from the Windows Start menu or Ubuntu Applications after installing the package. Windows installs when you open `SE315-Setup.exe`. On Ubuntu 26.04 x64, run `sh ./SE315-Ubuntu-x64.run` once from Downloads. The application opens its local interface in a browser window. Training runs in the background if you close that window. Reopen the shortcut to reconnect to the same active controller.

## Train

- **This PC only** → **Browse** to the prepared workspace or pinned host artifacts → **Start training**. The default runs two batch-8 updates with one worker and prefetch on. Use **Advanced settings** to select an alternate cache or checkpoint drive. Use **Open folder** on the job screen to find the checkpoint.
- **Shared session** → select the host artifacts and the existing private HTTPS route → **Open session** → **Start with available devices** → **Copy pairing link**. Automatic split, verified guest bundles and one-batch prefetch are selected by default. **Advanced settings** offers Fixed equal split and individual requests for comparison. Use **Use Tailscale Serve** for the Windows route and send the device share if needed. **Stop job** retains commits. **Resume job** reuses the saved settings, checkpoint and guest invitation.

## Lend a GPU and join a session

Download the one Windows executable from the restricted Drive link. Open **SE-315** → **Lend my GPU** → paste the private invite → **Verify invite** → **Lend when free**. For Tailscale, sign in and accept the device share when prompted, then retry the same invite. To leave, click **Stop lending**. To rejoin a running session, verify and use the same invite. Verified downloads are reused.

## Training metrics and history

The job screen charts committed training loss, target throughput, workload, and measured transfers. Loss is the sum across workers divided by valid target tokens. Device sampling shows reported utilization and VRAM while the window is open. The app shows a missing measurement when the device or checkpoint cannot report it.

Open **Training history and reports** to save JSON or CSV. JSON includes settings, committed updates, recorded recovery events and artifact location when available. CSV gives one row per committed worker contribution. Worker compute seconds and reported bytes cover the measurements retained with receipts. In-flight work abandoned before receipt submission is outside those totals. Any predicted savings are labeled as estimates.

## Runtime

The app reports hardware readiness before authentication and CUDA smoke status after authorized assets reach the worker. The shared job view uses the coordinator’s last committed plan for allocation and timestamps from worker heartbeats for presence. A matching NVIDIA GPU UUID on two workers is shown as two workers sharing one GPU. Background training and the GUI use a loopback-only controller. The GUI keeps the guest invite in memory while verifying it, and the existing host invite file remains private.

The solo path ships `train_on_pc.py` from Feature 1 and invokes its pinned, network-disabled Docker workflow with one local worker and prefetch enabled. The shared and guest GUI paths and the CLI use the same installer operations. The verified host folder and the existing guest asset service remain separate file sources.

Shared jobs warm up by measuring committed updates. The scheduler considers a new split after three observations per worker. The measured-start experiment in `batch2048.py` runs two separate probe updates. The installed app uses the actual bounded job for those observations. The guest job screen reports the delivery method and successful input requests for the last committed batch. A discarded preview is accounted for separately in the worker receipt. A fully cached assignment still receives a fresh authorized plan.

Both downloads include the pinned shared worker OCI layer and its metadata. The worker runs the resulting image by exact ID. On a machine with the verified base already available, the installer reuses its layers. A cold guest fetches the base archive and static files through the authenticated asset service after verifying the invite. Legacy jobs keep their original image and manifest settings. The 20 GiB cold storage budget still applies.

The supported first image-import budget remains **20 GiB** on the Docker storage volume. The **Checkpoint directory** option can move new host checkpoints to another drive. Reuse of an already-present worker image requires much less storage. The setup code shows the measured free space and shortfall if a check fails.

## Automation and rebuild

- The Ubuntu command `~/.local/bin/se315 --role guest --setup-only --noninteractive` runs the existing CLI. The Windows executable accepts the same arguments. When scripting Windows, wait for its process exit code.
- The optimized solo CLI remains available through `python p3_host.py train --artifacts PATH`. Use `--name NAME --resume` with the original settings to resume a stopped solo checkpoint.
- Rebuild both packages with `python installer/build.py --out PATH --base-archive PATH_TO_ADAPTIVE_WORKER_FINAL_TAR_GZ`. Generate only the Ubuntu package with `--linux-only`.
