# Relay 0.7.1

Relay Desktop and the CLI can build a release-pinned GPU worker using official upstream downloads. Open **Set up runtime** or run `relay runtime setup` after starting the controller. Existing installations can continue to select the verified legacy archive for older jobs. The [Quick Start](QUICKSTART.md) covers public downloads, first-job setup, and offline use.

The local worker uses the release's exact CUDA wheel hashes, the pinned Linux x86-64 Python base, and hashed Relay modules. The resulting worker digest and runtime specification must match for a provisioned shared job. Installation keeps the legacy worker pin and does not package the historical 4 GB archive.

Allow 26 GiB of free space for first-time runtime setup on one drive. A cold Ubuntu 24.04 WSL2 run used up to 19.3 GiB of available space on the Windows backing drive during setup. Relay checks actual Windows free space before the download, build, and import.

# Relay 0.7.0

The desktop app, terminal client, SDK and installers now use Relay. The Python distribution is `relay-training`, the import is `relay` and the console command is `relay`. The training engine continues to use the pinned worker runtime.

## Public GPU runtime availability

The [v0.7.0 release](https://github.com/Coua-Labs/relay/releases/tag/v0.7.0) publishes the installers, SDK wheel, tabular example, and their checksums. GPU training also requires the pinned base worker archive (4.01 GB). It has no public download for this release. If you already have a verified copy, the [Quick Start](QUICKSTART.md) explains how to select it and run the example.

## Upgrade and rollback

1. Finish or pause active work, close the old controller and back up retained jobs using the [operations guide](docs/OPERATIONS.md). Install the new desktop and create a separate Python environment for the wheel. Keep the earlier installation available for rollback.
2. Relay looks for existing state in its own profile first and then the previous profile. Set `RELAY_STATE_DIR` explicitly in both desktop and SDK environments to choose a directory. Never run two controllers against the same profile.
3. Update notebooks to `import relay`. The previous `gpu_pool` import remains available for compatibility. New exports include `relay_result.json`. Earlier exports are readable. Use the original matching release for jobs pinned to older workers.
4. For rollback, stop Relay, reopen the previous application with its matching Python environment and restore a separate backup if needed. Keep new exports separate from older tooling.

The Windows installer supports `--install-only` and `--uninstall`. Ubuntu accepts those flags after `sh ./Relay-Ubuntu-x64.run`. Uninstallation preserves job state. The Ubuntu launcher leaves unrelated commands intact.

## Reliability

The terminal now retains global options across nested job commands. Cancellation and resume requests target a specific job even when the queue advances. Pairing links use the Relay prefix. Older links remain readable subject to authentication, expiry and version checks.

The [two-machine test](docs/history/FINAL_INDEPENDENT_GPU_VALIDATION.md) predates this rename. Historical reports retain their original course titles, filenames and measurements.
