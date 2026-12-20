# Develop and package Relay

Use the repository root as your working directory. The Python launchers and Docker builds use an explicit file list. Keep worker modules alongside the root Dockerfiles unless the image and verification manifests change together.

## Check the source

Use Python 3.11 or newer, Git and Node.js. Windows packaging also uses the .NET Framework x64 C# compiler. In PowerShell run the launcher checks and fail on the first error.

```powershell
node --check installer/app.js
Get-ChildItem installer/check_*.py | ForEach-Object {
    python -X utf8 $_.FullName
    if ($LASTEXITCODE) { throw $_.Name }
}
```

Use a disposable directory with `RELAY_INSTALL_ROOT` and a different empty directory with `RELAY_STATE_DIR` for test installs. The former isolates desktop files, the latter isolates jobs, caches and pairing state. On Ubuntu, set both for the install and the launcher invocation.

## Build the installers and wheel

Packaging v0.7.0 requires an existing copy of `adaptive-worker-final.tar.gz` matching the size and SHA-256 in [the base image record](../evidence/adaptive/image.json). The [public v0.7.0 release](https://github.com/Coua-Labs/relay/releases/tag/v0.7.0) does not contain the archive. The recipes in [docker/](../docker/) describe the worker build. Byte-for-byte reproduction of the pinned archive from those recipes has not been verified. Keep the archive outside Git. The installer build verifies the embedded Python download and derives the worker delta from the pinned base.

```powershell
python installer/build.py --out dist/relay-0.7.0 --base-archive /path/to/adaptive-worker-final.tar.gz
```

Use `--python-zip PATH` for an offline build with the pinned Windows embeddable archive. On Linux, `--linux-only` builds the Ubuntu installer and wheel. To check just the Python client on either platform, install the wheel into an isolated environment, change directories out of the checkout, then run `relay --version` and `python -c "import relay, gpu_pool; assert relay.train is gpu_pool.train"`.

## Reassemble the maintainer validation bundle

This maintainer procedure reconstructs the validation bundle, including datasets and historical evidence. It requires inputs outside the public release. Start with the three build artifacts in a fresh output directory. Install the Windows build using `--install-only` and point PAYLOAD at its installed payload directory under `releases`. REFERENCE points to the retained validation inputs, including the verified base archive, example datasets, sample CNN export, and demo captures.

```powershell
python assemble_candidate.py --output dist/relay-0.7.0 --payload PAYLOAD --frozen REFERENCE --example-data REFERENCE/example-data --vision-artifact REFERENCE/demo-evidence/vision-artifact
python verify_baseline_release.py dist/relay-0.7.0
```

Confirm SOURCE.txt matches the committed build source, then run the [Quick Start](../QUICKSTART.md) with the bundled example at `installer/examples/tabular_example.json`. Keep private keys, checkpoints, invitations, local profiles and unsigned user workloads out of the release. Use the [physical drill](PHYSICAL_VALIDATION.md) for claims about independent GPUs.
