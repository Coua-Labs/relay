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

Build the desktop installers and wheel from the repository root. Windows packaging verifies the pinned official embeddable Python distribution. Packaging verifies the public v0.7.0 Ubuntu installer before copying its first-party worker overlay, so the historical 4 GB archive is optional.

```powershell
python installer/build.py --out dist/relay-0.7.1
```

Use `--python-zip PATH` and `--legacy-installer PATH` to use previously verified downloads on an offline build machine, or `--base-archive PATH` to regenerate the legacy overlay from the exact historical archive. On Linux, `--linux-only` builds the Ubuntu installer and wheel.

## Build and verify the provisioned runtime

The [build specification](../installer/runtime-spec.json) pins the platform-specific Docker Hub Python image, official wheel URLs and SHA-256 digests, Relay modules, and the resulting OCI worker digest. The old repository recipes used unpinned packaging metadata and produced timestamped Docker configs. The retained image and the runtime from this specification have distinct OCI identities. The package inventory includes the pinned setuptools version from the official Python base because Triton requires setuptools and the historical `pip freeze` did not list it.

The setup command verifies the wheel bytes, installs from the local verified cache with networking disabled, checks the installed package inventory, and produces a canonical layer with fixed ownership, timestamps, and ordering. Docker must import the exact OCI manifest digest from the specification. The runtime verifier checks the worker module hashes and executes a CUDA tensor test before setup reports Ready. Launch and enrollment use the pinned immutable image digest. Like the legacy path, this trusts the local Docker daemon and the installed Relay application. A local administrator with access to the daemon or installation can control that trust boundary.

For a cold test under Ubuntu WSL2, use a dedicated distribution with its own empty Docker Engine. Record Windows free space on the volume holding the VHDX as well as guest filesystem space through import. Ubuntu reporting a large virtual disk can mask a nearly full Windows volume. The Ubuntu 24.04 WSL2 candidate run reached a 19.3 GiB drop in Windows free space during setup. Relay budgets 26 GiB when the cache and Docker share a drive. The [Quick Start](../QUICKSTART.md#2-set-up-the-gpu-runtime) lists the separate-drive requirements.

The application preserves third-party wheel contents, including license notices, under `/opt/relay/site`. It downloads dependencies for local use from [NVIDIA's package index](https://pypi.nvidia.com/), [PyTorch](https://download.pytorch.org/whl/cu128/), [PyPI](https://pypi.org/), and [Docker Hub](https://hub.docker.com/_/python). Docker and GPU prerequisite installation and any applicable license consent remain with the user.

## Reassemble the maintainer validation bundle

This maintainer procedure reconstructs the validation bundle, including datasets and historical evidence. It requires inputs outside the public release. Start with the three build artifacts in a fresh output directory. Install the Windows build using `--install-only` and point PAYLOAD at its installed payload directory under `releases`. REFERENCE points to the retained validation inputs, including the verified base archive, example datasets, sample CNN export, and demo captures.

```powershell
python assemble_candidate.py --output dist/relay-0.7.0 --payload PAYLOAD --frozen REFERENCE --example-data REFERENCE/example-data --vision-artifact REFERENCE/demo-evidence/vision-artifact
python verify_baseline_release.py dist/relay-0.7.0
```

Confirm SOURCE.txt matches the committed build source, then run the [Quick Start](../QUICKSTART.md) with the bundled example at `installer/examples/tabular_example.json`. Keep private keys, checkpoints, invitations, local profiles and unsigned user workloads out of the release. Use the [physical drill](PHYSICAL_VALIDATION.md) for claims about independent GPUs.
