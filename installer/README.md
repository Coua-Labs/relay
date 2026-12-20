# Relay desktop and SDK

Start with the [Quick Start](../QUICKSTART.md) for public downloads, runtime requirements, and troubleshooting. See the [developer guide](../docs/DEVELOPMENT.md) for packaging.

| Component | Source |
| --- | --- |
| Controller and authenticated local HTTP service | `gui.py` |
| Dashboard | `app.html`, `app.css`, `app.js` |
| Host orchestration and device setup | `relay_host.py`, `runtime.py`, `assets.py` |
| Local runtime provisioning | `runtime_provision.py`, `runtime_layer.py`, `runtime-spec.json` |
| SDK and terminal | `relay.py`, `cli.py`, `relay_paths.py` |
| Job preparation, output and reporting | `project_job.py`, `project_scan.py`, `reporting.py` |
| Packaging | `build.py`, `worker_release.py`, `Launcher.cs`, `ubuntu.run.sh` |

Run checks from the repository root. The installed desktop has its own Python runtime on Windows. Submit training jobs from a Python environment with PyTorch and the matching wheel.
