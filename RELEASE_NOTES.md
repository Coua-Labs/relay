# SE-315 0.6.2

The dark training dashboard shows GPU utilization during a run and the final allocation after completion. Choose Loss, Accuracy (when reported) or Speed, then click the plot or use the arrow keys to inspect individual updates. End follows the latest update. Run details opens recorded metrics and device charts. The training protocol is unchanged.

# SE-315 0.6.1

The dashboard labels throughput for the latest committed update separately from elapsed time. Use the Update slider to inspect loss, throughput and duration for an earlier commit. Latest resumes live tracking. Open Run details for device charts and diagnostics. Session setup now uses a mode selector beside the configuration.

The worker, scheduler and training protocol are unchanged from 0.6.0. The two-GPU trial used 0.6.0rc2.

# SE-315 0.6.0

SE-315 `0.6.0` promotes the general-purpose distributed PyTorch training platform validated across two physically independent NVIDIA RTX 5060 Ti GPUs (Windows host + Ubuntu 22.04 remote guest in Sweden on validation build `0.6.0rc2`), together with release-integrity fixes, dashboard UX improvements, and a thin `se315` CLI.

## Physical Trial Attribution and Compatibility vs `0.6.0rc2`

- **Two-GPU WAN validation (`0.6.0rc2`):** Independent enrollment, 28-update Qwen elastic recovery (`60.871 s`, 42 receipts, bitwise CPU optimizer replay from recorded receipts, independent adapter reload), all four generalized workloads (Fashion-MNIST CNN, tiny GPT-2, Diabetes MLP, approved custom PyTorch factory), warm `b1024` (`1.54x` ratio of medians vs local), fresh `b2048` (`1.64x`, 1 trial), automatic placement (`auto-small` local vs `auto-large` distributed), and 8-update adaptive slowdown redistribution were physically executed on validation build **`0.6.0rc2`**. See [FINAL_INDEPENDENT_GPU_VALIDATION.md](FINAL_INDEPENDENT_GPU_VALIDATION.md) and `evidence/final-independent-gpu/manifest.json`.
- **Zero core training/protocol/scheduling diff vs `0.6.0rc2`:** `worker.py`, `adaptive_worker.py`, `worker_tuning.py`, `session.py`, `scheduling.py`, `elastic.py`, `execution.py`, `train.py`, `pytorch_workload.py`, `torch_recipe.py`, `model_profiles.py`, `input_bundle.py`, `p3_host.py`, and the pinned OCI worker image (`sha256:9cfa492a70ab7dfdae168bbedbf177fc2523920291ef5ab1fff064bb608624fa`) are **unchanged** from `0.6.0rc2`.

## Changes Included in `0.6.0`

1. **Cross-OS canonical LF packaging (`installer/build.py`):** Normalizes intended text files to LF in Windows, Ubuntu, and wheel payloads so `p3_host.worker_program()` hashes match identically across CRLF and LF checkouts.
2. **Ubuntu 22.04 / 24.04 / 26.04 and Python 3.11+ discovery (`ubuntu.run.sh`, `runtime.py`, `storage_info.py`):** Detects `python3.13`/`3.12`/`3.11`/`3` consistently without modifying system Python and handles paths with spaces. (Ubuntu 22.04 physically tested; 26.04 verified in WSL2; 24.04 supported by compatibility check.)
3. **Docker image store safety (`runtime.py`, `se315.py`, `worker_release.py`, `storage_info.py`):** Detects classic `overlay2` vs `containerd-snapshotter` image store and fails before training with an exact diagnostic and remedy when `containerd-snapshotter` is not enabled (never weakens checks or modifies `/etc/docker/daemon.json` automatically; avoids duplicate NVIDIA apt repos).
4. **Content-addressed model asset cache (`assets.py`, `se315.py`):** Isolates immutable guest model assets under `cache/models/<slug>-<digest>/`, mounts them read-only, protects shared hardlink targets, and reuses verified caches cleanly across workload switches.
5. **Dashboard UX improvements (`app.html`, `app.css`, `app.js`):** Balanced 2×2 role cards, workload-aware *Full model* vs *LoRA adapter* terminology, top KPI strip and primary Loss/Throughput charts, consolidated single worker view (distinguishing active vs contributed GPUs and compute-only vs end-to-end rates), prominent completed-job actions with hidden stale ETAs, and expandable diagnostics with Copy buttons.
6. **Thin `se315` CLI (`installer/cli.py`, `CLI_QUICKSTART.md`):** Adds `se315 --version`, `doctor`, `ui`, `status`, `devices`, `jobs list/show/watch/submit/export/cancel/resume` reusing the authenticated local controller and `gpu_pool` SDK, plus tested declarative example `installer/examples/tabular_example.json`.

## Upgrade and Rollback

1. Stop any active job and retain your previous installer (`0.5.0` or `0.6.0rc1`/`0.6.0rc2`), matching wheel, and a copy of your state directory.
2. Verify all files in this release against `SHA256SUMS.txt` (`python verify_baseline_release.py .`).
3. Run `SE315-Setup.exe` on Windows or `sh ./SE315-Ubuntu-x64.run` on Ubuntu, and install `gpu_pool-0.6.0-py3-none-any.whl` in your Python environment.
4. **Rollback:** Close the app, run the retained previous installer (`SE315-Setup.exe` / `SE315-Ubuntu-x64.run`), reinstall its matching wheel, and reopen your pre-upgrade state. To remove `0.6.0` cleanly without touching user data, run the downloaded installer with `--uninstall`.
