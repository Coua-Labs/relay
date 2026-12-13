# SE-315 0.5.0 release candidate

The candidate includes a persistent notebook queue, training charts and reports, pinned Qwen and SmolLM2 notebook support, custom text datasets, setup and storage checks, and optional GPU tuning. It keeps the installed training, pairing, lending and elastic recovery paths.

The actual Windows package and Ubuntu 26.04 WSL launcher were exercised. On Windows the Qwen job resumed after the controller and its Docker coordinator were stopped after the first commit. Both models trained locally and produced independently reloadable adapters. The independent physical-GPU and final WAN trials remain open. The 20 GiB cold Docker import requirement is a budget. See [Final verification](FINAL_VERIFICATION.md).

The Windows and Ubuntu installers and notebook wheel are 0.5.0. The shared worker image remains pinned at `sha256:9cfa492a70ab7dfdae168bbedbf177fc2523920291ef5ab1fff064bb608624fa` with the package's notebook worker code pinned separately per job. Use matching application versions for shared notebook jobs.

## Rollback

Stop or finish the current job. Keep an untouched copy of the app state directory and any custom checkpoint folder. Reopen your verified previous installer to restore its shortcut, and reinstall its matching notebook wheel. Use the candidate again for checkpoints that identify its notebook worker program. Keep each checkpoint with its original companion files, model revision and worker release.

See [Quickstart](QUICKSTART.md) for installation and [Compatibility](COMPATIBILITY.md) for supported training settings.
