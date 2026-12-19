# SE-315 0.6.0rc1

This local release candidate adds workload-independent worker execution, configurable LoRA for compatible Hugging Face causal models, and supervised PyTorch training with full-model export. It includes vision, regression and approved custom workloads, notebook and project assessment, device-aware admission, workload metrics, saved-run comparison, encrypted backups and an authenticated availability probe. The Qwen and SmolLM2 reference jobs, private pairing, GPU lending, elastic recovery and existing client entry points remain available.

Windows setup, upgrade, local CUDA training and independent inference passed. Ubuntu WSL2 setup and upgrade passed. A fresh Ubuntu 26.04 WSL2 distribution also imported the pinned runtime, trained on CUDA, and exported a model for independent inference. The older test distribution returned a storage I/O error. Native Ubuntu GPU training and the trial with a second physical NVIDIA host remain open. See the [verification matrix](INTEGRATED_VERIFICATION.md) and [performance report](PERFORMANCE.md).

Use matching app and notebook-client versions on the machines participating in a job. The OCI runtime pin is unchanged. Modern jobs verify training code separately, and every job retains its own workload contract and checkpoint references.

## Upgrade and rollback

1. Finish or stop the active operation and keep the old installer, matching wheel and an untouched copy of the old state and assets. Use the [backup utility](OPERATIONS.md) for retained coordinator jobs.
2. Verify the new files against `SHA256SUMS.txt`. Open `SE315-Setup.exe` on Windows or run `sh ./SE315-Ubuntu-x64.run` on Ubuntu. Reinstall the wheel in your notebook environment.
3. Open the new app and verify a short local submission before enabling a shared route.
4. To roll back, close the app, run the retained 0.5.0 installer, reinstall its matching wheel, and reopen the pre-upgrade state. Keep jobs created under the new workload contracts with their matching candidate and files.

Use the [quickstart](QUICKSTART.md) for setup and the [demo runbook](DEMO_RUNBOOK.md) for the stage sequence.
