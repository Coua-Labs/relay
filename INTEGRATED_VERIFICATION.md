# Integrated verification

The Windows test unpacked the candidate into an isolated profile and ran the installed controller against the pinned CUDA image. Fresh notebook submissions, exported artifacts, and committed receipts came from that install. The Ubuntu test used a separate Ubuntu 26.04 WSL2 distribution and Docker daemon. The workstation exposes one RTX 5060 Ti. Status applies to the named evidence and execution environment. See the [machine-readable results](verification/integrated.json).

| Check | Status | Evidence |
| --- | --- | --- |
| Historical RTX and T4 training | Verified on independent hardware | The earlier [WAN crossover](FULLSPEED_WAN_RESULTS.md) used different GPUs. It covers the earlier Qwen pilot. |
| Final independent GPU enrollment, automatic placement, gradient contributions, departure and re-entry | Implemented but unverified | The final independent run requires two consenting physical GPU hosts. The [physical verifier](verify_physical.py) requires distinct device hashes, receipt attribution and a full event trace. |
| Windows package setup, upgrade, rollback prerequisites and scoped uninstall | Verified on local GPU | Install lifecycle and independent package checksums. The guest preflight reached pairing readiness after the Docker CUDA probe. |
| Windows Qwen and SmolLM2, generic GPT-2, CNN, tabular MLP and approved custom factory | Verified on local GPU | Retained reference workflows and the generalized workload matrix through the installed launcher. Each generalized job resumed after update 1 and exported an independently loadable artifact. |
| Automatic choice with one eligible device, notebook execution and project assessment | Verified on local GPU | The installed controller and wheel ran the integration notebook, exported weights and selected the local host. |
| Saved-run comparison, training metrics and integration controls | Verified on local GPU | Chrome rendered the installed dashboard and compared two local CUDA runs. Independently calculated metrics match the saved results. |
| SQLite backup, coordinator loss, clean restore and queue | Verified on local GPU | [Operations drill](verification/operations.json). The restored job produced identical weights and the queue recorded completion, cancellation and induced failure. |
| Two-worker gradients and final parameter parity on one GPU | Verified on local GPU | Two CUDA replicas completed actual gradients from distinct assignments and matched the single-CPU reference. The package-matched local HTTP drill also killed and restarted a real guest worker. Both roles contributed to two commits. The first new commit came 13.68 s after termination. |
| Two independently booted Ubuntu VM workers on one GPU | Verified in shared-GPU virtual machines | [Earlier two-VM experiment](TWO_VM_GPU_TEST.md). The installed release tests here did not repeat that VM topology. |
| Protocol, exact coverage, selection and rejected duplicate physical devices | Verified with CPU fixtures | The selection and elasticity tests exercised useful-contribution predictions, fault cases and stale plans. |
| Ubuntu WSL2 install, upgrade, entry point and removal | Verified in shared-GPU virtual machines | Ubuntu app lifecycle and GPU preflight under WSL2 using the Windows machine's RTX 5060 Ti. |
| Cold worker image import in the test Ubuntu WSL2 daemon | Failed | The verified archive passed hashing, then the Linux containerd content store returned an I/O error. A separate attempt to start the test distribution returned WSL error 6. |
| Native Ubuntu GPU installation and training | Implemented but unverified | Native driver and Docker behavior still need physical Ubuntu validation. |
| Automatic acceleration for arbitrary Python, combined VRAM, distributed model sharding, AMD or macOS workers | Unsupported | The runtime uses synchronous data parallel workers, the supported workload contracts and NVIDIA CUDA. |

The complete local pilot met the recovery and queue targets under its stated workload. The 30-minute local availability observation measured 96.67%. Independent distributed performance and availability over a wider service window are pending. The [benchmark report](PERFORMANCE.md) includes both gains and regressions and gives each result's scope.
