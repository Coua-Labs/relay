# Feature 3 verification

The packages were built from the installer branch with the Feature 1 solo implementation integrated from `462efc6`. Test copies ran from Downloads outside the repository. The restricted Drive copies reported the published SHA-256 values.

| Package | SHA-256 |
| --- | --- |
| `SE315-Setup.exe` | `68f4a0be22f45be3cae6d95785ae1127f6a14c99a2a3d0f694d7c96c0ab0d147` |
| `SE315-Ubuntu-x64.run` | `927a2ae5bdfe19e7834efe2ce2a5668e7ffb8c52d7552b2003c856f7486912f4` |

## Windows

The packaged GUI started from the installed Start shortcut on a prepared Windows 11 and Docker Desktop environment. It ran the packaged `train_on_pc.py` workflow with one worker, prefetch on, batch 8, and container network disabled. Opening the shortcut during training returned to the same controller and job. Two updates finished in **61.74 seconds**. The durable checkpoint has two receipts and the manifest identifies only the host role. The final package adds checkpoint recovery after a failed setup retry. Its hash-matched Start shortcut reopened the same completed checkpoint and displayed the two updates.

Checkpoint `D:\Project5-VM-Test\feature3-lab\windows-delivered-jobs\p3-gui-a911a333e256\state.sqlite`. The original host artifact folder was `C:\sem5\Cloud\Project5\pilot\artifacts`. Both App Sandbox GPU VMs were stopped for the native Windows run and restarted after it. A retry with both GPU-sharing VMs online had previously failed with a CUDA allocation error. The packaged Windows CLI also reached **Ready to join** in noninteractive setup mode.

## Ubuntu

The two prepared Ubuntu 26.04 VMs fetched and checked the final package over private HTTPS, laid down the Applications entry, and ran its installed command. Browser testing reached the real GUI controllers through SSH forwarding. The lab used a temporary read-only HTTP archive mount on the host VM and local pinned model caches. No extra filesystem service is required to run from a normal prepared host folder.

The shared GUI created the job, exposed its copyable invite, rejected a duplicate Start, and displayed the guest role and GPU identity. The tests exercised **Stop lending** and **Stop job**. The stopped coordinator had zero commits and retained one pending receipt in its SQLite checkpoint. Reopening and resuming selected the same job.

The same job finished at **two committed updates**. The UI showed **Fixed 4 + 4**, **four examples per worker on the last update**, and **two workers sharing one GPU**. The durable database contained one host and one guest receipt per update, with the same 4+4 allocations. Only one shared job directory was created. The two Ubuntu VMs reported matching RTX 5060 Ti UUIDs. Simultaneous CUDA warm-up hit allocation errors on this card, so the recovery test staggered GPU use. The guest supplied its two receipts and released the GPU, then the host resumed using the final package. The last resume took **128.45 seconds** through completion and the durable-state check.

The home, running host, lending guest, and completed job captures were reviewed at **1280 × 800**. The guest capture shows its live training stage. Invite text was never placed in the captured views.

## Test boundaries

The Feature 3 GUI tests used prepared machines and an already-loaded worker image. Earlier Feature 2 dependency installation on clean Ubuntu WSL2 remains documented in [installer verification](VERIFICATION.md). The cold image-import budget remains 20 GiB. Windows Tailscale device-share acceptance on the friend’s laptop was outside this test.
