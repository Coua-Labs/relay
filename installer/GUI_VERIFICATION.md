# Feature 3 verification

The packages were built from the installer branch with the Feature 1 solo implementation integrated from `462efc6`. Test copies ran from Downloads outside the repository. The restricted Drive copies reported the published SHA-256 values.

| Package | SHA-256 |
| --- | --- |
| `SE315-Setup.exe` | `d49c2573e54e043afc5b8f4405014241705b304b803689f41182cebef2edca2f` |
| `SE315-Ubuntu-x64.run` | `8eb13fbd4dbd56cd47aa1f0f71a1fe9397cc1f0300055adbae447481c181b844` |

## Windows

The final installer registered a Start shortcut targeting the same executable hash. The installed shortcut started the GUI using the prepared Windows 11 and Docker Desktop environment. The GUI ran the packaged `train_on_pc.py` workflow with one worker, prefetch on, batch 8, and container network disabled. Opening the shortcut during training returned to the same controller and job. Two updates finished in **61.74 seconds**. The durable checkpoint has two receipts and the manifest identifies only the host role.

Checkpoint `D:\Project5-VM-Test\feature3-lab\windows-delivered-jobs\p3-gui-a911a333e256\state.sqlite`. The original host artifact folder was `C:\sem5\Cloud\Project5\pilot\artifacts`. Both App Sandbox GPU VMs were stopped for the native Windows run and restarted after it. A retry with both GPU-sharing VMs online had previously failed with a CUDA allocation error. The packaged Windows CLI also reached **Ready to join** in noninteractive setup mode.

## Ubuntu

The two prepared Ubuntu 26.04 VMs fetched and checked the final package over private HTTPS, laid down the Applications entry, and ran its installed command. Browser testing reached the real GUI controllers through SSH forwarding. The lab used a temporary read-only HTTP archive mount on the host VM and local pinned model caches. No extra filesystem service is required to run from a normal prepared host folder.

The shared GUI created the job, exposed its copyable invite, rejected a duplicate Start, and displayed the guest role and GPU identity. The tests exercised **Stop lending** and **Stop job**. The stopped coordinator had zero commits and retained one pending receipt in its SQLite checkpoint. Reopening and resuming selected the same job.

## Test boundaries

The Feature 3 GUI tests used prepared machines and an already-loaded worker image. Earlier Feature 2 dependency installation on clean Ubuntu WSL2 remains documented in [installer verification](VERIFICATION.md). The cold image-import budget remains 20 GiB. Windows Tailscale device-share acceptance on the friend’s laptop was outside this test.
