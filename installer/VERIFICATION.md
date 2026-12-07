# Installer verification

The launcher downloads were served over a private HTTPS URL, downloaded to Downloads directories outside the checkout, and verified before launch. A request without the link secret returned HTTP 404. The two published Drive files use restricted owner access, and Drive reported the same SHA-256 as the local files.

| Download | Bytes | SHA-256 |
| --- | ---: | --- |
| `SE315-Setup.exe` | 10,982,400 | `5d411722746ca43f32e191f9e341fe46787e71a141ec68506ac11deea95d3df8` |
| `SE315-Ubuntu-x64.run` | 29,233 | `7655a78c18717166747afc26c0fd7b614feae01c45e2cf2dcd7aa66bf8580feb` |

## Downloaded-artifact checks

| Run | Starting condition | Wall time | Observed outcome |
| --- | --- | ---: | --- |
| Windows role selection and reopen | Clean app state on prepared Windows 11. WSL2, Docker Desktop, NVIDIA driver and worker image already present. | 1.58 s first, 1.11 s repeat | The menu accepted the guest choice. The next launch reused the role and runtime. The final downloaded build reached **Ready to join** in 2.01 s. |
| Windows prepared host | Original prepared workspace at `C:\sem5\Cloud\Project5\pilot`. | 88.34 s | The packaged host reused the original P3 image and source preset, passed CUDA smoke and committed one bounded solo update over the local coordinator. |
| Windows host without checkout | Explicit host folder outside Git at `C:\Users\Hank47\Downloads\SE315 Feature 2 Test Data`. Windows dependencies and the pre-existing Docker image were warm. | 82.51 s | The downloaded launcher verified the host assets, reused the cache, passed CUDA smoke and committed one bounded solo update. |
| Ubuntu cold runtime setup | Disposable Ubuntu 26.04 WSL2 import from Canonical's official image. Docker and Tailscale absent, no launcher state or worker image, existing Windows GPU driver exposed via GPU-PV. | 124.98 s install, 5.34 s repeat | The final downloaded package installed Ubuntu's native Docker Engine 29.1.3, pulled the Ubuntu probe image and confirmed GPU visibility in a container. It reached **Ready to join** on both launches. Tailscale remained absent. |
| Ubuntu guest setup and reopen | Fresh app state on a prepared Ubuntu 26.04 VM with native Docker and an existing pinned image. | 0.70 s first, 0.56 s repeat | The package ran from `~/Downloads/SE315-Feature2`. The installed command reopened it with the saved role. Tailscale was absent. |
| Ubuntu interruption and resume | Real coordinator. Intentionally cut the model response after 17,825,792 bytes. | 1.19 s interrupted, 30.03 s retry | The retry reused verified files, requested `Range: bytes=17825792-`, received HTTP 206, verified the completed model and passed CUDA smoke. |
| Ubuntu paired training | Two prepared Ubuntu VMs. Guest used the packaged app and warm cache. Both VMs used the same physical RTX 5060 Ti, verified by matching GPU UUIDs. | 240.12 s guest, 395.77 s host | The guest verified the image and model, passed CUDA smoke, and reported the first and second committed updates. Both workers exited successfully. The durable audit verified four receipts, a 4+4 split and 508 valid targets per role at each update. |

The Ubuntu interruption and paired training used a preceding build with the same worker and transfer path. The final build was downloaded and checked on both platforms. It adds a persistent terminal for the Applications shortcut and lets a host change its remembered source folder. The first Windows host run used the first packaging build of the same P3 setup and training code. The tests reused the pinned image in both prepared VM workers. There was other activity on the shared GPU and host disks during the paired run, so these are journey times.

The runs used scripted CLI interactions. Human-supplied clicks, approvals and commands were **0 / 0 / 0** for the Windows and prepared Ubuntu checks. The menu run injected one initial role choice and one Enter on reopen. The VM harness supplied the guest invite file path and the trusted HTTPS certificate. The signed-in Tailscale device-share path and the independent friend’s laptop remain unverified.

The disposable WSL2 run used the final Ubuntu package from its Downloads directory and a preauthorized test sudo account. The script supplied the role choice and one Enter on reopen. Human-supplied clicks, approvals and commands were **0 / 0 / 0** for this run. A separate clean App Sandbox VM did not complete OS provisioning within the 600-second online wait. A cold Windows dependency install and a full cold worker image import remain unverified. [Canonical Ubuntu 26.04 images](https://releases.ubuntu.com/26.04/).
