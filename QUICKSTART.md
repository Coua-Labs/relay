# Run your first Relay job

**Public download status.** Relay 0.7.0 installers, wheel, and example are available from the [release page](https://github.com/Coua-Labs/relay/releases/tag/v0.7.0). The required pinned GPU runtime has no public download. A new user can install and open Relay, but needs the verified runtime before starting a GPU job. The steps below apply once you have that archive. The tabular example trains on generated data and needs no language model download.

## 1. Prepare the machine

Use Windows x64 with [Docker Desktop running Linux containers through WSL2](https://docs.docker.com/desktop/features/gpu/), or Ubuntu 22.04, 24.04, or 26.04 x86-64 with Docker Engine, [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), and the containerd image store enabled. Use Python 3.11 or later for the wheel and the Ubuntu desktop. Relay requires NVIDIA compute capability 7.5 or newer and at least 3 GiB of available VRAM for a local job. The driver cutoff is 572.61 on Windows and WSL2, or 570.26 on native Ubuntu. See [compatibility](docs/COMPATIBILITY.md) for Docker configuration.

A cold import can require up to 20 GiB free on the Docker storage volume and requires 14 GiB free inside Docker's filesystem. Keep room for the 3.74 GiB archive, too. The installer checks the image store before loading the runtime.

Download the installer for your platform, the [wheel](https://github.com/Coua-Labs/relay/releases/download/v0.7.0/relay_training-0.7.0-py3-none-any.whl), and [tabular_example.json](https://github.com/Coua-Labs/relay/releases/download/v0.7.0/tabular_example.json) into one directory. Compare each file with [SHA256SUMS-release-assets.txt](https://github.com/Coua-Labs/relay/releases/download/v0.7.0/SHA256SUMS-release-assets.txt) before running it. On Windows use `Get-FileHash -Algorithm SHA256 -Path .\Relay-Setup.exe` and repeat for the wheel and JSON. On Ubuntu run `sha256sum Relay-Ubuntu-x64.run relay_training-0.7.0-py3-none-any.whl tabular_example.json` and compare the three hashes.

For offline runtime setup, place the verified `adaptive-worker-final.tar.gz` in a writable directory such as `runtime`. Its size is 4,011,648,851 bytes (3.74 GiB) and its SHA-256 is `80176677300d64341c6cc67ea9fc690a57da641b570223f545dcb2349fa2300b`. Docker and GPU prerequisites must be ready before training. Relay 0.7.0 imports the verified archive when needed and does not fetch it. Use the same directory if you already have a valid archive.

| Platform | Desktop installation | Open later |
| --- | --- | --- |
| Windows | Run `Relay-Setup.exe` | Start menu → Relay GPU Training |
| Ubuntu | Run `sh ./Relay-Ubuntu-x64.run` | Applications → Relay or `~/.local/bin/relay-desktop` |

## 2. Configure the desktop

1. Open **System checks & storage** and choose **Check this computer**.
2. Select **This PC only**. Set **Host artifact folder** to the absolute path of the writable directory containing `adaptive-worker-final.tar.gz`.
3. Expand **Open notebook or project**, choose **This PC only** as the notebook training mode and select **Save notebook configuration**. Leave the controller running.

## 3. Submit from a terminal

From the download directory, create a dedicated Python 3.11+ virtual environment. On Windows, run the following in PowerShell with a supported Python already on your path.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Ubuntu, select a Python 3.11+ interpreter with its matching `venv` package installed.

```sh
python3 -m venv .venv
. .venv/bin/activate
```

Install PyTorch and safetensors in that environment. For an offline client setup, transfer compatible wheels for both packages and their dependencies in advance. Then install the Relay wheel, which provides the `relay` command and Python import.

```sh
python -m pip install torch safetensors
python -m pip install ./relay_training-0.7.0-py3-none-any.whl
relay --version
relay status
relay doctor
relay jobs submit --config tabular_example.json
```

Copy the returned job ID in place of JOB_ID. The example runs two updates. The first launch can take longer while Docker imports the runtime.

```sh
relay jobs watch JOB_ID
relay jobs export JOB_ID --format json --out run.json
```

Open **Run details** for device measurements. After completion choose **Open model**. In Python, reconnect to the same job and load its weights.

```python
import relay

result = relay.reconnect("JOB_ID").wait()
model = relay.load_torch_model(result["adapter_path"])
```

The SDK retains the result key `adapter_path` for both adapters and complete models.

## 4. Add a trusted guest

Install matching Relay versions on both machines. Configure a private HTTPS route reachable from the guest and its Docker engine. Select **Shared session** on the host, open the session and copy a private pairing link. On the guest select **Join & lend GPU**, review the host and select **Lend when free**. Admit the ready device on the host. Verify both workers have committed contributions. Automatic mode can keep a worker on standby.

## Troubleshooting

- **Controller offline** — Open Relay Desktop with the same user account and state directory. Run `relay doctor`.
- **Missing runtime** — Check that the selected host artifact folder contains the exact archive above. If you have no verified copy, the public v0.7.0 downloads cannot start a GPU job. If the checksum fails, keep your checkpoints and replace only the archive with a verified copy.
- **No GPU detected** — Confirm `nvidia-smi` on the machine and CUDA access in Docker before pairing.
- **Another relay command is installed** — Activate the dedicated environment and use `python -m relay_cli --version`. On Ubuntu the desktop launcher is also available as `relay-desktop`.

See [workload examples](docs/WORKLOAD_EXAMPLES.md) for vision and language models and [release notes](RELEASE_NOTES.md) for upgrades.
