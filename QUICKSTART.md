# Run your first Relay job

Use the complete 0.7.0 release folder. A source checkout alone lacks the pinned GPU runtime. The tabular example trains a small network on generated data and needs no language model download.

## 1. Prepare the machine

Use Windows x64 with Docker Desktop running Linux containers through WSL2, or Ubuntu x86-64 with Docker, Python 3.11+ and NVIDIA Container Toolkit. You need a supported NVIDIA driver and enough memory for one model replica. For a cold import, budget 20 GiB on the host and 14 GiB in Docker's filesystem. The installer checks the image store before loading the runtime.

From the extracted release folder run `python verify_baseline_release.py .` with Python 3.11 or later. If integrity verification fails, obtain a clean copy before installing.

| Platform | Desktop installation | Open later |
| --- | --- | --- |
| Windows | Run `Relay-Setup.exe` | Start menu → Relay GPU Training |
| Ubuntu | Run `sh ./Relay-Ubuntu-x64.run` | Applications → Relay or `~/.local/bin/relay-desktop` |

## 2. Configure the desktop

1. Open **System checks & storage** and choose **Check this computer**.
2. Select **This PC only**. Set **Host artifact folder** to the absolute path of the release's `runtime` directory for this example.
3. Expand **Open notebook or project**, choose **This PC only** as the notebook training mode and select **Save notebook configuration**. Leave the controller running.

## 3. Submit from a terminal

Use a dedicated Python 3.11+ virtual environment. Install a compatible PyTorch build, then install the bundled wheel from this directory. The wheel provides the `relay` command and Python import. Use the bundled distribution to avoid unrelated packages with similar names.

```sh
python -m pip install torch safetensors
python -m pip install ./relay_training-0.7.0-py3-none-any.whl
relay --version
relay status
relay jobs submit --config installer/examples/tabular_example.json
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
- **Missing runtime** — Check the host artifact folder, archive checksum and Docker storage. Preserve existing checkpoints.
- **No GPU detected** — Confirm `nvidia-smi` on the machine and CUDA access in Docker before pairing.
- **Another relay command is installed** — Activate the dedicated environment and use `python -m relay_cli --version`. On Ubuntu the desktop launcher is also available as `relay-desktop`.

See [workload examples](docs/WORKLOAD_EXAMPLES.md) for vision and language models and [release notes](RELEASE_NOTES.md) for upgrades.
