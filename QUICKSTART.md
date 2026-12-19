# SE-315 quickstart

## Install

1. Open `SE315-Setup.exe` on Windows x64. On Ubuntu 26.04 x64, run `sh ./SE315-Ubuntu-x64.run`. Open **SE-315** from the new shortcut.
2. In **First-run checks and storage**, select **Check this computer**. Start local Docker if needed. When you start a training or lending role, the app checks CUDA inside Docker.
3. Install `gpu_pool-0.6.0rc1-py3-none-any.whl` in the Python environment that runs your notebook.

```sh
python -m pip install ./gpu_pool-0.6.0rc1-py3-none-any.whl
```

Use a clean Python 3.11 environment with PyTorch and safetensors for supervised examples. Text examples were verified with Transformers 5.2.0, PEFT 0.18.1 and Accelerate 1.12.0. An incompatible optional torchao package can prevent PEFT from initializing, so keep it out of the clean example environment. The packaged worker has its own pinned runtime.

## Train with the example data

1. Make a host asset folder. Put `runtime/adaptive-worker-final.tar.gz` from the release bundle in that folder. For a warm local notebook job, the app can reuse an already installed exact image without the archive.
2. Prepare the pinned SmolLM2 or Qwen model folder using the instructions in [Compatibility](COMPATIBILITY.md).
3. In the app, select the host asset folder. Under **Open notebook or project**, choose **This PC only** and save. Leave **Worker optimization** at **Standard FP32** for the first run.
4. Open [train_text.ipynb](installer/examples/train_text.ipynb), or from the project root run the following with the model directory you prepared.

```sh
python installer/examples/train_text.py --model-dir PATH_TO_HOST_ASSETS/smollm2/model
```

Add `--model qwen` and use `HOST_ASSETS/qwen/model` for the Qwen example. The one-update example uses eight training rows and two held-out rows. Open the current job in the app to see progress. After training, the command prints the saved adapter location and held-out loss. For an independent reload, set `SE315_BASE_MODEL` to the prepared model directory and run `python installer/examples/load_adapter.py ADAPTER_FOLDER`.

## Integrate your own project

1. In **Open notebook or project**, enter the path to a Python script, Jupyter notebook, or project folder and select **Assess project**. Review the detected framework, training calls, dependencies and suggested workflow.
2. Select **This PC only** and save the notebook configuration for a local run. Use **Copy integration draft** to start a separate cell. The draft uses your project's live model or Trainer and dataset objects.
3. For a ready-to-run supervised example, open [integrate_project.ipynb](installer/examples/integrate_project.ipynb). Use [generic causal training](GENERIC_CAUSAL.md) for a new Hugging Face model or [the PyTorch API](PYTORCH_WORKLOAD.md) for supported supervised models and approved project factories.
4. Run the reviewed submission from your Python environment and monitor its job ID in the launcher. `job.wait()` returns the artifact path and evaluation. The example notebooks show how to reload the model.

You can also preview and save an integration draft from Python. Choose a new path for the draft.

```python
import gpu_pool

assessment = gpu_pool.assess_project("your_training_notebook.ipynb", integration_file="se315_integration.py")
print(assessment["workflow"])
print(assessment["review"])
```

## Lend a GPU

Use the same app release on both computers. The host opens a shared session over an existing private HTTPS route and copies a pairing link. On the other computer, open **Lend my GPU**, paste the link, verify the invite, and select **Lend when free**. Keep the link private. The guest can pause or stop lending. In Automatic mode a guest can remain on standby if compatible timing data is missing or its estimated contribution is too small.

Open **Training history and reports** to compare two saved runs, download JSON or CSV, or open an exported model folder. Each comparison shows the selected run's wall time, update count, measured work rate and evaluation. The current job also shows validation loss when recorded, held-out metrics, and the synchronization and input traffic reported by its workers. Use **Notebook queue** to see the model and position of waiting jobs or cancel one.

The integration panel can draft a causal, supervised or approved custom submission from the selected workload, batch, duration and checkpoint settings. Run that draft in the Python environment that owns the model or dataset. Use the launcher’s role and worker optimization controls for device and precision preferences. [Compatibility](COMPATIBILITY.md)

### Upgrade, rollback and removal

Close SE-315 and run the new installer. Windows keeps an extracted application folder for each installer. Ubuntu switches the active release while retaining earlier application folders. Keep a copy of the previous installer and rerun it to make that version active again. Keep a backup of your job and model state before you upgrade or roll back.

Use the matching downloaded installer with `--uninstall` after closing SE-315. For example, run `./SE315-Setup.exe --uninstall` in PowerShell or `sh ./SE315-Ubuntu-x64.run --uninstall` on Ubuntu. This removes that release's installed application and its active shortcut. Job state, downloaded models and Docker images stay on disk.

Check **First-run checks and storage** before importing the worker. The pinned worker archive is roughly 4 GB and is reused when the exact image is already loaded. Budget 20 GiB of free space on the host volume and 14 GiB in the Docker engine filesystem for a cold import. Model files, submitted examples and checkpoints use additional space that varies by workload.

The [workload examples](WORKLOAD_EXAMPLES.md) cover the remaining examples, including independent inference for supervised models.

For checkpoint backup and restoration, authenticated availability monitoring, and queue and resource reports, see the [operator guide](OPERATIONS.md).
