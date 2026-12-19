# Runnable workload examples

Install the matching wheel, open SE-315, and select **This PC only** under **Open notebook or project**. Set the host asset folder. Use the pinned worker archive in the release's `runtime` directory for cold setup. Run these commands from the release directory in your notebook Python environment.

| Workload | Command |
| --- | --- |
| Reference Qwen LoRA | `python installer/examples/train_text.py --model qwen --model-dir host-assets/qwen/model` |
| Generic Hugging Face causal LM | `python installer/examples/train_workloads.py language --dataset installer/examples/sample.jsonl` |
| Fashion-MNIST CNN | `python installer/examples/train_workloads.py vision --dataset example-data/fashion` |
| Tabular regression | `python installer/examples/train_workloads.py tabular --dataset example-data/diabetes.csv --preprocessing normalization.json` |
| Approved custom oscillator | `python installer/examples/train_workloads.py custom` |
| Notebook integration | Open `installer/examples/integrate_project.ipynb` in Jupyter and run its four code cells. |
| Independent inference | `python installer/examples/load_torch.py "ARTIFACT_DIRECTORY"` for a supervised model, or the adapter reload command below. |

Prepare Qwen or SmolLM2 using [Compatibility](COMPATIBILITY.md). The generic example uses the public tiny GPT-2 fixture. Use `--model` for another supported model or `--model-path` for an existing snapshot. [Tiny GPT-2 checkpoint](https://huggingface.co/hf-internal-testing/tiny-random-gpt2)

The release includes the four Fashion-MNIST IDX files checked by the vision script. It uses the first 192 training images and 64 test images. The tabular CSV is the scikit-learn diabetes fixture. Apply the saved normalization to new tabular inputs and reverse label scaling on the predictions. [Fashion-MNIST project](https://github.com/zalandoresearch/fashion-mnist) · [Diabetes data provenance](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html)

Before opening the app for the custom example, approve the SHA-256 of `installer/examples/oscillator_workload.py` and the exact worker image ID in `runtime/worker-release.json`. Use the launcher environment command in [Custom projects](PYTORCH_WORKLOAD.md#custom-projects). Each owner must approve the pair before their worker runs this code.

Use the printed artifact folder to reload a Qwen adapter against your local weights in a separate process.

```powershell
$env:SE315_BASE_MODEL = (Resolve-Path host-assets/qwen/model).Path
python installer/examples/load_adapter.py "ARTIFACT_DIRECTORY"
```

Set the equivalent environment variable on Linux. For supervised inference, pass `--input inputs.json` with model-ready values shaped as a batch. Without it the script uses one zero input. Add `--oscillator` to load the reviewed custom example. Compare artifact evaluation with the job report.
