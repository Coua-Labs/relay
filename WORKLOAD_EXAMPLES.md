# Runnable workload examples

Install the matching notebook client, start the launcher, and select a notebook training mode. Run the examples from the checkout in the same Python environment you use for notebooks.

| Workload | Command | Output |
| --- | --- | --- |
| Causal language model | `python installer/examples/train_workloads.py language --dataset installer/examples/sample.jsonl` | LoRA adapter and held-out token-weighted loss |
| Vision | `python installer/examples/train_workloads.py vision --dataset ./fashion-mnist` | Full CNN state, Fashion-MNIST held-out accuracy and cross-entropy |
| Tabular | `python installer/examples/train_workloads.py tabular --dataset ./table.csv --label target --preprocessing ./normalization.json` | Full MLP state, error on the held-out split and normalization constants |
| Custom | `python installer/examples/train_workloads.py custom` | Full oscillator model state and custom MAE and RMSE |

The language example accepts another causal model with `--model` or a local model folder with `--model-path`. The default is the public tiny GPT-2 fixture. The example reads user-supplied TXT, CSV, JSONL or JSON text. It uses LoRA rank 2, three updates and a held-out split. [Tiny GPT-2 checkpoint](https://huggingface.co/hf-internal-testing/tiny-random-gpt2)

The vision example expects the four original gzipped IDX files in the named directory. It verifies their published digests, converts 28 × 28 grayscale images to float tensors in the range 0–1 and uses the official training and test splits. This small example uses 192 training images and 64 held-out test images. [Fashion-MNIST dataset and hashes](https://github.com/zalandoresearch/fashion-mnist)

The tabular example reads numerical CSV columns. Pass `--features` to choose an ordered list of columns. It shuffles the rows with a fixed seed, then fits normalization using training rows only. For inference, rescale the input using `normalization.json` and invert the label scaling after prediction. The verification run uses the scikit-learn diabetes benchmark exported as a CSV. [Regression benchmark and data provenance](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html)

The custom example generates oscillator data and uses the independent [oscillator factory](installer/examples/oscillator_workload.py) for model construction, per-example loss and evaluation. Approve the source hash paired with the exact runtime image on the devices that will run the job. The [PyTorch API](PYTORCH_WORKLOAD.md) shows the approval command and how to reload a custom model with its reviewed factory.

Read the completed job's JSON report or open its dashboard for loss, progress and held-out metrics. Use the returned artifact path with `gpu_pool.load_torch_model` for vision and tabular inference. For the custom artifact, also pass `factory=oscillator_workload.build_model`. For the causal adapter, load the pinned base and attach the adapter through PEFT.
