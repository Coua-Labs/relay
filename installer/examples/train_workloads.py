"""Runnable causal, vision, tabular and custom SE-315 examples."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import struct

import torch
from torch import nn
from torch.utils.data import TensorDataset


FASHION_DIGESTS = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


def fashion_data(folder, split, count):
    def verified(kind):
        name = f"{split}-{kind}.gz"
        path = folder / name
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "md5").hexdigest() != FASHION_DIGESTS[name]:
                raise ValueError(f"Unexpected Fashion-MNIST bytes in {name}.")
        return gzip.open(path, "rb")

    with verified("images-idx3-ubyte") as images, verified("labels-idx1-ubyte") as targets:
        magic, size, height, width = struct.unpack(">4I", images.read(16))
        label_magic, labels = struct.unpack(">2I", targets.read(8))
        if (magic, label_magic, height, width, size) != (2051, 2049, 28, 28, labels) or count > size:
            raise ValueError("Unexpected Fashion-MNIST data dimensions.")
        x = torch.frombuffer(bytearray(images.read(count * 28 * 28)), dtype=torch.uint8)
        y = torch.frombuffer(bytearray(targets.read(count)), dtype=torch.uint8)
    return TensorDataset(x.reshape(count, 1, 28, 28).float() / 255, y.long())


def vision(folder):
    torch.manual_seed(315)
    model = nn.Sequential(nn.Conv2d(1, 8, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Flatten(), nn.Linear(16 * 7 * 7, 10))
    return model, fashion_data(folder, "train", 192), fashion_data(folder, "t10k", 64), {
        "epochs": 2, "batch_size": 48, "microbatch": 8, "learning_rate": .004,
        "optimizer": "adamw", "loss_fn": "cross_entropy", "work_unit": "images",
        "checkpoint_interval": 2, "evaluation_interval": 2,
    }


def tabular(path, features, label):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        feature_names = features or [key for key in reader.fieldnames or [] if key != label]
        if label not in (reader.fieldnames or ()) or not feature_names or label in feature_names:
            raise ValueError("Choose CSV feature columns and a separate label column.")
        examples = [(list(map(float, (row[name] for name in feature_names))), float(row[label])) for row in reader]
    if len(examples) < 12:
        raise ValueError("Provide at least 12 rows for the tabular example.")
    x = torch.tensor([row[0] for row in examples])
    y = torch.tensor([row[1] for row in examples]).reshape(-1, 1)
    order = torch.randperm(len(examples), generator=torch.Generator().manual_seed(315))
    held_out = min(256, len(examples) // 5)
    train, validation = order[held_out:], order[:held_out]
    x_mean, x_scale = x[train].mean(0), x[train].std(0, unbiased=False).clamp_min(1e-8)
    y_mean, y_scale = y[train].mean(0), y[train].std(0, unbiased=False).clamp_min(1e-8)
    x, y = (x - x_mean) / x_scale, (y - y_mean) / y_scale
    torch.manual_seed(315)
    model = nn.Sequential(nn.Linear(x.shape[1], 24), nn.ReLU(), nn.Linear(24, 1))
    preprocessing = dict(features=feature_names, label=label, feature_mean=x_mean.tolist(),
                         feature_scale=x_scale.tolist(), label_mean=y_mean.item(), label_scale=y_scale.item())
    return model, TensorDataset(x[train], y[train]), TensorDataset(x[validation], y[validation]), {
        "epochs": 2, "batch_size": 64, "microbatch": 8, "learning_rate": .01, "optimizer": "adam",
        "loss_fn": "mse", "checkpoint_interval": 2, "evaluation_interval": 2,
    }, preprocessing


def custom():
    try:
        from . import oscillator_workload
    except ImportError:
        import oscillator_workload

    torch.manual_seed(315)
    options = {"width": 12}
    model = oscillator_workload.build_model(options)
    x = torch.linspace(-2, 2, 67).unsqueeze(1)
    y = torch.sin(x * 2) + .25 * torch.cos(x * 4)
    keep = torch.arange(len(x)) % 5 != 0
    return model, TensorDataset(x[keep], y[keep]), TensorDataset(x[~keep], y[~keep]), {
        "epochs": 3, "batch_size": 17, "learning_rate": .02, "optimizer": "adam",
        "loss_fn": "mse", "evaluation_interval": 2, "checkpoint_interval": 2,
        "project_file": Path(oscillator_workload.__file__), "factory_arguments": options,
    }


def submit(kind, dataset=None, *, model=None, model_path=None, features=None, label="target"):
    import gpu_pool

    if kind == "language":
        return gpu_pool.fit_causal(dataset, model=model or "hf-internal-testing/tiny-random-gpt2",
                                  model_path=model_path, steps=3, batch=4, sequence_length=128,
                                  lora_rank=2, validation_rows=2, lora_targets="all-linear",
                                  checkpoint_interval=1, evaluation_interval=1), {}
    if kind == "vision":
        shape, training, validation, settings = vision(dataset)
        preprocessing = {"input_shape": [1, 28, 28], "pixel_divisor": 255}
    elif kind == "tabular":
        shape, training, validation, settings, preprocessing = tabular(dataset, features, label)
    else:
        shape, training, validation, settings = custom()
        preprocessing = {}
    return gpu_pool.train(shape, training, validation_dataset=validation, **settings), preprocessing


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=("language", "vision", "tabular", "custom"))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--features", nargs="+")
    parser.add_argument("--label", default="target")
    parser.add_argument("--preprocessing", type=Path)
    args = parser.parse_args()
    if args.workload != "custom" and args.dataset is None:
        parser.error("--dataset is required for language, vision, and tabular examples.")
    job, preprocessing = submit(args.workload, args.dataset, model=args.model, model_path=args.model_path,
                                features=args.features, label=args.label)
    if preprocessing and args.preprocessing:
        args.preprocessing.write_text(json.dumps(preprocessing, indent=2) + "\n", encoding="utf-8")
    print(job.id, flush=True)
    print(json.dumps(job.wait(), indent=2))
