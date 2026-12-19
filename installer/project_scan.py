"""Bounded source-only compatibility assessment for projects, scripts and notebooks."""
import argparse
import ast
import json
import os
from pathlib import Path
import re
import sys


WORKER_PACKAGES = {"torch", "numpy", "transformers", "peft", "safetensors"}
NOTEBOOK_PACKAGES = {"IPython", "ipykernel", "pandas", "datasets", "jupyter", "matplotlib", "sklearn"}
OTHER_FRAMEWORKS = {"tensorflow", "keras", "jax", "flax", "lightning", "pytorch_lightning"}
TORCH_MODELS = {"Sequential", "Linear", "Conv2d", "Module", "LayerNorm", "BatchNorm1d", "BatchNorm2d"}
DATA_READERS = {"TensorDataset", "Dataset", "DataLoader", "load_dataset", "from_dict", "read_csv", "ImageFolder"}
BUILTIN_LOSSES = {"CrossEntropyLoss": "cross_entropy", "MSELoss": "mse", "BCEWithLogitsLoss": "bce_with_logits"}
SKIP_DIRS = {"venv", "env", "__pycache__", "build", "dist", "node_modules"}


def documents(path):
    path = Path(path).expanduser().resolve()
    if path.is_file():
        if path.suffix.lower() == ".py" and path.stat().st_size <= 256 * 1024:
            yield path.name, path.read_text(encoding="utf-8-sig")
            return
        if path.suffix.lower() == ".ipynb" and path.stat().st_size <= 12 * 1024**2:
            notebook = json.loads(path.read_bytes())
            for index, cell in enumerate(notebook["cells"], 1):
                if cell.get("cell_type") == "code":
                    yield f"Cell {index}", "".join(cell["source"])
            return
    if not path.is_dir():
        raise ValueError("Choose a Python script up to 256 KiB, a project folder, or a Jupyter notebook up to 12 MiB.")
    count = 0
    for root, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS)
        for name in sorted(files):
            file = Path(root) / name
            if (file.suffix.lower() not in (".py", ".ipynb") or file.is_symlink()
                    or not file.resolve().is_relative_to(path)):
                continue
            limit = 256 * 1024 if file.suffix.lower() == ".py" else 12 * 1024**2
            if file.stat().st_size > limit:
                continue
            relative = file.relative_to(path).as_posix()
            try:
                if file.suffix.lower() == ".py":
                    yield relative, file.read_text(encoding="utf-8-sig")
                else:
                    notebook = json.loads(file.read_bytes())
                    for index, cell in enumerate(notebook["cells"], 1):
                        if cell.get("cell_type") == "code":
                            yield f"{relative}, cell {index}", "".join(cell["source"])
            except (UnicodeError, json.JSONDecodeError, KeyError, TypeError):
                continue
            count += 1
            if count >= 500:
                return


def parse(source):
    if source.lstrip().startswith("%%"):
        return None
    lines = source.splitlines()
    candidates = (source, "\n".join("" if row.lstrip().startswith(("%", "!")) else row for row in lines))
    for value in candidates:
        try:
            return ast.parse(value)
        except SyntaxError:
            continue
    return None


def symbol(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = symbol(node.value)
        return f"{prefix}.{node.attr}" if prefix else ""
    return ""


def integration(kind, receiver="trainer", loss="cross_entropy"):
    if kind == "trainer":
        line = f"job = relay.fit({receiver})"
    elif kind == "text":
        line = ('job = relay.fit_causal("training.jsonl", model="hf-internal-testing/tiny-random-gpt2",\n'
                '                          batch=8, steps=2, validation_rows=2)')
    elif kind == "custom":
        line = (f'job = relay.train(model, train_dataset, loss_fn="{loss}",\n'
                '                     project_file="reviewed_workload.py", factory_arguments={})')
    else:
        line = f'job = relay.train(model, train_dataset, loss_fn="{loss}", batch_size=32, epochs=2)'
    return f"import relay\n\n{line}\nresult = job.wait()\nprint(result['adapter_path'])\n"


def assess(path):
    roots, datasets, discovered, losses, exports = set(), set(), set(), set(), set()
    matches = []
    skipped = 0
    names, trainers = {}, set()
    previous_location = None
    for location, source in documents(path):
        # A notebook shares its namespace across cells. Separate scripts can reuse variable names.
        scope = location.split(", cell ")[0] if ", cell " in location else "notebook" if location.startswith("Cell ") else location
        if scope != previous_location:
            names, trainers = {}, set()
            previous_location = scope
        tree = parse(source)
        if tree is None:
            skipped += 1
            continue
        nodes = sorted(ast.walk(tree), key=lambda node: getattr(node, "lineno", 0))
        for node in nodes:
            if isinstance(node, ast.Import):
                for entry in node.names:
                    root = entry.name.partition(".")[0]
                    roots.add(root)
                    names[entry.asname or root] = entry.name if entry.asname else root
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.level == 0:
                    roots.add(node.module.partition(".")[0])
                names.update((entry.asname or entry.name, node.module + "." + entry.name)
                             for entry in node.names if entry.name != "*")

        def resolved(node):
            value = symbol(node)
            root, _, suffix = value.partition(".")
            imported = names.get(root, root)
            return imported + ("." + suffix if suffix else "")

        for node in nodes:
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Call):
                factory = resolved(node.value.func)
                if factory in ("transformers.Trainer", "transformers.trainer.Trainer"):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    trainers.update(value for target in targets if (value := symbol(target)))
            if isinstance(node, ast.ClassDef) and any(resolved(item) in ("torch.nn.Module", "torch.nn.modules.Module")
                                                     for item in node.bases):
                discovered.add(node.name + " module")
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name in (
                    "build_model", "collate", "training_step", "evaluate"):
                exports.add(node.name)
            if not isinstance(node, ast.Call):
                continue
            value = resolved(node.func)
            name = value.rsplit(".", 1)[-1]
            if value.startswith(("torch.", "torchvision.", "datasets.", "pandas.")) and name in DATA_READERS:
                datasets.add(name)
            if value.startswith(("torch.nn.", "torchvision.models.")) and (name in TORCH_MODELS or "models." in value):
                discovered.add(name)
            if value.startswith("torch.nn.") and name in BUILTIN_LOSSES:
                losses.add(BUILTIN_LOSSES[name])
            if value.startswith("transformers."):
                if ".AutoModelForCausalLM." in value:
                    discovered.add("Causal language model")
                elif ".AutoModelForSequenceClassification." in value:
                    discovered.add("Hugging Face sequence classifier")
                elif name in ("from_pretrained", "Trainer"):
                    discovered.add("Hugging Face model or Trainer")
            if isinstance(node.func, ast.Attribute) and node.func.attr == "train":
                receiver = symbol(node.func.value)
                if receiver in trainers:
                    matches.append(dict(location=location, line=node.lineno, receiver=receiver,
                                        excerpt=ast.unparse(node)[:160], kind="trainer",
                                        snippet=integration("trainer", receiver)))
            if value.replace("gpu_pool.", "relay.", 1) in ("relay.train", "relay.fit", "relay.fit_text", "relay.fit_causal"):
                kind = {"train": "supervised", "fit": "trainer", "fit_text": "text", "fit_causal": "text"}[name]
                if kind == "text":
                    datasets.add("Text or tokenized input")
                    for argument in node.keywords:
                        if (argument.arg == "model" and isinstance(argument.value, ast.Constant)
                                and isinstance(argument.value.value, str)
                                and re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", argument.value.value)):
                            discovered.add(argument.value.value)
                receiver = symbol(node.args[0]) if kind == "trainer" and node.args else ""
                matches.append(dict(location=location, line=node.lineno, receiver=receiver,
                                    excerpt=ast.unparse(node)[:160], kind=kind,
                                    snippet=integration(kind, receiver or "trainer", sorted(losses)[0] if losses else "cross_entropy")))
    detected = {match["kind"] for match in matches}
    framework = []
    if "transformers" in roots or detected & {"text", "trainer"}:
        framework.append("Hugging Face Transformers")
    if roots & {"torch", "torchvision"} or "supervised" in detected:
        framework.append("PyTorch")
    framework.extend(sorted(roots & OTHER_FRAMEWORKS))
    loss = sorted(losses)[0] if losses else "cross_entropy"
    kind = ("custom" if "build_model" in exports else "trainer" if "trainer" in detected
            else "custom" if "Hugging Face sequence classifier" in discovered
            else "text" if "transformers" in roots or "text" in detected
            else "supervised" if roots & {"torch", "torchvision"} or "supervised" in detected else "unknown")
    recipes = {
        "trainer": ("Trainer adapter handoff", "The live Trainer check confirms the model revision, LoRA settings, "
                    "loss and optimizer. Use the causal API for a general model or recipe."),
        "text": ("Causal LoRA", "Select a built-in causal model, a text or tokenized dataset, and the LoRA recipe."),
        "supervised": ("Supervised PyTorch", "Pass the live model and a map-style dataset. Review the supported layers, "
                       "loss and optimizer, or provide an approved model factory."),
        "custom": ("Custom PyTorch workload", "Review the factory source and approve its exact hash and runtime on "
                   "each participating device. Declare the loss and dataset contract."),
        "unknown": ("Manual review", "Find the live model, the dataset and the training entry point. Choose the causal, "
                    "Trainer or supervised example that fits the project."),
    }
    label, review = recipes[kind]
    dependencies = sorted(roots - sys.stdlib_module_names - WORKER_PACKAGES - NOTEBOOK_PACKAGES
                          - {"__future__", "relay", "gpu_pool"} - OTHER_FRAMEWORKS)
    return dict(
        candidates=matches[:100], frameworks=framework, models=sorted(discovered), datasets=sorted(datasets),
        dependencies_to_review=dependencies, notebook_dependencies=sorted(roots & NOTEBOOK_PACKAGES),
        unsupported_frameworks=sorted(roots & OTHER_FRAMEWORKS), skipped_documents=skipped,
        workflow=label, review=review, supported_datasets=(
            "Map-style PyTorch datasets and tensor datasets" if kind in ("custom", "supervised")
            else "TXT, CSV, JSON, JSONL, map-style text or prepared token rows"),
        hardware="Host CPU and disk for preparation and checkpoints. The installed worker path uses Linux containers "
                 "and a supported NVIDIA GPU. The launcher's preflight verifies device memory.",
        feasibility="Review required" if kind == "unknown" else "Candidate workflow. Confirm the runtime recipe and "
                    "measure compute and transfer costs before sharing.",
        snippet=integration("text" if kind == "unknown" else kind, loss=loss),
        data_delivery="This PC only keeps the active workload local. Sharing permits selected workers to download "
                      "the model, the assigned examples and versioned training tensors. Validation stays with the host.",
    )


def scan(path):
    return assess(path)["candidates"]


def save_integration(path, destination):
    destination = Path(destination)
    if destination.suffix.lower() != ".py":
        raise ValueError("Use a new .py filename for the integration draft.")
    summary = assess(path)
    if summary["candidates"]:
        draft = summary["candidates"][0]["snippet"]
    else:
        draft = summary["snippet"]
    with destination.open("x", encoding="utf-8", newline="\n") as draft_file:
        draft_file.write("# Run after the original project has created the model and dataset.\n" + draft)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--write-integration", type=Path)
    args = parser.parse_args()
    result = save_integration(args.path, args.write_integration) if args.write_integration else assess(args.path)
    print(json.dumps(result, indent=2))
