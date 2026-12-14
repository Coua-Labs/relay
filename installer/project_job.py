"""Stage bounded submissions, and export the checkpoint with the pinned image."""
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

MODEL = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"


SUPPORTED_BATCHES = (8, 32, 64, 128, 256, 512, 1024, 2048, 8192)
MAX_ROWS = 65_536


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def save(path, value):
    path.write_bytes(canonical(value) + b"\n")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def stage(root, data, *, allow_new=True):
    from model_profiles import GENERIC_CAUSAL, MODELS

    if data.get("workload_contract") == GENERIC_CAUSAL:
        return stage_generic(root, data, allow_new=allow_new)
    if data.get("workload_contract") == "torch-supervised-v1":
        return stage_supervised(root, data, allow_new=allow_new)

    rows, batch, steps = data["rows"], data["batch"], data["steps"]
    model = data.get("model", MODEL)
    profile = MODELS[model]
    seed = data.get("seed", 315)
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("Invalid random seed.")
    validation = data.get("validation", [])
    if not isinstance(validation, list) or len(validation) > 32:
        raise ValueError("Invalid validation split.")
    if (type(batch) is not int or batch not in SUPPORTED_BATCHES or type(steps) is not int or not 1 <= steps <= MAX_ROWS // batch
            or not isinstance(rows, list) or len(rows) != batch * steps
            or not 0 < data["learning_rate"] <= .01 or not re.fullmatch("[0-9a-f]{64}", data["frozen_sha256"])):
        raise ValueError("Invalid submitted recipe.")
    for row in (*rows, *validation):
        tokens, labels = row["tokens"], row["labels"]
        if (set(row) != {"tokens", "labels"} or not isinstance(tokens, list) or not isinstance(labels, list)
                or not 2 <= len(tokens) <= 128 or len(tokens) != len(labels)
                or any(type(t) is not int or not 0 <= t < profile["vocab_size"] for t in tokens)
                or any(type(y) is not int or y not in (t, -100) for t, y in zip(tokens, labels))
                or not any(y != -100 for y in labels[1:])):
            raise ValueError("Invalid submitted token or label row.")
    initial = base64.b64decode(data["initial"], validate=True)
    if not 64 <= len(initial) <= 2 * 1024**2:
        raise ValueError("Invalid initial LoRA tensor size.")
    fingerprint = digest(canonical(rows))
    spec = dict(dataset_fingerprint=fingerprint, frozen_sha256=data["frozen_sha256"],
                learning_rate=data["learning_rate"], batch=batch, steps=steps, model_revision=profile["revision"])
    if model != MODEL:
        spec["model"] = model
    if seed != 315:
        spec["seed"] = seed
    if validation:
        spec["validation_fingerprint"] = digest(canonical(validation))
    name = "project-" + digest(canonical(spec) + initial)[:24]
    destination = root / name
    if destination.is_dir():
        return name
    if not allow_new:
        return None
    root.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".submission-", dir=root))
    try:
        (temp / "data").mkdir()
        (temp / "model").mkdir()
        ordered = [dict(row, id=f"submitted-{i:06d}") for i, row in enumerate(rows)]
        half = batch // 2
        save(temp / "data/host.json", [r for i, r in enumerate(ordered) if i % batch < half])
        save(temp / "data/guest.json", [r for i, r in enumerate(ordered) if i % batch >= half])
        save(temp / "data/validation.json", [dict(row, id=f"validation-{index:06d}")
                                            for index, row in enumerate(validation)])
        save(temp / "source.json", {"model": model, "model_revision": profile["revision"], "dataset": "submitted",
                                     "dataset_fingerprint": fingerprint, "rows_used": len(rows)})
        save(temp / "recipe.json", spec)
        (temp / "initial.safetensors").write_bytes(initial)
        temp.rename(destination)
    finally:
        if temp.is_dir():
            shutil.rmtree(temp)
    return name


def stage_generic(root, data, *, allow_new):
    from model_profiles import GENERIC_CAUSAL, generic_model_files, generic_recipe, model_identity

    recipe = generic_recipe(data)
    model = data["model"]
    revision = data["model_revision"]
    if not isinstance(model, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)?", model):
        raise ValueError("Invalid model identifier.")
    if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", revision):
        raise ValueError("A resolved model revision or local model content hash is required.")
    base = Path(data["model_path"]).resolve(strict=True)
    rows, validation = data["rows"], data.get("validation", [])
    vocabulary = json.loads((base / "config.json").read_bytes())["vocab_size"]
    if type(vocabulary) is not int or vocabulary < 2:
        raise ValueError("The model does not declare a usable vocabulary.")
    if (not isinstance(rows, list) or len(rows) != recipe["batch"] * recipe["steps"]
            or not isinstance(validation, list) or len(validation) > 256):
        raise ValueError("Training rows must cover exactly the requested updates, with up to 256 validation rows.")
    for row in (*rows, *validation):
        tokens, labels = row["tokens"], row["labels"]
        if (set(row) != {"tokens", "labels"} or not isinstance(tokens, list) or not isinstance(labels, list)
                or not 2 <= len(tokens) <= recipe["window"] or len(tokens) != len(labels)
                or any(type(t) is not int or not 0 <= t < vocabulary for t in tokens)
                or any(type(y) is not int or y not in (t, -100) for t, y in zip(tokens, labels))
                or not any(y != -100 for y in labels[1:])):
            raise ValueError("Invalid generic causal token or label row.")
    initial = base64.b64decode(data["initial"], validate=True)
    if not 64 <= len(initial) <= 12 * 1024**2 or not re.fullmatch(r"[a-f0-9]{64}", data["frozen_sha256"]):
        raise ValueError("Invalid initial tensors or frozen weight fingerprint.")
    files = generic_model_files(base)
    content = model_identity(files)
    if content != data["model_content_sha256"] or (len(revision) == 64 and revision != content):
        raise ValueError("The selected model files changed after preparation.")
    fingerprint = digest(canonical(rows))
    recipe.update(workload_contract=GENERIC_CAUSAL, model=model, model_revision=revision,
                  model_content_sha256=content, dataset_fingerprint=fingerprint,
                  validation_fingerprint=digest(canonical(validation)), frozen_sha256=data["frozen_sha256"])
    name = "project-" + digest(canonical(recipe) + initial)[:24]
    destination = root / name
    if destination.is_dir():
        return name
    if not allow_new:
        return None
    if sum(length for length, _ in files.values()) > shutil.disk_usage(root.parent).free:
        # Linked weights usually take no extra space. Fail early if a copy would exhaust the job volume.
        if root.parent.stat().st_dev != base.stat().st_dev:
            raise ValueError("The selected model cannot fit on the submission volume.")
    root.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".submission-", dir=root))
    try:
        (temp / "data").mkdir()
        (temp / "model").mkdir()
        for filename in files:
            src, dst = base / filename, temp / "model" / filename
            if filename.endswith(".safetensors"):
                try:
                    os.link(src.resolve(), dst)
                    continue
                except OSError:
                    pass
            shutil.copyfile(src, dst)
        save(temp / "data/host.json", [dict(row, id=f"submitted-{i:06d}") for i, row in enumerate(rows)])
        save(temp / "data/validation.json", [dict(row, id=f"validation-{i:06d}") for i, row in enumerate(validation)])
        save(temp / "source.json", dict(model=model, model_revision=revision, model_content_sha256=content,
                                        dataset="submitted", dataset_fingerprint=fingerprint, rows_used=len(rows)))
        save(temp / "model-files.json", files)
        save(temp / "recipe.json", recipe)
        (temp / "initial.safetensors").write_bytes(initial)
        try:
            temp.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
    finally:
        if temp.is_dir():
            shutil.rmtree(temp)
    return name


def stage_supervised(root, data, *, allow_new):
    import torch_recipe
    from model_profiles import model_identity

    recipe = torch_recipe.recipe(data)
    description = data["description"]
    model = torch_recipe.model_spec(description["model"])
    frozen = description.get("frozen", [])
    arguments = description.get("arguments", {})
    if (not isinstance(frozen, list) or len(frozen) > 2048
            or any(not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.]+", name) for name in frozen)
            or len(set(frozen)) != len(frozen) or not isinstance(arguments, dict) or len(canonical(arguments)) > 8192):
        raise ValueError("Invalid fixed parameter names or model factory arguments.")
    description = dict(model=model, frozen=sorted(frozen), arguments=arguments)
    initial = base64.b64decode(data["initial"], validate=True)
    fixed = base64.b64decode(data["fixed"], validate=True)
    if not 64 <= len(initial) <= torch_recipe.MAX_TENSOR_BYTES or len(fixed) > torch_recipe.MAX_TENSOR_BYTES:
        raise ValueError("The model state exceeds the supervised transport budget.")
    model_files = {"spec.json": canonical(description) + b"\n", "fixed.safetensors": fixed}
    if model["kind"] == "project":
        code = base64.b64decode(data["project"], validate=True)
        if not 0 < len(code) <= 256 * 1024 or digest(code) != model["package"]:
            raise ValueError("Custom project code differs from the named workload identity.")
        model_files["project.py"] = code

    rows, validation = data["rows"], data.get("validation", [])
    if (not isinstance(rows, list) or len(rows) != recipe["rows_used"]
            or not isinstance(validation, list) or len(validation) > 256):
        raise ValueError("The submission requires the planned training rows and at most 256 validation rows.")
    input_width = math.prod(recipe["input_shape"])
    output_width = math.prod(recipe["output_shape"])
    classification = recipe["loss"] == "cross_entropy"
    classes = recipe["class_weights"]
    if classification and (len(recipe["output_shape"]) != 1 or classes and len(classes) != output_width):
        raise ValueError("Classification requires a flat class axis and matching class weights.")

    def finite(values, size):
        return (isinstance(values, list) and len(values) == size
                and all(type(value) in (int, float) and math.isfinite(value) and abs(value) <= 1e20
                        for value in values))

    for row in (*rows, *validation):
        if set(row) != {"x", "y", "weight", "work"} or not finite(row["x"], input_width):
            raise ValueError("A training example does not match the declared input tensor shape.")
        value = row["y"]
        if classification:
            if type(value) is not int or value != recipe["ignore_index"] and not 0 <= value < output_width:
                raise ValueError("A classification target is outside the declared classes.")
        elif not finite(value, output_width) or recipe["loss"] == "bce_with_logits" and any(not 0 <= x <= 1 for x in value):
            raise ValueError("A supervised target does not match the declared output shape.")
        torch_recipe.bounded_float(row["weight"], "example weight", 0, 1e6)
        torch_recipe.bounded_float(row["work"], "work estimate", 0, 1e6)
    for start, end in zip([0, *recipe["batch_ends"][:-1]], recipe["batch_ends"]):
        if torch_recipe.gradient_weight(rows[start:end], recipe) <= 0:
            raise ValueError("Each planned update must have a positive gradient weight.")

    files = {name: (len(blob), digest(blob)) for name, blob in model_files.items()}
    content = model_identity(files)
    fingerprint = digest(canonical(rows))
    recipe.update(workload_contract=torch_recipe.CONTRACT, model="PyTorch/" + model["kind"],
                  model_content_sha256=content, model_revision=content,
                  dataset_fingerprint=fingerprint, validation_fingerprint=digest(canonical(validation)))
    if model["kind"] == "project":
        recipe["custom_project_sha256"] = model["package"]
    name = "project-" + digest(canonical(recipe) + initial)[:24]
    destination = root / name
    if destination.is_dir():
        return name
    if not allow_new:
        return None
    root.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".submission-", dir=root))
    try:
        (temp / "data").mkdir()
        (temp / "model").mkdir()
        for filename, blob in model_files.items():
            (temp / "model" / filename).write_bytes(blob)
        save(temp / "data/host.json", [dict(row, id=f"submitted-{i:06d}") for i, row in enumerate(rows)])
        save(temp / "data/validation.json", [dict(row, id=f"validation-{i:06d}") for i, row in enumerate(validation)])
        save(temp / "source.json", dict(model=recipe["model"], model_revision=content, model_content_sha256=content,
                                        dataset="submitted", dataset_fingerprint=fingerprint, rows_used=len(rows)))
        save(temp / "model-files.json", files)
        save(temp / "recipe.json", recipe)
        (temp / "initial.safetensors").write_bytes(initial)
        try:
            temp.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
    finally:
        if temp.is_dir():
            shutil.rmtree(temp)
    return name


def export(job, project):
    import sqlite3
    import session
    import train
    from contextlib import closing

    manifest = json.loads((job / "manifest.json").read_bytes())
    recipe = manifest["training"]
    with closing(sqlite3.connect(f"file:{job / 'state.sqlite'}?mode=ro", uri=True)) as db:
        state = session.deserialize(db.execute("SELECT blob FROM state WHERE id=1").fetchone()[0])
        counts = dict(db.execute("SELECT worker,count(*) FROM receipts GROUP BY worker"))
    if state["step"] != recipe["max_steps"]:
        raise ValueError("The checkpoint is unfinished.")
    output = job / "adapter"
    if output.exists():
        return
    target = Path(tempfile.mkdtemp(prefix=".adapter-", dir=job))
    try:
        profile = train.workload_profile(recipe)
        model = profile.build(recipe, str(project / "model"))
        profile.restore(model, state["adapter"])
        profile.export_artifact(target, manifest["source"], state["adapter"], model=model)
        if recipe.get("workload_contract") == "torch-supervised-v1":
            shutil.copyfile(project / "model/spec.json", target / "spec.json")
        evaluation = profile.evaluate(model, project)
        save(target / "se315_result.json", dict(job_id=manifest["job"], source=manifest["source"],
             recipe=recipe, completed_updates=state["step"], receipts=counts, submission=manifest["submission"],
             evaluation=evaluation))
        target.rename(output)
    finally:
        if target.is_dir():
            shutil.rmtree(target)


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
