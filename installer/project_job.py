"""Stage bounded submissions, and export the checkpoint with the pinned image."""
import base64
import hashlib
import json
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
    rows, batch, steps = data["rows"], data["batch"], data["steps"]
    if (type(batch) is not int or batch not in SUPPORTED_BATCHES or type(steps) is not int or not 1 <= steps <= MAX_ROWS // batch
            or not isinstance(rows, list) or len(rows) != batch * steps
            or not 0 < data["learning_rate"] <= .01 or not re.fullmatch("[0-9a-f]{64}", data["frozen_sha256"])):
        raise ValueError("Invalid submitted recipe.")
    for row in rows:
        tokens, labels = row["tokens"], row["labels"]
        if (set(row) != {"tokens", "labels"} or not isinstance(tokens, list) or not isinstance(labels, list)
                or not 2 <= len(tokens) <= 128 or len(tokens) != len(labels)
                or any(type(t) is not int or not 0 <= t < 151936 for t in tokens)
                or any(type(y) is not int or y not in (t, -100) for t, y in zip(tokens, labels))
                or not any(y != -100 for y in labels[1:])):
            raise ValueError("Invalid submitted token or label row.")
    initial = base64.b64decode(data["initial"], validate=True)
    if not 64 <= len(initial) <= 2 * 1024**2:
        raise ValueError("Invalid initial LoRA tensor size.")
    fingerprint = digest(canonical(rows))
    spec = dict(dataset_fingerprint=fingerprint, frozen_sha256=data["frozen_sha256"],
                learning_rate=data["learning_rate"], batch=batch, steps=steps, model_revision=REVISION)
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
        save(temp / "data/validation.json", [])
        save(temp / "source.json", {"model": MODEL, "model_revision": REVISION, "dataset": "submitted",
                                     "dataset_fingerprint": fingerprint, "rows_used": len(rows)})
        save(temp / "recipe.json", spec)
        (temp / "initial.safetensors").write_bytes(initial)
        temp.rename(destination)
    finally:
        if temp.is_dir():
            shutil.rmtree(temp)
    return name


def export(job, project):
    import sqlite3
    import session
    import train
    from contextlib import closing
    from safetensors.torch import save_file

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
        config = dict(base_model_name_or_path=MODEL, revision=REVISION, peft_type="LORA", task_type="CAUSAL_LM",
                      r=4, lora_alpha=8, lora_dropout=0, target_modules=["q_proj", "v_proj"], bias="none",
                      inference_mode=True)
        save(target / "adapter_config.json", config)
        save_file({key.replace(".default.weight", ".weight"): value
                   for key, value in state["adapter"].items()}, str(target / "adapter_model.safetensors"),
                  metadata={"format": "pt"})
        row = json.loads((project / "data/host.json").read_bytes())[0]
        model = train.build(recipe, str(project / "model"))
        train.put(model, state["adapter"])
        torch = train.torch
        with torch.no_grad():
            tokens = torch.tensor([row["tokens"]])
            loss = model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                         labels=torch.tensor([row["labels"]])).loss.item()
        save(target / "se315_result.json", dict(job_id=manifest["job"], source=manifest["source"],
             recipe=recipe, completed_updates=state["step"], receipts=counts, submission=manifest["submission"],
             evaluation=dict(example=row, loss=loss, description="first submitted training row, FP32 CPU")))
        target.rename(output)
    finally:
        if target.is_dir():
            shutil.rmtree(target)


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
