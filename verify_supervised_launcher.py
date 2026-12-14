"""Run trusted and owner-approved supervised projects through the installed controller."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sqlite3

import torch
from torch import nn
from torch.utils.data import TensorDataset

from installer import gpu_pool
from verify_baseline_release import await_state
from verify_generic_causal import service


PROJECT = """import torch
from torch import nn

def build_model(arguments):
    return nn.Linear(arguments["width"], 1)

def forward(model, inputs):
    return model(inputs * 2)

def loss(outputs, labels, config):
    return (outputs - labels).square().reshape(len(labels), -1).mean(dim=1)

def evaluate(model, rows, config):
    return {"evaluated_rows": len(rows)}
"""


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.output / "custom_model.py"
    source.write_text(PROJECT, encoding="utf-8")
    runtime = json.loads((args.payload / "worker-release.json").read_bytes())["image_id"]
    package = hashlib.sha256(source.read_bytes()).hexdigest()
    approved = package + "@" + runtime
    torch.manual_seed(41)
    samples = torch.rand(7, 4)
    labels = torch.tensor([0, 1, 0, -100, 1, 0, 1])
    trials = [
        ("trusted", nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 2)),
         TensorDataset(samples, labels), dict(loss_fn=nn.CrossEntropyLoss(), optimizer="adamw", work_unit="examples")),
        ("custom", nn.Linear(4, 1), TensorDataset(samples, samples.sum(dim=1, keepdim=True)),
         dict(loss_fn="mse", optimizer="sgd", project_file=source, factory_arguments={"width": 4},
              work_unit="weighted work units")),
    ]
    records = []
    for name, model, dataset, options in trials:
        trial = args.output / name
        state = trial / "state"
        state.mkdir(parents=True)
        os.environ["SE315_STATE_DIR"] = str(state)
        if name == "custom":
            assert "SE315_APPROVED_WORKLOADS" not in os.environ
            # The test owner explicitly approves this exact code fixture and exact installed image.
            os.environ["SE315_APPROVED_WORKLOADS"] = approved
        proc = service(args.payload, state, trial / "controller.log")
        try:
            await_state(lambda: (state / "gui-service.json").is_file(), 25)
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            gpu_pool.request("project-profile", {"mode": "solo", "settings": {
                "host_assets": str(args.assets), "cache": str(trial / "cache"), "port": port,
                "worker_optimization": "auto",
            }})
            handle = gpu_pool.train(model, dataset, batch_size=3, microbatch=2, shuffle=False,
                                    epochs=1, learning_rate=.01, checkpoint_interval=1,
                                    validation_dataset=dataset, evaluation_interval=1, **options)
            result = handle.wait(240)
            assert result["completed_updates"] == 3
            with sqlite3.connect(result["checkpoint"]) as database:
                commits = [json.loads(line[0]) for line in database.execute("SELECT metadata FROM commits ORDER BY step")]
                coverage = [len(commit["plan"]["global_examples"]) for commit in commits]
                assert coverage == [3, 3, 1]
                assert database.execute("SELECT step FROM checkpoint_history ORDER BY step").fetchall() == [(1,), (2,), (3,)]
                assert all("evaluation" in commit for commit in commits)
            factory = (lambda arguments: nn.Linear(arguments["width"], 1)) if name == "custom" else None
            reloaded = gpu_pool.load_torch_model(result["adapter_path"], factory=factory)
            with torch.no_grad():
                output = reloaded(samples * 2 if name == "custom" else samples)
            if name == "custom":
                expected = (output - dataset.tensors[1]).square().mean().item()
                assert result["evaluation"]["metrics"]["evaluated_rows"] == len(samples)
            else:
                expected = nn.functional.cross_entropy(output, labels, ignore_index=-100).item()
            assert abs(expected - result["evaluation"]["loss"]) < 1e-4
            report = gpu_pool.request("report/" + handle.id)
            assert len(report["updates"]) == 3 and report["updates"][-1]["work_units"] == 1
            record = dict(workload=name, model_state_reloaded=True, evaluation=expected, updates=coverage,
                          gradient_weights=[commit["gradient_weight"] for commit in commits],
                          effective_precisions=[entry["workers"][0].get("worker_precision") for entry in commits],
                          custom_approval=package if name == "custom" else None)
            records.append(record)
            print(json.dumps(record), flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(10)
            os.environ.pop("SE315_APPROVED_WORKLOADS", None)
    (args.output / "supervised.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("payload", "assets", "output"):
        cli.add_argument("--" + name, required=True, type=lambda path: Path(path).resolve())
    run(cli.parse_args())
