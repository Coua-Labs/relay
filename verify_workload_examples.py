"""Run the example matrix and compare two shared-GPU worker replicas to a CPU reference."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys

from installer import gpu_pool, project_job
from installer.examples import oscillator_workload, train_workloads
from verify_baseline_release import await_state


def launch(payload, state, journal):
    environment = dict(os.environ, TRANSFORMERS_VERBOSITY="error", HF_HUB_DISABLE_PROGRESS_BARS="1",
                       SE315_TEST_DELAY_ROLE="host", PILOT_DELAY_PER_TARGET=".06")
    with journal.open("ab") as log:
        return subprocess.Popen([str(payload / "python/python.exe"), "-X", "utf8", str(payload / "gui.py"),
                                 "--serve", "--state-dir", str(state)], env=environment, stdout=log, stderr=log,
                                creationflags=subprocess.CREATE_NO_WINDOW)


def launcher(args):
    import torch
    from verify_generic_causal import check_reload

    sys.path.insert(0, str(Path(__file__).parent / "installer"))
    args.output.mkdir(parents=True, exist_ok=False)
    runtime = json.loads((args.payload / "worker-release.json").read_bytes())["image_id"]
    project = hashlib.sha256(Path(oscillator_workload.__file__).read_bytes()).hexdigest()
    matrix = (("language", args.text), ("vision", args.fashion), ("tabular", args.csv), ("custom", None))
    results = {}
    for kind, data in matrix:
        item = args.output / kind
        state = item / "state"
        state.mkdir(parents=True)
        os.environ["SE315_STATE_DIR"] = str(state)
        if kind == "custom":
            os.environ["SE315_APPROVED_WORKLOADS"] = f"{project}@{runtime}"
        proc = launch(args.payload, state, item / "controller.log")
        try:
            await_state(lambda: (state / "gui-service.json").is_file(), 25)
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            gpu_pool.request("project-profile", {"mode": "solo", "settings": {
                "host_assets": str(args.assets), "cache": str(item / "cache"),
                "port": port, "worker_optimization": "off",
            }})
            job, preprocessing = train_workloads.submit(kind, data, model=args.model_id, model_path=args.language_model)
            if preprocessing:
                (item / "preprocessing.json").write_text(json.dumps(preprocessing, indent=2) + "\n", encoding="utf-8")

            def first():
                status = job.status
                if status["stage"] in ("error", "stopped"):
                    raise RuntimeError(status["message"])
                return status if status.get("completed_updates", 0) else None

            first_update = await_state(first, 240)
            checkpoint = Path(first_update["checkpoint"])
            coordinator = json.loads((checkpoint.parent / "host.json").read_bytes())["container"]
            worker_prefix = f"se315-install-{first_update['job_id'][:8]}-host-"
            running = subprocess.check_output(["docker", "ps", "--format", "{{.Names}}"], text=True).splitlines()
            workers = [worker for worker in running if worker.startswith(worker_prefix)]
            assert len(workers) == 1
            proc.kill()
            proc.wait(10)
            subprocess.run(["docker", "kill", *workers, coordinator], check=True, capture_output=True, timeout=20)
            with closing(sqlite3.connect(checkpoint)) as database:
                assert database.execute("SELECT step FROM commits").fetchall() == [(0,)]
            proc = launch(args.payload, state, item / "controller.log")
            await_state(lambda: json.loads((state / "gui-service.json").read_bytes())["pid"] == proc.pid, 25)
            status = job.wait(360)
            artifact = Path(status["adapter_path"])
            staged = state / "submissions" / job.id
            if kind == "language":
                metrics = {"loss": check_reload(artifact, staged, status["evaluation"])}
            else:
                reloaded = gpu_pool.load_torch_model(artifact, factory=oscillator_workload.build_model if kind == "custom" else None)
                validation = json.loads((staged / "data/validation.json").read_bytes())
                recipe = status["recipe"]
                inputs = torch.tensor([row["x"] for row in validation]).reshape(len(validation), *recipe["input_shape"])
                targets = torch.tensor([row["y"] for row in validation])
                with torch.no_grad():
                    outputs = reloaded(inputs)
                if kind == "vision":
                    metrics = {"accuracy": (outputs.argmax(1) == targets).float().mean().item()}
                else:
                    errors = outputs - targets
                    metrics = dict(mae=errors.abs().mean().item(), rmse=errors.square().mean().sqrt().item())
                    if kind == "tabular":
                        metrics["original_label_rmse"] = metrics["rmse"] * preprocessing["label_scale"]
                stored = status["evaluation"]["metrics"]
                for field in stored.keys() & metrics.keys():
                    assert abs(stored[field] - metrics[field]) < 1e-4
            def report_ready():
                report = gpu_pool.request("report/" + job.id)
                return report if len(report["updates"]) == status["completed_updates"] and report.get("held_out_loss") is not None else None

            report = await_state(report_ready, 20)
            assert len(report["updates"]) == status["completed_updates"]
            assert report["held_out_loss"] is not None
            if kind != "language":
                assert report["held_out_metrics"] == status["evaluation"]["metrics"]
            with closing(sqlite3.connect(checkpoint)) as database:
                commits = [json.loads(line[0]) for line in database.execute("SELECT metadata FROM commits ORDER BY step")]
                examples = [key for record in commits for key in record["plan"]["global_examples"]]
                assert len(examples) == len(set(examples)) == status["source"]["rows_used"]
            results[kind] = dict(updates=len(commits), examples=len(examples), restart_after_update=1,
                                 interrupted_workers=len(workers), independent_metrics=metrics,
                                 artifact=str(artifact), submission=str(staged), checkpoint=str(checkpoint))
            print(json.dumps({kind: results[kind]}), flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(10)
            os.environ.pop("SE315_APPROVED_WORKLOADS", None)
    (args.output / "launcher.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def compare(args):
    import base64
    import torch
    import session
    import train
    from adaptive import AdaptiveAuthority
    from worker import result

    args.output.mkdir(parents=True, exist_ok=False)
    archived = json.loads((args.reference / "manifest.json").read_bytes())
    original = archived["training"]
    submission = json.loads((args.inputs / "recipe.json").read_bytes())
    image = archived["image"]["id"]
    if original.get("custom_project_sha256"):
        os.environ["SE315_APPROVED_WORKLOADS"] = f"{original['custom_project_sha256']}@{image}"
    settings = dict(original, workers=["host", "guest"], policy="equal", prefetch=False)
    archive = args.output / "test-archive"
    archive.write_bytes(b"installed test runtime")
    job = args.output / "job"
    session.create(job, args.inputs, archive, image, original["workload"], original["precision"], original["max_steps"],
                   optimizer_name=original["optimizer"], options=settings, submitted=submission)
    authority = AdaptiveAuthority(job)
    profile = authority.profile
    reference = profile.build(authority.config, args.inputs / "model", "cpu")
    profile.restore(reference, authority.state["adapter"])
    parameters = profile.parameters(reference)
    optimizer = profile.optimizer(parameters.values(), authority.config)
    scheduler = profile.scheduler(optimizer, authority.config)
    workers = {role: profile.build(authority.config, args.inputs / "model", "cuda") for role in settings["workers"]}
    max_gradient = 0.0
    max_parameter = 0.0
    accounting = []
    recovered_pending = False
    worker_retry = False
    try:
        for step in range(settings["max_steps"]):
            plan = authority._plan(step)
            rows = [authority.byid[key] for key in plan["global_examples"]]
            expected = profile.gradients(reference, rows, settings["microbatch"])
            averaged = profile.reduce([expected])
            received = []
            for role in settings["workers"]:
                if role not in plan["assignments"]:
                    continue
                assignment = authority.assignment(role)
                fragment = [authority.byid[key] for key in assignment["examples"]]
                payload = result(workers[role], fragment, assignment, settings["microbatch"], profile=profile)
                if step == 0 and role == "guest":
                    # Discard an unsubmitted result and rebuild the replica from the immutable assignment.
                    workers[role] = profile.build(authority.config, args.inputs / "model", "cuda")
                    retry = result(workers[role], fragment, assignment, settings["microbatch"], profile=profile)
                    assert retry["gradients"] == payload["gradients"] and retry["count"] == payload["count"]
                    payload = retry
                    worker_retry = True
                payload = dict(payload, examples=assignment["examples"])
                received.append((profile.decode(base64.b64decode(payload["gradients"])), payload["count"]))
                authority.submit(role, payload)
                if step == 0 and role == "host" and "guest" in plan["assignments"]:
                    authority.db.close()
                    authority = AdaptiveAuthority(job)
                    assert authority.state["step"] == 0 and authority.status()["pending"] == ["host"]
                    recovered_pending = True
            reduced = profile.reduce(received)
            delta = train.compare(averaged, reduced, atol=1e-4, rtol=.01)
            assert delta["pass"], (step, delta["max_abs"], delta["max_relative_l2"])
            max_gradient = max(max_gradient, delta["max_abs"])
            for key, parameter in parameters.items():
                parameter.grad = averaged[key]
            profile.before_optimizer(parameters.values())
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            tensors = profile.snapshot(reference)
            learned = train.compare(tensors, authority.state["adapter"], atol=4e-4, rtol=.02)
            assert learned["pass"], (step, learned["max_abs"], learned["max_relative_l2"])
            max_parameter = max(max_parameter, learned["max_abs"])
            assert abs(sum(weight for _, weight in received) - expected[1]) < 1e-4
            accounting.append(dict(update=step + 1, examples=len(rows), gradient_weight=expected[1], split=plan["split"]))
        assert authority.state["step"] == settings["max_steps"]
    finally:
        authority.db.close()
    project_job.export(job, args.inputs)
    record = dict(gpu=torch.cuda.get_device_name(), physical_gpus=torch.cuda.device_count(),
                  workers="two CUDA replicas on one visible physical GPU", reference="single CPU",
                  reopened_with_pending_receipt=recovered_pending, simulated_worker_loss_before_receipt=worker_retry,
                  max_gradient_difference=max_gradient, max_parameter_difference=max_parameter, updates=accounting)
    (args.output / "comparison.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    client = sub.add_parser("launcher")
    for name in ("payload", "assets", "text", "fashion", "csv", "language-model", "output"):
        client.add_argument("--" + name, required=True, type=lambda path: Path(path).resolve())
    client.add_argument("--model-id", default="hf-internal-testing/tiny-random-gpt2")
    direct = sub.add_parser("compare")
    for name in ("reference", "inputs", "output"):
        direct.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    launcher(args) if args.mode == "launcher" else compare(args)
