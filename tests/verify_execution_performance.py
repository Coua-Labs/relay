"""Measure mixed-precision quality and paired local tuning runs on one CUDA device."""
import argparse
import base64
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
import time

import torch
from torch import nn
from torch.utils.data import TensorDataset

from adaptive import AdaptiveAuthority
from installer import project_job
import pytorch_client
import session
import train
from worker import result
from worker_tuning import Tuning, gradient_error


def timed_worker(model, rows, settings, cache, profile, requested):
    return Tuning(model, rows, dict(settings, worker_optimization=requested), cache, workload=profile)


def precision(inputs, reference, output):
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((reference / "manifest.json").read_bytes())
    settings = dict(manifest["training"])
    if settings.get("custom_project_sha256"):
        os.environ["SE315_APPROVED_WORKLOADS"] = settings["custom_project_sha256"] + "@" + manifest["image"]["id"]
    profile = train.workload_profile(settings)
    pools = profile.prepare_pools(inputs)
    rows = profile.global_batch(pools, 0, settings["global_batch"])
    rows = rows[:min(len(rows), 8)]
    initial = profile.decode((inputs / "initial.safetensors").read_bytes())
    model = profile.build(settings, inputs / "model", "cuda")
    profile.restore(model, initial)
    cpu = profile.build(settings, inputs / "model", "cpu")
    report = []
    fp32_gradient = None
    fp32_quality = None
    for mode in ("fp32", "bf16", "fp16"):
        profile.restore(model, initial)
        configured = dict(settings, active_microbatch=min(4, len(rows)), active_microbatch_limit=min(4, len(rows)))
        tuning = timed_worker(model, rows, configured, output, profile, mode)
        gradient, weight, loss, elapsed = tuning.gradients(model, rows)
        assert weight == profile.gradient_weight(rows) and math.isfinite(loss)
        profile.restore(cpu, initial)
        params = profile.parameters(cpu)
        optimizer = profile.optimizer(params.values(), settings)
        reduced = profile.reduce([(gradient, weight)])
        for name, value in params.items():
            value.grad = reduced[name]
        profile.before_optimizer(params.values())
        optimizer.step()
        evaluation = profile.evaluate(cpu, inputs)
        if mode == "fp32":
            fp32_gradient = gradient
            fp32_quality = evaluation["loss"]
        relative = gradient_error(fp32_gradient, gradient)
        difference = abs(evaluation["loss"] - fp32_quality)
        assert relative <= .12
        assert difference <= .04 + .02 * abs(fp32_quality)
        report.append(dict(requested=mode, effective=tuning.precision, fallback=tuning.fallback,
                           gradient_relative_error=relative, evaluated_loss=evaluation["loss"],
                           held_out_metrics=evaluation.get("metrics"), fp32_loss_difference=difference,
                           microbatch=tuning.batch, calibration_seconds=tuning.seconds, compute_seconds=elapsed,
                           peak_reserved_bytes=torch.cuda.max_memory_reserved()))
    (output / "precision.json").write_text(json.dumps(dict(model=manifest["source"]["model"], runs=report), indent=2) + "\n")


def benchmark_case(staged, temp, length, label, precision_mode, cache, *, workers=("host",), split=None):
    recipe = json.loads((staged / "recipe.json").read_bytes())
    validation = json.loads((staged / "data/validation.json").read_bytes())
    short = dict(recipe, steps=length, batch_ends=recipe["batch_ends"][:length], rows_used=recipe["batch_ends"][length-1])
    settings = dict(short, workload_contract="torch-supervised-v1",
                    workers=list(workers), policy="equal", partial_batches=True,
                    global_batch=short["batch"], max_steps=length, lr=short["learning_rate"],
                    runtime_image="local-performance-fixture")
    if split:
        settings["fixed_split"] = split
    folder = temp / label
    folder.mkdir()
    data = folder / "input"
    data.mkdir()
    (data / "data").mkdir()
    original = json.loads((staged / "data/host.json").read_bytes())
    for name, value in (("host", original[:short["rows_used"]]), ("validation", validation)):
        (data / f"data/{name}.json").write_bytes(session.canonical(value))
    (data / "model").symlink_to(staged / "model", target_is_directory=True)
    # Benchmark staging starts before the authority, like an already submitted product job.
    (data / "initial.safetensors").write_bytes((staged / "initial.safetensors").read_bytes())
    (data / "source.json").write_bytes((staged / "source.json").read_bytes())
    archive = folder / "unused-image"
    archive.write_bytes(b"running pinned runtime")
    began = time.perf_counter()
    job = folder / "job"
    session.create(job, data, archive, "local-performance-fixture", "pytorch-supervised", "fp32", length,
                   options=settings, submitted=short)
    authority = AdaptiveAuthority(job)
    profile = authority.profile
    models = {role: profile.build(authority.config, data / "model", "cuda") for role in workers}
    first = authority.assignment("host")
    profile.restore(models["host"], profile.decode(base64.b64decode(first["adapter"])))
    torch.cuda.synchronize()
    ready = time.perf_counter()
    tuning = None
    if precision_mode != "off":
        rows = [authority.byid[key] for key in first["examples"]]
        tuned = dict(authority.config, active_microbatch=4, active_microbatch_limit=16)
        tuning = timed_worker(models["host"], rows, tuned, cache, profile, precision_mode)
    calibrated = time.perf_counter()
    work = raw_bytes = base64_bytes = 0
    final_loss = None
    torch.cuda.reset_peak_memory_stats()
    try:
        for step in range(length):
            loss_sum = count = 0.
            for role in workers:
                assignment = authority.assignment(role)
                if assignment.get("waiting"):
                    continue
                current = [authority.byid[key] for key in assignment["examples"]]
                payload = result(models[role], current, assignment, 4, tuning=tuning, profile=profile)
                reply = authority.submit(role, dict(payload, examples=assignment["examples"]))
                work += len(current)
                base64_bytes += len(payload["gradients"]) + len(assignment["adapter"])
                raw_bytes += len(base64.b64decode(payload["gradients"])) + len(base64.b64decode(assignment["adapter"]))
                loss_sum += payload["loss_sum"]
                count += payload["count"]
            assert reply["step"] == step + 1
            final_loss = loss_sum / count
        torch.cuda.synchronize()
        computed = time.perf_counter()
        peak = torch.cuda.max_memory_reserved()
        evaluator = profile.build(authority.config, data / "model", "cpu")
        profile.restore(evaluator, authority.state["adapter"])
        evaluation = profile.evaluate(evaluator, data)
        ended = time.perf_counter()
    finally:
        authority.db.close()
        models.clear()
        gc.collect()
        torch.cuda.empty_cache()
    return dict(updates=length, examples=work, workers=list(workers), fixed_split=split, seconds=ended-began, compute_and_commit_seconds=computed-calibrated,
                startup_seconds=ready-began, calibration_seconds=calibrated-ready, evaluation_seconds=ended-computed,
                throughput=work/(ended-began), final_training_loss=final_loss, evaluation=evaluation,
                peak_reserved_bytes=peak, gpu_seconds=computed-ready, raw_tensor_bytes=raw_bytes, base64_tensor_bytes=base64_bytes,
                precision=tuning.precision if tuning else "fp32", microbatch=tuning.batch if tuning else 4,
                calibration_cache_hit=tuning.reused if tuning else False)


def fallback_checks():
    from types import SimpleNamespace

    observed = []

    def overflowing(model, rows, batch, *, precision="fp32", loss_scale=1):
        observed.append((precision, loss_scale))
        gradient = 1. if precision == "fp32" else float("inf")
        return {"weight": torch.tensor([gradient])}, 1, 1., .01

    runner = Tuning.__new__(Tuning)
    runner.workload = SimpleNamespace(gradients=overflowing)
    runner.precision = "fp16"
    assert torch.isfinite(runner.compute(None, [{}], 1)[0]["weight"]).all() and runner.precision == "fp32"
    assert observed == [("fp16", 1024), ("fp16", 128), ("fp16", 16), ("fp16", 1), ("fp32", 1)]

    def memory_limited(model, rows, batch):
        if batch > 1:
            raise torch.cuda.OutOfMemoryError("simulated CUDA allocation failure")
        return {"weight": torch.tensor([1.])}, 1, 1., .01

    runner.compute = memory_limited
    runner.batch = 8
    runner.profile = None
    runner.reset_memory = lambda: observed.append("cleared")
    runner.gradients(None, [{}])
    assert runner.batch == 1 and observed[-1] == "cleared"
    return {"nonfinite_fp16_falls_back_to_fp32": True, "simulated_oom_retries_at_microbatch_one": True}


def local(output):
    output.mkdir(parents=True, exist_ok=False)
    records = []
    with tempfile.TemporaryDirectory(prefix="se315-perf-") as root:
        temp = Path(root)
        for width in (24, 384):
            torch.manual_seed(315)
            model = nn.Sequential(nn.Linear(64, width), nn.ReLU(), nn.Linear(width, width),
                                  nn.ReLU(), nn.Linear(width, 1))
            examples = torch.randn(1616, 64)
            labels = examples[:, :4].sum(dim=1, keepdim=True) * .2
            dataset = TensorDataset(examples[:-16], labels[:-16])
            held_out = TensorDataset(examples[-16:], labels[-16:])
            payload = pytorch_client.prepare(model, dataset, batch_size=16, validation_dataset=held_out,
                                            optimizer="adamw", loss_fn="mse", shuffle=False, learning_rate=.001)
            jobs = temp / "submissions"
            staged = jobs / project_job.stage(jobs, payload)
            # Prime this process with a balanced excluded trial of each mode.
            for mode in ("off", "auto"):
                warmup = temp / f"warm-{width}-{mode}"
                warmup.mkdir()
                benchmark_case(staged, temp, 2, f"prime-{width}-{mode}", mode, warmup)
            for length in (10, 50, 100):
                pairs = []
                existing = temp / f"warm-profile-{width}-{length}"
                existing.mkdir()
                for cache_status in ("cold", "cached"):
                    for trial in range(3):
                        cache = existing if cache_status == "cached" else temp / f"cold-{width}-{length}-{trial}"
                        cache.mkdir(exist_ok=True)
                        normal, tuned = {}, {}
                        for mode in (("off", "auto") if trial % 2 == 0 else ("auto", "off")):
                            case = f"{width}-{length}-{cache_status}-{trial}-{mode}"
                            item = benchmark_case(staged, temp, length, case, mode, cache)
                            (normal if mode == "off" else tuned).update(item)
                        if cache_status == "cold" and trial == 0:
                            for file in cache.glob("*.json"):
                                (existing / file.name).write_bytes(file.read_bytes())
                        assert tuned["calibration_cache_hit"] == (cache_status == "cached")
                        quality = abs(normal["evaluation"]["loss"] - tuned["evaluation"]["loss"])
                        assert quality <= .05
                        pairs.append(dict(pair=trial + 1, cache=cache_status, fp32=normal, tuned=tuned,
                                          held_out_loss_difference=quality, speed_ratio=normal["seconds"]/tuned["seconds"]))
                        print(json.dumps({"width":width,"updates":length,**pairs[-1]}),flush=True)
                records.append(dict(width=width, updates=length, trainable_parameters=sum(p.numel() for p in model.parameters()),
                                    starting_state_sha256=hashlib.sha256((staged/"initial.safetensors").read_bytes()).hexdigest(),
                                    pairs=pairs, median_speed_ratio={
                                        case: statistics.median(item["speed_ratio"] for item in pairs if item["cache"] == case)
                                        for case in ("cold", "cached")}))
                (output / "local-pairs.json").write_text(json.dumps(records, indent=2) + "\n")
            if width == 24:
                from execution import choose

                device = torch.cuda.get_device_properties(0)
                identity = str(getattr(device, "uuid", device.name))
                devices = [dict(role=role, uuid=identity, ready=True) for role in ("host", "guest")]
                auto = choose(devices, [], dict(batch=16, recipe="shared-device-topology", image="pinned-worker",
                                               targets=1, host_only=0), now=0)
                assert auto["selected"] == ["host"]
                sample = {
                    "local": benchmark_case(staged, temp, 10, "topology-local", "off", temp),
                    "equal": benchmark_case(staged, temp, 10, "topology-equal", "off", temp,
                                            workers=("host", "guest")),
                    "fixed": benchmark_case(staged, temp, 10, "topology-fixed", "off", temp,
                                            workers=("host", "guest"), split={"host":12,"guest":4}),
                    "automatic": benchmark_case(staged, temp, 10, "topology-auto", "off", temp,
                                                workers=tuple(auto["selected"])),
                }
                (output/"topology.json").write_text(json.dumps({"runs":sample,"automatic_selection":auto,
                    "scope":"one physical GPU; two logical replicas compute sequentially in equal and fixed"}, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest="mode", required=True)
    runner = modes.add_parser("precision")
    for field in ("inputs", "reference", "output"):
        runner.add_argument("--" + field, required=True,type=Path)
    runner = modes.add_parser("local")
    runner.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    precision(args.inputs,args.reference,args.output) if args.mode=="precision" else local(args.output)
