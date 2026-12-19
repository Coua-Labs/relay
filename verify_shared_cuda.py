"""Exercise the frozen adaptive coordinator with two CUDA replicas on one GPU."""
import argparse
import base64
import json
from pathlib import Path
import time

from adaptive import AdaptiveAuthority
from audit_elastic import replay
import session
import train


def drill(assets, output):
    if not train.torch.cuda.is_available() or train.torch.cuda.device_count() != 1:
        raise RuntimeError("This fallback drill requires one visible CUDA GPU.")
    output.mkdir(parents=True, exist_ok=False)
    job = output / "job"
    # The archived OCI filesystem is already running. Its transfer is outside this drill.
    archive = output / "no-transfer-fixture"
    archive.write_bytes(b"a bundled local compute drill")
    recipe = json.loads((assets / "recipe.json").read_bytes())
    options = dict(workers=["host", "guest"], policy="adaptive", global_batch=recipe["batch"],
                   execution_selection="manual", elastic=True, lr=recipe["learning_rate"])
    session.create(job, assets, archive, "local-shared-cuda-fixture", "qwen", "fp32", 4,
                   options=options, submitted=recipe)
    started = time.monotonic()
    authorities = []
    try:
        a = AdaptiveAuthority(job)
        authorities.append(a)
        cuda = train.torch.cuda
        props = cuda.get_device_properties(0)
        gpu_name = props.name
        identity = str(getattr(props, "uuid", None) or gpu_name)
        role_names = ("host", "guest")
        models = {role: train.build(a.config, assets / "model", "cuda") for role in role_names}
        for role in role_names:
            a.selection.offer(role, dict(uuid=identity, name=gpu_name, ready=True, missing=0))
            a.selection.heartbeat(role, {"phase": "enrolled"})
        a.selection.start({"manual": [], "lease_seconds": 180, "cooldown": 0})

        def compute(role):
            assignment = a.assignment(role)
            model = models[role]
            train.put(model, train.unpack(base64.b64decode(assignment["adapter"])))
            rows = [a.byid[key] for key in assignment["examples"]]
            gradients, count, loss, seconds = train.gradients(model, rows)
            keys = ("job", "step", "version", "assignment", "worker", "adapter_sha256", "examples", "plan_id")
            return dict({key: assignment[key] for key in keys},
                        gradients=base64.b64encode(train.pack(gradients)).decode(), count=count,
                        loss_sum=loss, compute_seconds=seconds, actual_compute_seconds=seconds)

        def commit():
            for role in list(a.workers):
                a.submit(role, compute(role))
            for device in a.selection.devices():
                # Both logical workers remain locally available between supervised operations.
                if device["lifecycle"] not in ("paused", "unavailable"):
                    a.selection.offer(device["role"], dict(uuid=identity, name=gpu_name, ready=True, missing=0))
            a.selection.tick()

        a.selection.allow("guest", True)
        assert a.workers == ["host"]
        commit()
        assert a.state["step"] == 1
        assert set(a.workers) == set(role_names)
        commit()
        assert a.state["step"] == 2
        a.submit("host", compute("host"))
        discarded = compute("guest")
        recovery = time.monotonic()
        a.selection.heartbeat("guest", {"phase": "unavailable"})
        assert a.workers == ["host"] and not a.current_receipts()
        try:
            a.submit("guest", discarded)
        except ValueError:
            pass
        else:
            raise AssertionError("The failed worker's obsolete receipt was accepted.")
        a.selection.offer("guest", dict(uuid=identity, name=gpu_name, ready=True, missing=0))
        a.selection.heartbeat("guest", {"phase": "enrolled"})
        assert a.workers == ["host"]
        commit()
        recovery_seconds = time.monotonic() - recovery
        assert a.state["step"] == 3
        a.db.close()
        a = AdaptiveAuthority(job)
        authorities.append(a)
        assert a.state["step"] == a.state["version"] == 3
        a.selection.offer("guest", dict(uuid=identity, name=gpu_name, ready=True, missing=0))
        a.selection.heartbeat("guest", {"phase": "enrolled"})
        a.selection.tick()
        assert set(a.workers) == set(role_names)
        commit()
        assert a.state["step"] == 4
        receipts = {role: a.db.execute("SELECT COUNT(*) FROM receipts WHERE worker=?", (role,)).fetchone()[0]
                    for role in role_names}
        assert receipts == {"host": 4, "guest": 2}
        abandoned = a.db.execute("SELECT COUNT(*) FROM abandoned_receipts").fetchone()[0]
        assert abandoned == 1
        cuda.synchronize()
        (output / "measured.json").write_text(json.dumps({
            "scope": "two logical CUDA replicas on one physical GPU, Docker Desktop, in-process receipt delivery",
            "gpu": gpu_name, "physical_gpu_count": 1, "accepted": receipts, "abandoned_receipts": abandoned,
            "runtime_seconds": round(time.monotonic() - started, 3),
            "pause_to_recovered_commit_seconds": round(recovery_seconds, 3),
            "peak_reserved_vram_bytes": cuda.max_memory_reserved(),
        }, indent=2) + "\n", encoding="utf-8")
    finally:
        for authority in authorities:
            authority.db.close()
    report = replay(job, assets)
    (output / "replay.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=lambda path: Path(path).resolve())
    p.add_argument("output", type=lambda path: Path(path).resolve())
    args = p.parse_args()
    drill(args.assets, args.output)
