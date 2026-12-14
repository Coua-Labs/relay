"""Verify the versioned causal workload against receipts produced by the frozen release."""
import argparse
import base64
import json
from pathlib import Path
import sqlite3

from adaptive import AdaptiveAuthority
from audit_elastic import replay
from installer.project_job import export
import session
import train
from worker import result


class FixedCompute:
    """Use the measured precision and microbatch of the archived receipt."""

    def __init__(self, profile, metadata):
        self.profile = profile
        self.precision = metadata.get("worker_precision") or "fp32"
        self.microbatch = metadata.get("worker_microbatch") or 1

    def gradients(self, model, rows):
        return self.profile.gradients(model, rows, self.microbatch,
                                      precision=self.precision,
                                      loss_scale=8 if self.precision == "fp16" else 1)

    @staticmethod
    def telemetry():
        return {}


def verify(reference, data, output):
    output.mkdir(parents=True, exist_ok=False)
    job = output / "job"
    archive = output / "no-transfer-fixture"
    archive.write_bytes(b"already running the pinned image")
    frozen = json.loads((reference / "manifest.json").read_bytes())
    recipe = json.loads((data / "recipe.json").read_bytes())
    settings = frozen["training"]
    profile_options = {k: settings[k] for k in ("global_batch", "workers", "lr", "policy", "seed")}
    profile_options["workload_contract"] = "causal-lora-v1"
    session.create(job, data, archive, frozen["image"]["id"], "qwen", settings["precision"],
                   settings["max_steps"], settings["optimizer"], profile_options, recipe)
    authority = AdaptiveAuthority(job)
    profile = authority.profile
    model = profile.build(authority.config, data / "model", "cuda")
    matches = []
    try:
        with sqlite3.connect(f"file:{reference / 'state.sqlite'}?mode=ro", uri=True) as baseline:
            frozen_state = session.deserialize(baseline.execute("SELECT blob FROM state").fetchone()[0])
            for step in range(settings["max_steps"]):
                old_plan = json.loads(baseline.execute("SELECT metadata FROM plans WHERE step=?", (step,)).fetchone()[0])
                new_plan = authority._plan(step)
                for key in ("assignments", "split", "global_examples"):
                    assert old_plan[key] == new_plan[key]
                for role in new_plan["assignments"]:
                    raw, weight, info = baseline.execute(
                        "SELECT blob,count,metadata FROM receipts WHERE step=? AND worker=?", (step, role)).fetchone()
                    info = json.loads(info)
                    assignment = authority.assignment(role)
                    rows = [authority.byid[key] for key in assignment["examples"]]
                    compute = FixedCompute(profile, info)
                    payload = result(model, rows, assignment, compute.microbatch, tuning=compute, profile=profile)
                    payload.update(examples=assignment["examples"], plan_id=assignment["plan_id"])
                    delta = train.compare(profile.decode(raw), profile.decode(base64.b64decode(payload["gradients"])),
                                          atol=2e-6, rtol=1e-3)
                    assert delta["pass"], delta["max_abs"]
                    assert payload["count"] == weight and abs(payload["loss_sum"] - info["loss_sum"]) < 1e-4
                    acknowledgement = authority.submit(role, payload)
                    matches.append(dict(step=step + 1, role=role, examples=len(rows), valid_targets=weight,
                                        work_units=profile.work(rows), precision=compute.precision,
                                        microbatch=compute.microbatch, gradient_max_abs=delta["max_abs"],
                                        compute_seconds=payload["compute_seconds"]))
                assert acknowledgement["step"] == step + 1
                if step + 1 < settings["max_steps"]:
                    authority.db.close()
                    authority = AdaptiveAuthority(job)
                    assert authority.state["step"] == authority.state["version"] == step + 1
                    assert authority.submit(role, payload)["duplicate"]
        final = authority.state
    finally:
        authority.db.close()

    adapter = train.compare(frozen_state["adapter"], final["adapter"], atol=2e-6, rtol=1e-3)
    assert adapter["pass"]
    optimizer_max = 0
    old_indices = dict(zip(frozen_state["adapter"], frozen_state["optimizer"]["param_groups"][0]["params"]))
    new_indices = dict(zip(final["adapter"], final["optimizer"]["param_groups"][0]["params"]))
    for name, index in old_indices.items():
        slots = frozen_state["optimizer"]["state"][index]
        for key, before in slots.items():
            after = final["optimizer"]["state"][new_indices[name]][key]
            train.torch.testing.assert_close(after, before, atol=1e-6, rtol=1e-3)
            optimizer_max = max(optimizer_max, (before - after).abs().max().item())

    export(job, data)
    old = json.loads((reference / "adapter/se315_result.json").read_bytes())
    new = json.loads((job / "adapter/se315_result.json").read_bytes())
    loss_delta = abs(new["evaluation"]["loss"] - old["evaluation"]["loss"])
    assert loss_delta < 1e-4
    old_export = (reference / "adapter/adapter_model.safetensors").read_bytes()
    new_export = (job / "adapter/adapter_model.safetensors").read_bytes()
    assert train.compare(profile.decode(old_export), profile.decode(new_export), 2e-6, 1e-3)["pass"]
    assert json.loads((reference / "adapter/adapter_config.json").read_bytes()) == json.loads(
        (job / "adapter/adapter_config.json").read_bytes())
    proof = dict(model=frozen["source"]["model"], gpu=train.torch.cuda.get_device_name(),
                 updates=matches, checkpoint_adapter_max_abs=adapter["max_abs"],
                 optimizer_max_abs=optimizer_max, export_loss_delta=loss_delta,
                 adapter_export_bitwise=old_export == new_export, replay=replay(job, data))
    (output / "comparison.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("reference", "data", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    verify(args.reference, args.data, args.output)
