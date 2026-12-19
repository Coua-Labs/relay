
"""Run two logical worker partitions against the real coordinator on CPU."""
import argparse
import base64
import json
from pathlib import Path
import tempfile

from adaptive import AdaptiveAuthority
import scheduling
import session
import train


def verify(assets, submitted):
    with tempfile.TemporaryDirectory(prefix="se315-model-partition-") as temporary:
        run_dir = Path(temporary)
        image = run_dir / "fixture-image"
        image.write_bytes(b"partition test")
        job = run_dir / "job"
        steps = submitted["steps"]
        session.create(job, assets, image, "fixture-image", "qwen", "fp32", steps, options=dict(
            workers=["host", "guest"], policy="adaptive", execution_selection="manual", global_batch=submitted["batch"],
            lr=submitted["learning_rate"], seed=submitted.get("seed", 315), elastic=True), submitted=submitted)
        authority = AdaptiveAuthority(job)
        try:
            for role in ("host", "guest"):
                authority.selection.offer(role, dict(uuid=role, ready=True, missing=0))
                authority.selection.heartbeat(role, {"phase": "enrolled"})
            authority.selection.start(dict(manual=["guest"], cooldown=0, lease_seconds=180))
            workers = {role: train.build(authority.config, assets / "model") for role in ("host", "guest")}
            reference = train.build(authority.config, assets / "model")
            initial = authority.state["adapter"]
            train.put(reference, initial)
            params = train.params(reference)
            optimizer = train.optimizer((params[key] for key in initial), authority.config)
            for step in range(steps):
                for role, model in workers.items():
                    assigned = authority.assignment(role)
                    train.put(model, train.unpack(base64.b64decode(assigned["adapter"])))
                    rows = [authority.byid[key] for key in assigned["examples"]]
                    grads, count, loss, seconds = train.gradients(model, rows)
                    fields = ("job", "step", "version", "assignment", "worker", "adapter_sha256", "examples", "plan_id")
                    receipt = {key: assigned[key] for key in fields}
                    receipt.update(gradients=base64.b64encode(train.pack(grads)).decode(), count=count,
                                   loss_sum=loss, compute_seconds=seconds, actual_compute_seconds=seconds)
                    authority.submit(role, receipt)
                rows = scheduling.global_rows(authority.rows, step, submitted["batch"])
                grads, count, _, _ = train.gradients(reference, rows)
                commit = json.loads(authority.db.execute("SELECT metadata FROM commits WHERE step=?", (step,)).fetchone()[0])
                assert commit["valid_targets"] == count
                assert commit["plan"]["global_examples"] == [row["id"] for row in rows]
                for key, param in train.params(reference).items():
                    param.grad = grads[key] / count
                optimizer.step()
            authority.db.close()
            authority = AdaptiveAuthority(job)
            assert authority.state["version"] == steps
            for key, param in train.params(reference).items():
                train.torch.testing.assert_close(param, authority.state["adapter"][key], atol=2e-6, rtol=1e-3)
            optimizer_state = optimizer.state_dict()["state"]
            for slot, values in authority.state["optimizer"]["state"].items():
                for key, tensor in values.items():
                    train.torch.testing.assert_close(tensor, optimizer_state[slot][key], atol=1e-6, rtol=1e-3)
            print(json.dumps({"updates": steps, "logical_workers": 2, "reference": "full-batch CPU",
                              "receipts": authority.db.execute("SELECT COUNT(*) FROM receipts").fetchone()[0]}))
        finally:
            authority.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("assets", type=Path)
    args = parser.parse_args()
    verify(args.assets, json.loads((args.assets / "recipe.json").read_bytes()))
