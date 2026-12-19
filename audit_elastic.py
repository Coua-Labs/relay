"""Independent checkpoint replay from exact accepted gradient receipts."""
import argparse
import json
from pathlib import Path
import sqlite3

import scheduling
import session
import train


def replay(job, data):
    config = json.loads((job / "manifest.json").read_bytes())["training"]
    model = train.build(config, data / "model", "cpu")
    supplied = data / "initial.safetensors"
    initial = train.unpack(supplied.read_bytes()) if supplied.is_file() else train.snapshot(model)
    pools = {role: json.loads((data / f"data/{role}.json").read_bytes()) for role in ("host", "guest")}
    with sqlite3.connect((job / "state.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        state = session.deserialize(db.execute("SELECT blob FROM state WHERE id=1").fetchone()[0])
        # AdamW stores its slots by parameter position. Safetensors doesn't preserve that position.
        assert state["adapter"].keys() == initial.keys()
        params = {key: train.torch.nn.Parameter(initial[key].clone()) for key in state["adapter"]}
        optimizer = train.optimizer(params.values(), config)
        commits = db.execute("SELECT step,metadata FROM commits ORDER BY step").fetchall()
        assert [step for step, _ in commits] == list(range(config["max_steps"]))
        assert state["step"] == state["version"] == len(commits)
        tally = 0
        summary = []
        for step, raw in commits:
            meta = json.loads(raw)
            plan = meta["plan"]
            rows = {r["id"]: r for r in scheduling.global_rows(pools, step, config["global_batch"])}
            assert plan["global_examples"] == list(rows)
            version_digest = session.sha(train.pack(params))
            records = db.execute("SELECT worker,blob,count,metadata,key,digest FROM receipts WHERE step=? ORDER BY worker",
                                 (step,)).fetchall()
            assert [r[0] for r in records] == sorted(plan["assignments"])
            covered, gradients, total = [], [], 0
            for role, blob, count, metadata, key, digest in records:
                info = json.loads(metadata)
                examples = plan["assignments"][role]
                assert info["examples"] == examples
                assert info["step"] == info["version"] == step
                assert info["adapter_sha256"] == version_digest
                assert count == train.count([rows[eid] for eid in examples])
                assert json.loads(key)["assignment"] == session.sha(session.canonical([plan["plan_id"], role, examples]))
                assert digest == session.sha(session.canonical({k: v for k,v in info.items() if not k.startswith("_")})+blob)
                tensors = train.unpack(blob)
                assert all(train.torch.isfinite(t).all() for t in tensors.values())
                covered += examples
                gradients.append(tensors)
                total += count
            assert len(covered) == len(set(covered)) == config["global_batch"] and set(covered) == set(rows)
            assert total == meta["valid_targets"]
            for key, value in params.items():
                value.grad = sum(g[key] for g in gradients) / total
            optimizer.step()
            tally += len(records)
            summary.append(dict(update=step+1, generation=plan.get("generation"), split=plan["split"], targets=total))
        assert db.execute("SELECT count(*) FROM receipts").fetchone()[0] == tally
    assert all(train.torch.equal(v, state["adapter"][k]) for k,v in params.items())
    maxima = {}
    bitwise = True
    atol, rtol = (1e-12, 1e-12) if config["precision"] == "fp64" else (1e-5, 1e-4)
    for index, values in optimizer.state_dict()["state"].items():
        for key, tensor in values.items():
            target = state["optimizer"]["state"][index][key]
            bitwise = bitwise and train.torch.equal(tensor, target)
            maxima[key] = max(maxima.get(key, 0), (tensor - target).abs().max().item())
            if key == "step":
                assert train.torch.equal(tensor, target)
            else:
                train.torch.testing.assert_close(tensor, target, atol=atol, rtol=rtol)
    return dict(bitwise_adapter=True, bitwise_optimizer=bitwise, optimizer_max_abs=maxima,
                optimizer_tolerances={"atol": atol, "rtol": rtol}, accepted_receipts=tally, updates=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.job.resolve(), args.data.resolve()), indent=2))
