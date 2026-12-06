import argparse
import json
from pathlib import Path
from contextlib import closing
import sqlite3

import session
import train

parser = argparse.ArgumentParser()
parser.add_argument("reference")
parser.add_argument("candidate")
opts = parser.parse_args()
roots = [Path("/large/jobs") / ("p3-" + name) for name in (opts.reference, opts.candidate)]

def inspect(root):
    manifest = json.loads((root / "manifest.json").read_text())
    database = (root / "state.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(database, uri=True)) as db:
        final = session.deserialize(db.execute("SELECT blob FROM state WHERE id=1").fetchone()[0])
        step_one = db.execute("SELECT blob,count,metadata FROM receipts WHERE step=0 ORDER BY worker").fetchall()
    grads = train.aggregate([(train.unpack(blob), count) for blob, count, _ in step_one])
    initial_digest, = {json.loads(metadata)["adapter_sha256"] for _, _, metadata in step_one}
    assert final["step"] == final["version"] == manifest["training"]["max_steps"]
    return manifest, final["adapter"], grads, initial_digest

ref, candidate = map(inspect, roots)
assert ref[3] == candidate[3], "Initial adapters differ"
assert ref[0]["image"] == candidate[0]["image"] and ref[0]["source"] == candidate[0]["source"]
config = ref[0]["training"]
locations = json.loads((roots[0] / "locations.json").read_text())
initial = train.snapshot(train.build(config, str(Path(locations["artifacts"]) / "model")))
assert session.sha(train.pack(initial)) == ref[3]
def first_delta(gradients):
    parameters = {key: train.torch.nn.Parameter(value.clone()) for key, value in initial.items()}
    optimizer = train.optimizer(parameters.values(), config)
    for key, value in parameters.items():
        value.grad = gradients[key]
    optimizer.step()
    return {key: value.detach() - initial[key] for key, value in parameters.items()}

atol, rtol = 1e-5, 1e-4
compare = lambda a, b: train.compare(a, b, atol, rtol)
delta = lambda state: {key: tensor - initial[key] for key, tensor in state.items()}
checks = {
    "first_gradient": compare(ref[2], candidate[2]),
    "first_adapter_delta": compare(first_delta(ref[2]), first_delta(candidate[2])),
    "final_adapter": compare(ref[1], candidate[1]),
    "final_adapter_delta": compare(delta(ref[1]), delta(candidate[1])),
}
passed = all(check["pass"] for check in checks.values())
print(json.dumps({"pass": passed, "reference": opts.reference, "candidate": opts.candidate,
                  "tolerances": {"atol": atol, "rtol": rtol}, "checks": checks}, indent=2))
raise SystemExit(0 if passed else 1)
