
"""Feature 7 local protocol and scheduler verification."""
import base64
from contextlib import closing, contextmanager
import json
from pathlib import Path
import random
import secrets
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import execution
import prepare
import scheduling
import session
import train


def benchmark():
    rng = random.Random(315)
    comparisons = 0
    for workers in range(1, 5):
        for batch in range(workers, 16):
            for _ in range(5):
                costs = [(rng.randint(1, 20) / 20, rng.randint(0, 20) / 10) for _ in range(workers)]
                score = lambda split: max(n * m + b for n, (m, b) in zip(split, costs))
                split, result = execution.allocation(batch, costs)
                assert sum(split) == batch and min(split) > 0
                assert abs(result - min(map(score, scheduling.compositions(batch, workers)))) < 1e-9
                comparisons += 1
    profile = {}
    selection_profile = {}
    for batch in (8, 64, 512, 1024, 2048, 8192):
        profile[batch] = {}
        selection_profile[batch] = {}
        spec = dict(batch=batch, steps=8, adapter=1000, gradient=1000, image="fixture",
                    recipe="bench", targets=128, prefetch=True)
        stamp = time.time()
        devices = [dict(role=role, uuid=role, ready=True, missing=0, down=1e6, up=1e6)
                   for role in execution.ROLES]
        history = [dict(uuid=d["uuid"], local=i==0, stamp=stamp, image="fixture", recipe="bench",
                        targets_per_example=128, rate=4000/(i+1), transfer=.1)
                   for i, d in enumerate(devices)]
        for workers in range(1, 9):
            costs = [(i / 100 + .01, i / 10) for i in range(workers)]
            began = time.perf_counter()
            counts, _ = execution.allocation(batch, costs)
            profile[batch][workers] = round((time.perf_counter() - began) * 1000, 3)
            assert sum(counts) == batch
            began = time.perf_counter()
            execution.choose(devices[:workers], history, spec, now=stamp)
            selection_profile[batch][workers] = round((time.perf_counter() - began) * 1000, 3)
    return dict(exhaustive_cases=comparisons, affine_allocation_ms=profile, full_selection_ms=selection_profile)


def api(port, token, path, value=None, expected=200):
    request = Request(f"http://127.0.0.1:{port}" + path,
                      data=None if value is None else json.dumps(value).encode(),
                      headers={"Authorization": "Bearer " + token})
    try:
        with urlopen(request, timeout=3) as response:
            assert response.status == expected, (path, response.status, expected)
            return json.load(response)
    except HTTPError as error:
        assert error.code == expected, (path, error.code, expected)
        return json.load(error)


@contextmanager
def coordinator(job, token):
    with socket.socket() as port:
        port.bind(("127.0.0.1", 0))
        port = port.getsockname()[1]
    with subprocess.Popen([sys.executable, str(Path(session.__file__).resolve()), "serve",
                           "--root", str(job), "--bind", "127.0.0.1", "--port", str(port)],
                          stdout=subprocess.DEVNULL) as process:
        try:
            deadline = time.monotonic() + 30
            while True:
                try:
                    api(port, token, "/status")
                    break
                except URLError:
                    if time.monotonic() > deadline or process.poll() is not None:
                        raise
                    time.sleep(.1)
            yield port
        finally:
            process.terminate()
            process.wait(timeout=10)


def tuning_estimate_regression():
    host = dict(role="host", uuid="h", ready=True, missing=0)
    guest = dict(role="guest", uuid="g", ready=True, missing=16_000, down=8_000, up=8_000)
    spec = dict(adapter=10, gradient=10, batch=8, steps=1, targets=100, image="pin", recipe="tuned")
    records = [dict(uuid=device["uuid"], local=device["role"] == "host", stamp=1,
                    recipe="tuned", image="pin", targets_per_example=100, rate=1000)
               for device in (host, guest)]
    records[1].update(calibration=4, recovery_per_update=.01, microbatch=4, precision="fp32")
    assert execution.choose([host, guest], records, spec, now=1)["selected"] == ["host"]
    assert execution.choose([host, guest], records, dict(spec, steps=60), now=1)["selected"] == ["host", "guest"]
    cold = execution.estimate([host, guest], records, spec)
    warm = execution.estimate([host, guest], records, dict(spec, warm_roles=["host", "guest"]))
    assert cold["startup"] == 6 and warm["startup"] == 0
    return {"cold_seconds": cold["seconds"], "warm_seconds": warm["seconds"]}


def transfer_regression():
    evidence = Path(__file__).parent / "evidence/adaptive/overnight/historical-replay.json"
    sample = json.loads(evidence.read_bytes())[0]["worked_transition"]["measured"]["host"]
    baselines = [dict(sample, worker="host", compute_seconds=sample["actual_compute_seconds"],
                      adapter_download_seconds=x) for x in (.003, .004, sample["adapter_download_seconds"])]
    devices = [dict(uuid="fixture", role="host")]
    timings = execution.measurements([{"workers": [row]} for row in baselines], devices,
                                    dict(image="fixture", recipe="fixture", targets=127), 1)
    assert round(sample["adapter_download_seconds"], 2) == 67.82
    assert timings[0]["transfer"] < .03
    return dict(adapter_request_outlier_seconds=round(sample["adapter_download_seconds"], 2),
                estimated_transfer_seconds=round(timings[0]["transfer"], 6))


def run():
    tuning_estimate_regression()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        assets, job = root / "assets", root / "job"
        prepare.fixture(assets)
        archive = root / "image.tar"
        archive.write_bytes(b"fixture")
        roles = execution.ROLES[:5]
        options = dict(workers=list(roles), policy="adaptive", prefetch=True, execution_selection="auto",
                       global_batch=8, input_bundle=True, allow_input_bundle=True, robust_scheduler=True)
        session.create(job, assets, archive, "fixture-image", "fixture", "fp64", 2, options=options)
        session.write(job / "pairing-host.json", {"host": "Fixture host"})
        keys = json.loads((job / "secrets.json").read_text())
        report = lambda r, **fields: dict(uuid=r, driver="fixture", missing=0, ready=True, **fields)
        host = keys["host"]
        with coordinator(job, host) as port:
            api(port, host, "/assignment", expected=403)
            api(port, host, "/execution/device", report("host-device"))
            revoked = api(port, host, "/pairing/manage", {"action": "generate"})["secret"]
            api(port, host, "/pairing/manage", {"action": "revoke"})
            api(port, revoked, "/pairing/preview", expected=410)
            for role in roles[1:]:
                api(port, keys[role], "/status", expected=401)
                code = api(port, host, "/pairing/manage", {"action": "generate"})["secret"]
                api(port, code, "/pairing/preview")
                proof = code + "." + secrets.token_urlsafe(32)
                grant = api(port, proof, "/pairing/redeem", {})
                assert grant["role"] == role and grant["token"] == keys[role]
                assert api(port, proof, "/pairing/redeem", {}) == grant
                api(port, code + "." + secrets.token_urlsafe(32), "/pairing/redeem", {}, expected=409)
                api(port, keys[role], "/assignment", expected=403)
                report_values = report("host-device" if role == "guest3" else role, down=1_000_000, up=1_000_000)
                if role == "guest4":
                    report_values.update(ready=False)
                api(port, keys[role], "/execution/device", report_values)
            stamp = time.time()
            recipe = "fixture:fp64:1:128:4:True:True"
            targets = sum(train.count(json.loads((assets / f"data/{r}.json").read_text())) for r in ("host", "guest")) / 64
            timing = [dict(uuid=uuid, driver="fixture", local=uuid=="host-device", stamp=stamp,
                           image="fixture-image", recipe=recipe, targets_per_example=targets,
                           rate=rate, transfer=.01) for uuid, rate in
                      (("host-device", targets), ("guest", 8 * targets), ("guest2", targets),
                       ("guest3", targets), ("guest4", targets))]
            view = api(port, host, "/execution/status")
            assert len(view["devices"]) == 5
            config = dict(batch=8, steps=2, adapter=900, gradient=900, image="fixture-image", recipe=recipe,
                          targets=targets, prefetch=True)
            stale = execution.choose(view["devices"], timing, config, now=stamp+execution.MAX_AGE+1)
            assert stale["selected"] == ["host"] and stale["seconds"] is None
            cold = [dict(d, missing=10**9) if d["role"] in ("guest", "guest2") else d for d in view["devices"]]
            assert execution.choose(cold, timing, config, now=stamp)["selected"] == ["host"]
            busy = [dict(d, ready=False) if d["role"] != "host" else d for d in view["devices"]]
            assert execution.choose(busy, timing, config, now=stamp)["selected"] == ["host"]
            plan = api(port, host, "/execution/start", {"history": timing})
            assert plan["selected"] == ["host", "guest"]
            assert plan["split"]["guest"] > plan["split"]["host"]
            assert "physical GPU" in plan["reasons"]["guest3"]
            for role in roles[2:]:
                assert api(port, keys[role], "/execution/status")["phase"] == "standby"
                api(port, keys[role], "/assignment", expected=403)
            assert api(port, host, "/execution/start", {"history": []}) == plan

        all_rows = {r["id"]: r for role in ("host", "guest") for r in
                    json.loads((assets / f"data/{role}.json").read_text())}
        initial = session.Authority(job)
        initial.db.close()
        reference = train.build(initial.config)
        train.put(reference, initial.state["adapter"])
        opt = train.optimizer(train.params(reference).values(), initial.config)
        def update(port, step):
            assignments = {r: api(port, keys[r], "/assignment") for r in plan["selected"]}
            examples = [eid for a in assignments.values() for eid in a["examples"]]
            assert len(examples) == len(set(examples)) == 8
            assert all(a["step"] == a["version"] == step for a in assignments.values())
            assert len({a["adapter_sha256"] for a in assignments.values()}) == 1
            guest = assignments["guest"]
            route = "/input-bundle/" + guest["plan_id"]
            bundle = api(port, keys["guest"], route)
            assert [row["id"] for row in bundle] == guest["examples"]
            assert [session.sha(session.canonical(row)) for row in bundle] == [f["sha256"] for f in guest["inputs"]]
            api(port, keys["guest2"], route, expected=403)
            if step == 0:
                preview = api(port, keys["guest"], "/next")
                assert preview["provisional"] and preview["step"] == 1
                rows = api(port, keys["guest"], "/input-bundle/" + preview["plan_id"])
                assert [row["id"] for row in rows] == preview["examples"]
            for role, assignment in assignments.items():
                model = train.build(initial.config)
                train.put(model, train.unpack(base64.b64decode(assignment["adapter"])))
                grads, count, _, seconds = train.gradients(model, [all_rows[eid] for eid in assignment["examples"]])
                payload = {k: assignment[k] for k in ("job","worker","step","version","assignment","examples","adapter_sha256")}
                payload.update(gradients=base64.b64encode(train.pack(grads)).decode(),
                               count=count, compute_seconds=seconds, actual_compute_seconds=seconds)
                api(port, keys[role], "/result", payload)
            assert api(port, host, "/status")["step"] == step+1
            assert api(port, keys[role], "/result", payload)["duplicate"]
            grads, targets, *_ = train.gradients(reference, [all_rows[eid] for eid in examples])
            for key, param in train.params(reference).items():
                param.grad = grads[key] / targets
            opt.step()

        for step in (0, 1):
            with coordinator(job, host) as port:
                assert api(port, host, "/execution/status")["plan"] == plan
                update(port, step)
        resumed = session.Authority(job)
        assert all(train.torch.allclose(param, resumed.state["adapter"][key], atol=1e-12, rtol=1e-12)
                   for key, param in train.params(reference).items())
        resumed.db.close()
        with closing(sqlite3.connect(job / "state.sqlite")) as db:
            receipts = db.execute("SELECT step,worker FROM receipts ORDER BY step,worker").fetchall()
            assert receipts == [(0, "guest"), (0, "host"), (1, "guest"), (1, "host")]
        return dict(selected=plan["selected"], split=plan["split"], receipts=receipts, plan_recovered=True,
                    stale_cold_and_busy_chose_solo=True, verified_bundles_and_prefetch=True, cpu_reference_atol=1e-12)


def workload_admission():
    devices = [
        dict(role="host", uuid="host", driver="fixture", ready=True, free_mib=8192),
        dict(role="guest", uuid="guest", driver="fixture", ready=True, free_mib=8192,
             missing=0, up=1e8, down=1e8, rtt=.001, required_vram_bytes=1024**3),
    ]
    job = dict(batch=64, steps=50, targets=1, host_only=0, adapter=4000, gradient=4000,
               image="picture", recipe="images", prefetch=True,
               admission=dict(input_bytes_per_example=10000, minimum_worker_bytes=512*1024**2, bundled=True))
    history = [dict(image="picture", recipe="images", driver="fixture", uuid=gpu["uuid"],
                    local=gpu["role"] == "host", stamp=100, targets_per_example=1,
                    rate=1 if gpu["role"] == "host" else 4,
                    startup=.1, transfer=.01, spread=.12) for gpu in devices]
    faster = execution.choose(devices, history, job, now=101)
    assert faster["selected"] == ["host", "guest"]
    devices[1]["free_mib"] = 768
    too_small = execution.choose(devices, history, job, now=101)
    assert too_small["selected"] == ["host"] and "memory" in too_small["reasons"]["guest"]
    devices[1]["free_mib"] = 8192
    devices[1]["missing"] = 200*1024**2
    devices[1]["down"] = 100000
    cold = execution.choose(devices, history, dict(job,steps=2), now=101)
    assert cold["selected"] == ["host"]
    devices[1]["uuid"] = "host"
    shared = execution.choose(devices, history, job, now=101)
    assert shared["selected"] == ["host"] and "physical" in shared["reasons"]["guest"]
    return dict(faster=faster["selected"], insufficient_memory=too_small["selected"],
                cold_short_job=cold["selected"], repeated_physical_device=shared["selected"])


if __name__ == "__main__":
    print(json.dumps(dict(benchmark=benchmark(), fixture=run(), transfer_regression=transfer_regression(),
                          workload_admission=workload_admission()), indent=2))
