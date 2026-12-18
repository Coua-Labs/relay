"""Replay the historical Qwen inputs through loopback HTTP on one shared CUDA device."""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time

from adaptive import AdaptiveAuthority
from benchmark import evaluate
import session
import train
import worker


def port():
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        return server.getsockname()[1]


def run(name, assets, batch, steps, warm, bundled, slowdown, interrupt, output):
    with tempfile.TemporaryDirectory(prefix="se315-historical-") as directory:
        root = Path(directory)
        job = root / "job"
        options = dict(policy="adaptive" if slowdown else "equal", global_batch=batch, workers=["host", "guest"],
                       microbatch=4, prefetch=bundled, input_bundle=bundled, allow_input_bundle=bundled,
                       bundle_subset=bundled, robust_scheduler=slowdown, release_smoke=True)
        session.create(job, assets, Path(__file__), "local-historical-pinned-image", "qwen", "fp32", steps,
                       options=options)
        authority = AdaptiveAuthority(job)
        withheld = None
        stopped_unix = None
        prepared = {}
        for role in options["workers"]:
            cache = root / role
            cache.mkdir()
            (cache / "model").symlink_to(assets / "model", target_is_directory=True)
            shutil.copyfile(assets / "source.json", cache / "source.json")
            if warm:
                if steps != 1:
                    raise ValueError("The warm replay uses one pre-staged global update.")
                ids = authority._plan(0)["assignments"][role]
                (cache / "examples").mkdir()
                for key in ids:
                    obj = authority.files[key]
                    (cache / obj["path"]).write_bytes(session.canonical(authority.byid[key]))
            prepared[role] = cache
        authority.db.close()
        address = f"http://127.0.0.1:{port()}"
        tokens = json.loads((job / "secrets.json").read_bytes())
        channels, processes = {}, {}
        with (root / "coordinator.log").open("w", buffering=1) as log:
            server = subprocess.Popen([sys.executable, "session.py", "serve", "--root", str(job),
                                       "--bind", "127.0.0.1", "--port", address.rsplit(":",1)[1]], stdout=log, stderr=log)
            try:
                deadline = time.monotonic() + 60
                while True:
                    try:
                        worker.request(address, "/status", tokens["host"])
                        break
                    except Exception:
                        if time.monotonic() >= deadline or server.poll() is not None:
                            raise RuntimeError((root / "coordinator.log").read_text())
                        time.sleep(.1)

                if name == "wire":
                    from adaptive_worker import Inputs
                    from statistics import median
                    assignment = worker.request(address, "/assignment", tokens["guest"])[0]
                    inspected = []
                    for pair in range(3):
                        observations = {}
                        for bundled_mode in ((False, True) if pair % 2 == 0 else (True, False)):
                            mode = "bundle" if bundled_mode else "individual"
                            cache = root / f"wire-{pair}-{mode}"
                            loader = Inputs(address, tokens["guest"], cache, bundle=bundled_mode, subset=True)
                            started = time.perf_counter()
                            rows = loader.prepare(assignment)
                            duration = time.perf_counter() - started
                            assert [row["id"] for row in rows] == assignment["examples"]
                            observations[mode] = dict(loader.last_delivery, seconds=duration)
                            loader.prepare(assignment)
                            assert loader.last_delivery["requests"] == 0
                        inspected.append(observations)
                    record = dict(scope="loopback HTTP, same 1024 assigned Qwen examples, no injected delay",
                                  pairs=inspected, median_seconds={mode: median(pair[mode]["seconds"] for pair in inspected)
                                                                   for mode in ("individual", "bundle")})
                    (output / "wire.json").write_text(json.dumps(record, indent=2) + "\n")
                    print(json.dumps(record), flush=True)
                    return

                def start(role, marker=False):
                    command = [sys.executable, "worker.py", "--url", address, "--role", role, "--device", "cuda",
                               "--cache", str(prepared[role]), "--log", str(root / (role + ".jsonl"))]
                    settings = dict(os.environ, PILOT_TOKEN=tokens[role])
                    if slowdown and role == "guest":
                        settings.update(PILOT_DELAY_PER_TARGET=".002", PILOT_SLOW_BEGIN="0",
                                        PILOT_SLOW_END=str(steps), PILOT_SLOW_MULTIPLIER="3")
                    if marker:
                        settings["PILOT_INTERRUPT_MARKER"] = str(root / "interrupt")
                    if role not in channels:
                        channels[role] = (root / (role + ".log")).open("w", buffering=1)
                    return subprocess.Popen(command, env=settings, stdout=channels[role], stderr=channels[role])

                tick = time.perf_counter()
                processes = {role: start(role, interrupt and role == "guest") for role in options["workers"]}
                if interrupt:
                    deadline = time.monotonic() + 120
                    while not (root / "interrupt").exists():
                        if time.monotonic() >= deadline or processes["guest"].poll() is not None:
                            raise RuntimeError("The Qwen worker did not reach the interruption boundary.")
                        time.sleep(.05)
                    assignment = worker.request(address, "/assignment", tokens["guest"])[0]
                    stopped_unix = time.time()
                    processes["guest"].kill()
                    processes["guest"].wait(10)
                    stopped = worker.request(address, "/status", tokens["host"])[0]
                    assert not stopped["committed_steps"]
                    restarted = worker.request(address, "/assignment", tokens["guest"])[0]
                    assert assignment["assignment"] == restarted["assignment"]
                    withheld = dict(committed_steps_when_killed=stopped["committed_steps"], assignment_reused=True,
                                    same_examples=assignment["examples"] == restarted["examples"])
                    processes["guest"] = start("guest")
                for role, process in processes.items():
                    if process.wait(900):
                        raise RuntimeError((root / (role + ".log")).read_text()[-4000:])
                elapsed = time.perf_counter() - tick
            finally:
                for process in processes.values():
                    if process.poll() is None:
                        process.kill()
                        process.wait(10)
                for stream in channels.values():
                    stream.close()
                server.terminate()
                server.wait(10)
        with sqlite3.connect(job / "state.sqlite") as database:
            commits = [json.loads(row[0]) for row in database.execute("SELECT metadata FROM commits ORDER BY step")]
            state = session.deserialize(database.execute("SELECT blob FROM state").fetchone()[0])
        assert len(commits) == steps and state["step"] == steps
        for value in commits:
            ids = [key for role in value["plan"]["assignments"].values() for key in role]
            assert len(ids) == len(set(ids)) == batch
        validation = json.loads((assets / "data/validation.json").read_bytes())[:4]
        model = train.build(options | {"seed":315,"workload":"qwen","precision":"fp32"}, assets / "model", "cuda")
        train.put(model, state["adapter"])
        loss = evaluate(model, validation)
        events = [json.loads(line) for role in options["workers"]
                  for line in (root / (role + ".jsonl")).read_text().splitlines()]
        total = sum(value["valid_targets"] for value in commits)
        if withheld is not None:
            withheld["kill_to_first_commit_seconds"] = commits[0]["commit_recorded_unix"] - stopped_unix
        peaks = [value.get("peak_reserved_vram_bytes") for value in events
                 if value.get("peak_reserved_vram_bytes") is not None]
        last_traffic = {entry["worker"]: entry["traffic"] for entry in events}
        proof = dict(case=name, physical_gpus=train.torch.cuda.device_count(), workers="two CUDA processes, loopback HTTP, same GPU",
                     batch=batch, updates=steps, warm=warm, bundled=bundled, seconds=elapsed,
                     held_out_loss=loss, useful_targets=total, throughput=total/elapsed,
                     splits=[value["plan"]["split"] for value in commits], slowdown=slowdown,
                     interruption=withheld, worker_compute_seconds=sum(value["compute_seconds"] for value in events),
                     actual_worker_compute_seconds=sum(value.get("actual_compute_seconds", value["compute_seconds"]) for value in events),
                     peak_single_worker_vram_bytes=max(peaks, default=None),
                     wire_bytes=sum(value["upload_body_bytes"]+value["download_body_bytes"]
                                    for value in last_traffic.values()),
                     input_bytes=sum(value.get("data_transfer_bytes", 0) for value in events),
                     bundled_downloads=sum(delivery.get("requests", 0) for value in events
                                           if (delivery := value.get("input_delivery", {})).get("mode") == "bundle"),
                     adapter_bytes=sum(value["adapter_bytes_per_worker"] * len(value["workers"]) for value in commits),
                     gradient_bytes=sum(value["gradient_bytes"] for value in commits))
        (output / (name+".json")).write_text(json.dumps(proof, indent=2) + "\n")
        print(json.dumps(proof), flush=True)
        del model
        train.torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--qwen-2048", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", choices=("warm", "fresh", "slow", "recovery", "wire"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = [
        ("warm", args.qwen, 1024, 1, True, False, False, False),
        ("fresh",args.qwen_2048,2048,1,False,True,False,False),
        ("slow",args.qwen,8,6,False,True,True,False),
        ("recovery",args.qwen,8,2,False,True,False,True),
    ]
    if args.only == "wire":
        run("wire", args.qwen_2048, 2048, 1, False, True, False, False, args.output)
    else:
        for case in cases:
            if args.only is None or case[0] == args.only:
                run(*case, args.output)
