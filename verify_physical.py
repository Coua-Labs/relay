"""Record an authorized two-machine drill without exporting local access credentials."""
import argparse
from collections import Counter
from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import time
from urllib.request import Request, urlopen

EVENTS = ("host-ready", "local-commit", "guest-enrolled", "shared-commit",
          "guest-interrupted", "recovered-local", "guest-rejoined",
          "coordinator-restarted", "complete")


def digest_uuid(value):
    return hashlib.sha256(value.strip().lower().removeprefix("gpu-").encode()).hexdigest()


def device(args):
    query = ["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total", "--format=csv,noheader,nounits"]
    csv_info = subprocess.run(query, check=True, capture_output=True, text=True).stdout.splitlines()
    index, uuid, model, driver, memory = next(row for row in csv.reader(csv_info, skipinitialspace=True)
                                               if int(row[0]) == args.index)
    release = json.loads((args.payload / "release.json").read_bytes())
    return {"gpu": model, "device_hash": digest_uuid(uuid), "driver": driver, "vram_mib": int(memory),
            "app": release["version"], "worker": release["worker_image"]}


def capture(args):
    directory = args.state
    discovery = json.loads((directory / "gui-service.json").read_bytes())
    req = Request(f"http://127.0.0.1:{int(discovery['port'])}/api/status",
                  headers={"X-SE315-Key": discovery["key"]})
    with urlopen(req, timeout=5) as response:
        status = json.load(response)
    execution = status.get("execution") or {}
    devices = {row["role"]: digest_uuid(row["uuid"]) for row in execution.get("devices", []) if row.get("uuid")}
    authority_start = None
    if status.get("checkpoint"):
        config = Path(status["checkpoint"]).parent / "host.json"
        if config.is_file():
            container = json.loads(config.read_bytes())["container"]
            info = subprocess.run(["docker", "container", "inspect", "--format", "{{.State.StartedAt}}", container],
                                  capture_output=True, text=True, timeout=10)
            if not info.returncode:
                authority_start = info.stdout.strip()
    entry = dict(event=args.event, unix=time.time(), authority_start=authority_start,
                 job=status.get("coordinator_job"), step=status.get("step", 0),
                 devices=devices, allocation=execution.get("allocation", {}).get("split", {})
                 if execution.get("allocation") else {}, generation=execution.get("generation"))
    with args.events.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry) + "\n")
    return entry


def audit(args):
    manifest = json.loads((args.job / "manifest.json").read_bytes())
    statefile = args.job / "state.sqlite"
    with closing(sqlite3.connect(statefile.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        commits = db.execute("SELECT step,metadata FROM commits ORDER BY step").fetchall()
        assert len(commits) == manifest["training"]["max_steps"]
        executed = []
        receipts = Counter()
        timings = {}
        logfile = args.job / "telemetry.jsonl"
        if logfile.is_file():
            for line in logfile.read_text(encoding="utf-8").splitlines():
                item = json.loads(line)
                timings[item["step"], item["worker"]] = item
        for current, (step, metadata) in enumerate(commits):
            assert current == step
            meta = json.loads(metadata)
            assert meta.get("version", step) == step
            plan = meta["plan"]
            rows = plan["global_examples"]
            planned = plan["assignments"]
            got = {role: (count, json.loads(meta)) for role, count, meta in db.execute(
                "SELECT worker,count,metadata FROM receipts WHERE step=?", (step,))}
            assert set(got) == set(planned)
            assert len(rows) == len(set(rows)) == manifest["training"]["global_batch"]
            assert Counter(rows) == Counter(example for group in planned.values() for example in group)
            assert sum(count for count, _ in got.values()) == meta["valid_targets"]
            workers = {}
            for role, (count, item) in got.items():
                assert item["examples"] == planned[role] and item["version"] == step
                assert count > 0
                seconds = item.get("actual_compute_seconds", item.get("compute_seconds"))
                assert seconds and seconds > 0
                receipts[role] += 1
                timing = timings.get((step, role), {})
                workers[role] = dict(examples=len(planned[role]), targets=count, compute_seconds=seconds,
                                     input_bytes=item.get("data_transfer_bytes"),
                                     adapter_seconds=item.get("adapter_download_seconds"),
                                     gradient_upload_seconds=timing.get("gradient_upload_seconds"),
                                     peer_wait_seconds=timing.get("peer_wait_seconds"))
            executed.append(dict(update=step + 1, generation=plan.get("generation"), workers=workers,
                                 committed_at=meta.get("commit_recorded_unix"), recovered=meta.get("recovered_step")))
        assert sum(receipts.values()) == db.execute("SELECT COUNT(*) FROM receipts").fetchone()[0]
        if args.scope != "local":
            assert len(receipts) >= 2 and receipts["host"] > 0
    result = {"scope": args.scope, "worker_image": manifest["image"]["id"],
              "receipts": dict(receipts), "commits": executed}
    if args.scope == "independent":
        if not all((args.host, args.guest, args.events, args.replay, args.reload)):
            raise ValueError("Independent sign-off requires both device records, the event trace, receipt replay and adapter reload.")
        host, guest = [json.loads(path.read_text(encoding="utf-8-sig")) for path in (args.host, args.guest)]
        assert host["app"] == guest["app"] and host["worker"] == guest["worker"] == result["worker_image"]
        assert host["device_hash"] != guest["device_hash"], "Both roles reported the same physical GPU."
        events = [json.loads(line) for line in args.events.read_text(encoding="utf-8-sig").splitlines()]
        assert [event["event"] for event in events] == list(EVENTS)
        assert all(event["job"] == manifest["job"] for event in events)
        assert all(a["unix"] < b["unix"] for a, b in zip(events, events[1:]))
        shared = events[3]["devices"]
        guest_role = next(role for role, hash_ in shared.items() if role != "host" and hash_ == guest["device_hash"])
        assert shared["host"] == host["device_hash"]
        assert any(set(update["workers"]) >= {"host", guest_role} for update in executed[:events[3]["step"]])
        assert any(set(update["workers"]) == {"host"} for update in executed[events[4]["step"]:events[5]["step"]])
        assert any(guest_role in update["workers"] for update in executed[events[6]["step"]:])
        assert events[7]["authority_start"] and events[6]["authority_start"]
        assert events[7]["authority_start"] != events[6]["authority_start"]
        replay = json.loads(args.replay.read_text(encoding="utf-8-sig"))
        reload = json.loads(args.reload.read_text(encoding="utf-8-sig"))
        assert replay["bitwise_adapter"] and replay["accepted_receipts"] == sum(receipts.values())
        assert reload["verified"]
        record = args.job / "adapter" / "relay_result.json"
        if not record.is_file():
            record = args.job / "adapter" / "se315_result.json"
        exported = json.loads(record.read_bytes())
        assert abs(reload["loss"] - exported["evaluation"]["loss"]) < .0001
        result.update(host=host, guest=guest, interrupted_to_recovered_seconds=events[5]["unix"] - events[4]["unix"],
                      held_out_or_reload_loss=reload["loss"])
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    g = commands.add_parser("device")
    g.add_argument("payload", type=Path)
    g.add_argument("--index", type=int, default=0)
    c = commands.add_parser("capture")
    c.add_argument("state", type=Path)
    c.add_argument("events", type=Path)
    c.add_argument("event", choices=EVENTS)
    a = commands.add_parser("audit")
    a.add_argument("job", type=Path)
    a.add_argument("scope", choices=("local", "shared-gpu", "independent"))
    for name in ("host", "guest", "events", "replay", "reload"):
        a.add_argument(f"--{name}", type=Path)
    options = cli.parse_args()
    print(json.dumps({"device": device, "capture": capture, "audit": audit}[options.command](options), indent=2))
