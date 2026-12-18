"""Select workers before the first assignment using protocol timing and setup costs."""
from itertools import combinations
import hashlib
import json
import math
import statistics
import time


ROLES = ("host", "guest", "guest2", "guest3", "guest4", "guest5", "guest6", "guest7")
BENEFIT = .10
PROBE_BYTES = 65536
MAX_AGE = 14 * 86400


def allocation(count, costs, minimum=None, maximum=None):
    """Exact integer minimax for monotonically increasing affine worker costs."""
    minimum = minimum or [1] * len(costs)
    maximum = maximum or [count] * len(costs)
    if sum(minimum) > count or sum(maximum) < count or any(lo > hi for lo, hi in zip(minimum, maximum)):
        raise ValueError("The batch cannot cover all selected workers.")
    def capacity(t, slope, overhead):
        return max(0, min(count, math.floor((t - overhead) / slope + 1e-9)))
    bounds = [(m, min(hi, count - sum(minimum) + m)) for m, hi in zip(minimum, maximum)]
    low = max(overhead + slope * m for (slope, overhead), m in zip(costs, minimum))
    high = max(overhead + slope * hi for (slope, overhead), (_, hi) in zip(costs, bounds))
    for _ in range(42):
        mid = (low + high) / 2
        if sum(min(hi, capacity(mid, *cost)) for (_, hi), cost in zip(bounds, costs)) >= count:
            high = mid
        else:
            low = mid
    # The threshold leaves at most one rounding/tie adjustment per worker.
    counts = list(minimum)
    while sum(counts) < count:
        i = min((i for i, (_, hi) in enumerate(bounds) if counts[i] < hi),
                key=lambda i: (costs[i][1] + costs[i][0] * (counts[i] + 1), i))
        room = min(bounds[i][1], capacity(high, *costs[i])) - counts[i]
        counts[i] += min(count - sum(counts), max(1, room))
    return counts, max(overhead + slope * n for (slope, overhead), n in zip(costs, counts))


def compatible(record, device, job, now):
    return (isinstance(record, dict) and 0 <= now - record.get("stamp", 0) <= MAX_AGE
            and record.get("image") == job["image"] and record.get("recipe") == job["recipe"]
            and record.get("driver") == device.get("driver") and record.get("uuid") == device.get("uuid")
            and record.get("local") == (device["role"] == "host")
            and .5 <= record.get("targets_per_example", 0) / job["targets"] <= 2
            and record.get("rate", 0) > 0)


def estimate(group, records, job):
    if any(r is None for r in records) or len({d.get("uuid") for d in group}) != len(group):
        return None
    remote = [i for i, d in enumerate(group) if d["role"] != "host"]
    cold_time = 0.
    startup = []
    costs = []
    warm_roles = job.get("warm_roles", ())
    for index, (device, past) in enumerate(zip(group, records)):
        missing = device.get("missing")
        download = device.get("down", 0)
        upload = device.get("up", 0)
        warm = device["role"] in warm_roles
        setup = 0 if warm else past.get("startup", 0) + past.get("calibration", 0)
        input_slope = 0.
        if index in remote:
            if not warm and (missing is None or missing and not download):
                return None
            if not warm:
                cold_time += missing / max(1, download)
            # Historical worker transfer excludes scheduler queue and peer wait.
            observed = past.get("transfer", 0)
            wire = (job["adapter"] / download + job["gradient"] / upload + 2 * device.get("rtt", 0)
                    if download and upload else observed)
            if not warm:
                setup += device.get("probe_seconds", 0)
            shared_upload = (len(remote) - 1) * job["adapter"] / download if download else 0
            transfer = max(observed, wire) + shared_upload
            exposed = past.get("input_wait", 0)
            if job.get("prefetch"):
                exposed = min(exposed, past.get("exposed_input", exposed))
            elif job.get("admission") and download:
                input_slope = max(0., job["admission"]["input_bytes_per_example"] / download
                                  + (0. if job["admission"]["bundled"] else device.get("rtt", 0))
                                  - exposed / max(1, past.get("mean_examples", job["batch"])))
        else:
            transfer, exposed = past.get("transfer", 0), past.get("exposed_input", 0)
        startup.append(setup)
        costs.append((max(1e-9, job["targets"] / past["rate"] + input_slope), transfer + exposed))
    protected = job.get("host_only", 0)
    low = [max(1, protected) if d["role"] == "host" else 1 for d in group]
    if job.get("equal"):
        counts = [job["batch"] // len(group) + (i < job["batch"] % len(group)) for i in range(len(group))]
        if counts[0] < low[0]:
            return None
        critical = max(slope * n + overhead for (slope, overhead), n in zip(costs, counts))
    else:
        counts, critical = allocation(job["batch"], costs, low)
    coordinator = max(r.get("coordinator", 0) for r in records)
    residual = max(r.get("residual", 0) for r in records)
    replay = max((records[index].get("recovery_per_update", 0) for index in remote), default=0)
    export = max(r.get("export", 0) for r in records) if job.get("export") else 0
    total = max(startup) + cold_time + job["steps"] * (critical + coordinator + residual + replay) + export
    uncertainty = max(.12, min(.5, max(r.get("spread", .15) for r in records)))
    return {"split": dict(zip((d["role"] for d in group), counts)), "seconds": round(total, 3),
            "startup": round(max(startup) + cold_time, 3), "update": round(critical + coordinator + residual + replay, 4),
            "range": [round(total * (1 - uncertainty), 3), round(total * (1 + uncertainty), 3)],
            "confidence": "moderate" if uncertainty <= .2 else "low"}


def choose(devices, history, job, *, threshold=BENEFIT, manual=None, now=None):
    now = time.time() if now is None else now
    host, *guests = devices
    eligible = [host]
    host_uuid = str(host.get("uuid") or "").lower()
    reasons = {}
    records = {}
    for device in devices:
        role = device["role"]
        matches = [r for r in history if compatible(r, device, job, now)]
        records[role] = max(matches, key=lambda r: r["stamp"]) if matches else None
        if role == "host":
            continue
        uuid = str(device.get("uuid") or "").lower()
        if not device.get("ready"):
            reasons[role] = "The guest is busy or its readiness report expired."
        elif not uuid:
            reasons[role] = "Physical GPU identity is unknown."
        elif uuid == host_uuid and manual is None:
            reasons[role] = "This device shares a physical GPU with another enrolled worker."
        elif (job.get("admission") and role not in job.get("warm_roles", ()) and device.get("free_mib") is not None
              and device["free_mib"] * 1024**2 < max(job["admission"]["minimum_worker_bytes"],
                                                     device.get("required_vram_bytes", 0))):
            reasons[role] = "Available GPU memory is below the workload's minimum or measured preflight requirement."
        else:
            eligible.append(device)
    results = []
    for n in range(len(eligible)):
        for subset in combinations(eligible[1:], n):
            group = [host, *subset]
            if manual is None and len({str(d.get("uuid") or "").lower() for d in group}) != len(group):
                continue
            names = [d["role"] for d in group]
            if len(names) > job["batch"] - max(0, job.get("host_only", 1) - 1):
                continue
            prediction = estimate(group, [records[r] for r in names], job)
            results.append({"workers": names, **(prediction or {})})
    baseline = results[0]
    selected = baseline
    if manual is not None:
        requested = {"host", *manual}
        selected = next((r for r in results if set(r["workers"]) == requested), None)
        if selected is None:
            raise ValueError("Select only ready guests that fit this workload.")
    else:
        for option in sorted(results[1:], key=lambda p: (len(p["workers"]), p.get("seconds", float("inf")))):
            if "seconds" not in option or "seconds" not in selected:
                continue
            margin = max(threshold, (option["range"][1] - option["seconds"]) / max(option["seconds"], 1e-9) / 2)
            if option["seconds"] < selected["seconds"] * (1 - margin):
                selected = option
    workers = selected["workers"]
    minimum = max(1, job.get("host_only", 0))
    remaining = job["batch"] - minimum
    if "split" not in selected:
        split = {r: remaining // len(workers) + (i < remaining % len(workers)) for i, r in enumerate(workers)}
        # Equalize before adding the protected minimum if the ordinary split permits it.
        even = {r: job["batch"] // len(workers) + (i < job["batch"] % len(workers))
                for i, r in enumerate(workers)}
        if even["host"] >= minimum:
            split = even
        else:
            split = {"host": minimum, **{r: remaining // (len(workers) - 1) +
                     (i < remaining % (len(workers) - 1)) for i, r in enumerate(workers[1:])}}
    else:
        split = selected["split"]
    for d in guests:
        role = d["role"]
        if role not in workers and role not in reasons:
            if any(d.get("uuid") == candidate.get("uuid") and candidate["role"] in workers for candidate in devices):
                reasons[role] = "This device shares a physical GPU with a selected worker."
            elif not records[role] or not records["host"]:
                reasons[role] = "Compatible recent timings are unavailable. Automatic planning keeps this job local."
            elif d.get("missing") and d.get("down"):
                reasons[role] = "Estimated setup and training do not clear the benefit threshold."
            else:
                reasons[role] = "Adding this device does not clear the benefit threshold."
    saved = baseline["seconds"] - selected["seconds"] if "seconds" in baseline and "seconds" in selected else None
    return {"selected": workers, "split": split, "seconds": selected.get("seconds"), "range": selected.get("range"),
            "confidence": selected.get("confidence", "insufficient"), "saved_seconds": saved,
            "improvement": saved / baseline["seconds"] if saved is not None and baseline["seconds"] else None,
            "reasons": reasons, "alternatives": results, "threshold": threshold,
            **({"admission": job["admission"]} if job.get("admission") else {})}


def measurements(rows, devices, job, stamp):
    """Summarize completed receipts only. No rows, addresses or credentials survive."""
    result = []
    residuals = []
    recovery_overhead = []
    for row in rows:
        if row.get("step", 0) < 1 or any(w.get("injected_compute_delay_seconds") for w in row["workers"]):
            continue
        critical = max((w.get("actual_compute_seconds", 0) + w.get("adapter_download_seconds", 0)
                        + w.get("_receive_seconds", 0) + w.get("data_ready_wait_seconds", 0)
                        for w in row["workers"]), default=0)
        elapsed = row.get("coordinator_step_seconds", 0)
        overhead = row.get("aggregation_seconds", 0) + row.get("optimizer_seconds", 0)
        if critical and elapsed:
            residual = max(0, elapsed - critical - overhead)
            if job.get("worker_program") and row.get("recovered_step"):
                recovery_overhead.append(residual)
            else:
                residuals.append(residual)
    for device in devices:
        role = device["role"]
        samples = [w for row in rows for w in row["workers"] if w["worker"] == role]
        if not samples or not device.get("uuid"):
            continue
        calibration = max((value for worker in samples if
                           type(value := worker.get("calibration_seconds")) in (int, float) and 0 <= value <= 3600),
                          default=0)
        effective = samples[-1].get("worker_precision"), samples[-1].get("worker_microbatch")
        if job.get("worker_program"):
            samples = [worker for worker in samples
                       if (worker.get("worker_precision"), worker.get("worker_microbatch")) == effective]
        rates = [w.get("_work_units", w["count"]) / w["actual_compute_seconds"] for w in samples if w.get("actual_compute_seconds", 0) > 0
                 and not w.get("injected_compute_delay_seconds")]
        if len(rates) < 3:
            continue
        med = statistics.median
        rate = med(rates)
        result.append(dict(uuid=device["uuid"], driver=device.get("driver"), local=role == "host",
                           stamp=stamp, image=job["image"], recipe=job["recipe"], targets_per_example=job["targets"],
                           rate=rate, spread=min(.5, .1 + (max(rates) - min(rates)) / max(rate, 1e-9)),
                           startup=device.get("startup", 0),
                           transfer=med(w.get("adapter_download_seconds", 0) + w.get("_receive_seconds", 0) for w in samples),
                           exposed_input=med(w.get("data_ready_wait_seconds", 0) for w in samples),
                           input_wait=med(w.get("data_transfer_seconds", 0) for w in samples),
                           coordinator=med(row.get("aggregation_seconds", 0) + row.get("optimizer_seconds", 0) for row in rows),
                           residual=statistics.median(residuals) if residuals else 0,
                           export=device.get("export", 0)))
        if job.get("admission"):
            result[-1]["mean_examples"] = med(len(worker.get("examples", ())) for worker in samples)
        if job.get("worker_program"):
            result[-1].update(calibration=calibration,
                              recovery_per_update=sum(recovery_overhead) / max(1, len(rows)),
                              precision=effective[0], microbatch=effective[1])
    return result


class Selection:
    """The coordinator owns a single atomic membership decision for the job."""

    def __init__(self, authority, tensor_bytes):
        self.authority = authority
        self.db = authority.db
        self.roles = tuple(authority.config["workers"])
        self.mode = authority.config["execution_selection"]
        rows = list(authority.byid.values())
        targets = authority.profile.work(rows) / max(1, len(rows))
        self.job = dict(batch=authority.config["global_batch"], steps=authority.config["max_steps"],
                        prefetch=authority.config.get("prefetch", False), adapter=tensor_bytes,
                        gradient=tensor_bytes, targets=max(1e-9, targets), image=authority.manifest["image"]["id"],
                        recipe=":".join(str(authority.config.get(k)) for k in
                                        ("workload", "precision", "microbatch", "window", "lora_rank",
                                         "prefetch", "input_bundle")),
                        host_only=min(authority.config["global_batch"], sum(bool(r.get("host_only")) for r in rows)),
                        export=bool(authority.manifest.get("submission")), equal=authority.config["policy"] == "equal")
        contract = authority.config.get("workload_contract")
        if contract:
            self.job["recipe"] += ":" + contract + ":" + authority.profile.work_unit
        if contract in ("causal-lora-v2", "torch-supervised-v1"):
            parameter_bytes = authority.config["parameter_bytes"]
            trainable_bytes = sum(value.numel() * value.element_size() for value in authority.p.values())
            optimizer = authority.config["optimizer"]
            slots = 2 if optimizer in ("adam", "adamw") else int(bool(authority.config.get("momentum")))
            self.job["admission"] = dict(
                model_asset_bytes=sum(item["bytes"] for item in authority.manifest["files"]
                                      if item["path"].startswith("model/")),
                model_parameter_bytes=parameter_bytes, trainable_bytes=trainable_bytes,
                gradient_wire_bytes=4 * math.ceil(tensor_bytes / 3),
                cpu_optimizer_bytes=slots * trainable_bytes,
                minimum_worker_bytes=parameter_bytes + trainable_bytes,
                input_bytes_per_example=sum(item["bytes"] for item in authority.files.values()) / max(1, len(rows)),
                bundled=bool(authority.config.get("input_bundle")), work_unit=authority.profile.work_unit,
            )
            self.job["adapter"] = self.job["gradient"] = self.job["admission"]["gradient_wire_bytes"]
            # A similar device is useful only when its model, layer shapes and worker settings match.
            keys = ("model_content_sha256", "loss", "input_shape", "output_shape", "reduction",
                    "optimizer", "worker_microbatches", "lora_targets", "lora_dropout", "training_mode")
            canonical = json.dumps({key: authority.config.get(key) for key in keys}, sort_keys=True)
            self.job["recipe"] += ":" + hashlib.sha256(canonical.encode()).hexdigest()
        program = authority.config.get("worker_program")
        if program:
            self.job["worker_program"] = program
        if program or authority.config.get("worker_optimization") or authority.manifest.get("submission", {}).get("model"):
            self.job["recipe"] += ":" + str(authority.manifest["source"].get("model_revision"))
            self.job["recipe"] += ":" + str(authority.config.get("worker_optimization"))
            if program:
                self.job["recipe"] += ":" + program
        with self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS execution_plan (id INTEGER PRIMARY KEY, value BLOB NOT NULL)")
            self.db.execute("CREATE TABLE IF NOT EXISTS execution_devices (role TEXT PRIMARY KEY, value BLOB NOT NULL)")
        row = self.db.execute("SELECT value FROM execution_plan WHERE id=1").fetchone()
        self.plan = json.loads(row[0]) if row else None
        if self.plan:
            self.apply(self.plan)

    def apply(self, plan):
        self.authority.workers = list(plan["selected"])
        self.authority.config["workers"] = self.authority.workers
        self.authority.config["initial_split"] = plan["split"]
        if self.job["equal"]:
            self.authority.config["fixed_split"] = plan["split"]

    def offer(self, role, value):
        if role not in self.roles or not isinstance(value, dict):
            raise ValueError("Invalid device report.")
        clean = {"role": role, "stamp": time.time(), "ready": value.get("ready") is True}
        for key in ("name", "uuid", "driver"):
            item = value.get(key)
            if isinstance(item, str):
                clean[key] = item[:96]
        for key in ("missing", "down", "up", "rtt", "free_mib", "total_mib", "utilization", "probe_seconds", "startup", "export", "required_vram_bytes"):
            item = value.get(key)
            if type(item) in (int, float) and math.isfinite(item) and 0 <= item <= 10**13:
                clean[key] = item
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO execution_devices VALUES(?,?)", (role, json.dumps(clean)))

    def devices(self):
        devices = {role: json.loads(blob) for role, blob in
                   self.db.execute("SELECT role,value FROM execution_devices")}
        now = time.time()
        return [dict(devices[role], ready=devices[role]["ready"] and now - devices[role]["stamp"] < 15)
                for role in self.roles if role in devices]

    def status(self, role):
        if role == "host":
            return {"phase": "selected" if self.plan else "enrolling", "mode": self.mode,
                    "devices": self.devices(), "plan": self.plan}
        phase = "waiting" if not self.plan else "selected" if role in self.plan["selected"] else "standby"
        return {"phase": phase}

    def start(self, options):
        if self.plan:
            return self.plan
        devices = self.devices()
        if not devices or devices[0]["role"] != "host":
            raise ValueError("Wait for the host device check to finish.")
        history = options.get("history", [])
        if not isinstance(history, list) or len(history) > 160:
            raise ValueError("Invalid timing history.")
        manual = options.get("manual") if self.mode == "manual" else None
        if self.mode == "manual" and (not isinstance(manual, list) or any(r not in self.roles[1:] for r in manual)):
            raise ValueError("Select available guest devices.")
        threshold = options.get("threshold", BENEFIT)
        if type(threshold) not in (int, float) or not 0 <= threshold <= .5:
            raise ValueError("Use a benefit threshold from 0 to 50 percent.")
        plan = choose(devices, history, self.job, threshold=threshold, manual=manual)
        plan["started_unix"] = time.time()
        config = self.authority.config
        previous = config.get("initial_split")
        try:
            with self.db:
                self.db.execute("INSERT INTO execution_plan VALUES(1,?)", (json.dumps(plan),))
                self.apply(plan)
                self.authority._plan(0)
                callback = getattr(self.authority, "on_initial_selection", None)
                if callback:
                    callback()
        except Exception:
            self.authority.workers = config["workers"] = list(self.roles)
            if previous is None:
                config.pop("initial_split", None)
                if self.job["equal"]:
                    config.pop("fixed_split", None)
            else:
                config["initial_split"] = previous
            raise
        self.plan = plan
        return plan

    def history(self):
        rows = [json.loads(raw) for (raw,) in self.db.execute("SELECT metadata FROM commits ORDER BY step DESC LIMIT 6")]
        return measurements(rows, self.devices(), self.job, time.time()) if rows else []
