
"""Reporting from committed SQLite updates and the desktop job record."""

from contextlib import closing
import csv
import io
import json
import math
from pathlib import Path
import sqlite3


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def gradient_sync(workers):
    values = []
    for worker in workers:
        download, upload = worker.get("adapter_download_seconds"), worker.get("gradient_upload_seconds")
        if download is not None or upload is not None:
            values.append((download or 0) + (upload or 0))
    return max(values, default=None)


def update_sample(step, meta):
    workers = {}
    losses = []
    for worker in meta.get("workers", []):
        role = worker.get("worker")
        if not role:
            continue
        targets = worker.get("count")
        seconds = worker.get("actual_compute_seconds", worker.get("compute_seconds"))
        loss = worker.get("loss_sum")
        if loss is not None:
            losses.append(loss)
        download = worker.get("adapter_download_seconds", worker.get("adapter_request_seconds"))
        network = [value for value in (download, worker.get("data_transfer_seconds"), worker.get("_receive_seconds"))
                   if value is not None]
        work = worker.get("_work_units")
        workers[role] = {
            "work_units": work, "work_units_per_compute_second": ratio(work, seconds) if work is not None else None,
            "gradient_upload_seconds": worker.get("_receive_seconds"),
            "examples": len(worker.get("examples", [])), "targets": targets, "compute_seconds": seconds,
            "targets_per_compute_second": ratio(targets, seconds) if targets is not None else None,
            "transfer_seconds": sum(network) if network else None,
            "adapter_download_seconds": worker.get("adapter_download_seconds"),
            "data_transfer_seconds": worker.get("data_transfer_seconds"),
            "input_bytes": worker.get("data_transfer_bytes"),
            "microbatch": worker.get("worker_microbatch"),
            "precision": worker.get("worker_precision"),
            "precision_fallback": worker.get("precision_fallback"),
            "calibration_seconds": worker.get("calibration_seconds"),
            "peak_reserved_vram_bytes": worker.get("peak_reserved_vram_bytes"),
        }
    targets = meta.get("valid_targets")
    weight = meta.get("gradient_weight", targets)
    seconds = meta.get("coordinator_step_seconds")
    loss = None
    if workers and len(losses) == len(workers):
        loss = sum(losses) if meta.get("loss_reduction") == "sum" else ratio(sum(losses), weight)
    transfer = max((worker["transfer_seconds"] for worker in workers.values() if worker["transfer_seconds"] is not None), default=None)
    return {
        "update": step + 1, "examples": sum(worker["examples"] for worker in workers.values()),
        "communication_seconds": transfer, "gradient_sync_seconds": gradient_sync(workers.values()), "valid_targets": targets, "seconds": seconds,
        "training_loss": loss,
        **({key: meta[key] for key in ("work_units", "work_unit", "gradient_weight", "evaluation") if key in meta}),
        **({"work_units_per_second": ratio(meta["work_units"], seconds)} if "work_units" in meta else {}),
        "targets_per_second": ratio(targets, seconds) if targets is not None else None,
        "gradient_bytes": meta.get("gradient_bytes"),
        "aggregation_seconds": meta.get("aggregation_seconds"),
        "optimizer_seconds": meta.get("optimizer_seconds"),
        "commit_time": meta.get("commit_recorded_unix"),
        "recovered": meta.get("recovered_step", False), "workers": workers,
    }


def measured_sum(values):
    available = [value for value in values if value is not None]
    return sum(available) if available else None


def records_from(path):
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue  # The final line may still be in flight.
                if isinstance(record, dict):
                    yield record


def resource_accounting(report, checkpoint, state_directory):
    metrics = report["metrics"]
    updates = report["updates"]
    recovery = []
    for event in report["recovery_events"]:
        if event.get("replay") and event.get("stamp") is not None:
            when = next((point["commit_time"] for point in updates if point["update"] == event["step"] + 1), None)
            if when is not None and when >= event["stamp"]:
                recovery.append(when - event["stamp"])
    attempts = []
    transfers = []
    if checkpoint is not None:
        transfers = list(records_from(checkpoint.with_name("asset-transfers.jsonl")))
        if state_directory and checkpoint.with_name("manifest.json").is_file():
            try:
                job = json.loads(checkpoint.with_name("manifest.json").read_bytes()).get("job")
            except (OSError, ValueError):
                job = None
            for path in sorted(state_directory.glob("attempt-*.json")):
                try:
                    record = json.loads(path.read_bytes())
                except (OSError, ValueError):
                    continue
                if job and record.get("job") == job:
                    attempts.append({"role": record.get("role"), "outcome": record.get("outcome", "unknown"),
                                     "wall_seconds": record.get("worker_wall_seconds")})
    return {
        "measured": {
            "committed_worker_compute_seconds": metrics["worker_compute_seconds"],
            "calibration_seconds": metrics["worker_calibration_seconds"],
            "peer_wait_seconds": metrics["peer_wait_seconds"],
            "input_bytes_reported": metrics["input_bytes"],
            "gradient_bytes_committed": metrics["receipt_gradient_bytes"],
            "gradient_upload_seconds": metrics["gradient_upload_seconds"],
            "adapter_download_seconds": metrics["adapter_download_seconds"],
            "model_socket_write_bytes": measured_sum(item["bytes_sent"] for item in transfers if item["kind"] == "model"),
            "model_transfer_seconds": measured_sum(item["seconds"] for item in transfers if item["kind"] == "model"),
            "runtime_socket_write_bytes": measured_sum(item["bytes_sent"] for item in transfers if item["kind"] == "runtime"),
            "abandoned_receipts": report["abandoned_receipts"],
            "abandoned_compute_seconds": metrics["abandoned_receipt_compute_seconds"],
            "abandoned_input_bytes": metrics["abandoned_receipt_input_bytes"],
            "recovery_event_to_commit_seconds": recovery,
            "observed_attempts": attempts,
            "finished_local_attempt_wall_seconds": measured_sum(item["wall_seconds"] for item in attempts),
        },
        "estimated": {"price_or_cost": None},
        "unavailable": ["physical GPU busy time or energy", "work lost before an unreported receipt",
                        "wall duration of open attempts or unreported remote attempts",
                        "total accelerator idle time and billed provider charges"],
    }


def build(record, *, limit=None, state_directory=None):
    report = {key: value for key, value in record.items() if key != "checkpoint"}
    report.update(updates=[], recovery_events=[], abandoned_receipts=None)
    path = record.get("checkpoint")
    checkpoint = None
    if path and (checkpoint := Path(path)).is_file():
        try:
            config = json.loads(checkpoint.with_name("manifest.json").read_bytes())["training"]
        except (OSError, ValueError, KeyError):
            config = {}
        fields = ("workload_contract", "workload", "loss", "reduction", "optimizer", "global_batch",
                  "max_steps", "precision", "worker_optimization", "microbatch", "checkpoint_interval",
                  "worker_microbatches", "lr", "model_revision")
        report["training"] = {field: config[field] for field in fields if field in config}
        with closing(sqlite3.connect(checkpoint.as_uri() + "?mode=ro", uri=True, timeout=.3)) as db:
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "commits" in tables:
                query = "SELECT step,metadata FROM commits ORDER BY step DESC"
                rows = db.execute(query + " LIMIT ?", (limit,)) if limit else db.execute(query)
                report["updates"] = [update_sample(step, json.loads(raw)) for step, raw in reversed(list(rows))]
            if "elastic_events" in tables:
                query = "SELECT value FROM elastic_events ORDER BY id DESC"
                rows = db.execute(query + " LIMIT ?", (limit,)) if limit else db.execute(query)
                report["recovery_events"] = [
                    {key: event.get(key) for key in ("step", "generation", "reason", "replay", "stamp", "prior", "active",
                                                              "abandoned_receipts", "abandoned_compute_seconds", "abandoned_input_bytes")}
                    for (raw,) in reversed(list(rows)) if (event := json.loads(raw))]
                if "abandoned_receipts" in tables:
                    report["abandoned_receipts"] = db.execute("SELECT COUNT(*) FROM abandoned_receipts").fetchone()[0]
    updates = report["updates"]
    evaluations = [point["evaluation"] for point in updates if point.get("evaluation")]
    held_out = next((value for value in reversed(evaluations) if
                     value.get("description", "").startswith("held-out")), {})
    if report.get("held_out_loss") is None and held_out:
        report.update(held_out_loss=held_out.get("loss"), held_out_metrics=held_out.get("metrics", {}))
    if any(point["valid_targets"] is not None for point in updates):
        loss = report.get("held_out_loss")
        if isinstance(loss, (int, float)) and 0 <= loss < 709:
            report["perplexity"] = math.exp(loss)
    if limit is None:
        updates = report["updates"]
        if path and (telemetry := Path(path).with_name("telemetry.jsonl")).is_file():
            samples = {(point["update"] - 1, role): worker
                       for point in updates for role, worker in point["workers"].items()}
            with telemetry.open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        data = json.loads(line)
                    except ValueError:
                        continue  # A running worker may still be writing its final timing record.
                    if not isinstance(data, dict) or type(data.get("step")) is not int or not isinstance(data.get("worker"), str):
                        continue
                    worker = samples.get((data["step"], data["worker"]))
                    if worker is not None:
                        worker.update({key: data.get(key) for key in (
                            "gradient_upload_seconds", "coordinator_wait_seconds", "peer_wait_seconds",
                            "prefetch_overlap_seconds")})

        for point in updates:
            point["gradient_sync_seconds"] = gradient_sync(point["workers"].values())
        workers = [worker for point in updates for worker in point["workers"].values()]
        timed = [point for point in updates if point["targets_per_second"] is not None]
        work_timed = [point for point in updates if point.get("work_units_per_second") is not None]
        report["metrics"] = {
            "work_units": measured_sum(point.get("work_units") for point in updates),
            "work_unit": work_timed[-1]["work_unit"] if work_timed else None,
            "work_units_per_second": ratio(sum(point["work_units"] for point in work_timed),
                                           sum(point["seconds"] for point in work_timed)),
            "gradient_sync_seconds": measured_sum(point["gradient_sync_seconds"] for point in updates),
            "communication_seconds": measured_sum(point["communication_seconds"] for point in updates),
            "committed_updates": len(updates),
            "final_training_loss": updates[-1]["training_loss"] if updates else None,
            "targets_per_second": ratio(sum(point["valid_targets"] for point in timed),
                                        sum(point["seconds"] for point in timed)),
            "peak_reserved_vram_bytes": max((worker["peak_reserved_vram_bytes"] for worker in workers
                                               if worker["peak_reserved_vram_bytes"] is not None), default=None),
            "worker_compute_seconds": measured_sum(worker["compute_seconds"] for worker in workers),
            "worker_calibration_seconds": measured_sum(worker["calibration_seconds"] for worker in workers),
            "aggregation_seconds": measured_sum(point["aggregation_seconds"] for point in updates),
            "gradient_upload_seconds": measured_sum(worker.get("gradient_upload_seconds") for worker in workers),
            "adapter_download_seconds": measured_sum(worker["adapter_download_seconds"] for worker in workers),
            "peer_wait_seconds": measured_sum(worker.get("peer_wait_seconds") for worker in workers),
            "receipt_gradient_bytes": measured_sum(point["gradient_bytes"] for point in updates),
            "input_bytes": measured_sum(worker["input_bytes"] for worker in workers),
            "replayed_updates": sum(bool(point["recovered"]) for point in updates),
            "abandoned_receipt_compute_seconds": measured_sum(
                event["abandoned_compute_seconds"] for event in report["recovery_events"]),
            "abandoned_receipt_input_bytes": measured_sum(
                event["abandoned_input_bytes"] for event in report["recovery_events"]),
            "measurement_notes": [
                "Worker compute time sums reported compute on committed receipts.",
                "Gradient bytes count committed payloads and input bytes count reported data transfers.",
                "The resources section separately records abandoned receipts and observed attempts.",
            ],
        }
        report["resources"] = resource_accounting(report, checkpoint, state_directory)
    return report


def csv_report(report):
    output = io.StringIO(newline="")
    columns = ("job", "update", "training_loss", "valid_targets", "seconds", "gradient_bytes", "recovered", "role",
               "examples", "targets", "work_unit", "work_units", "work_units_per_second", "gradient_weight",
               "compute_seconds", "targets_per_compute_second", "transfer_seconds", "input_bytes",
               "aggregation_seconds", "adapter_download_seconds", "gradient_upload_seconds", "gradient_sync_seconds",
               "communication_seconds", "peer_wait_seconds",
               "microbatch", "precision", "calibration_seconds", "peak_reserved_vram_bytes",
               "validation_loss", "evaluation_metrics")
    writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for point in report["updates"]:
        evaluation = point.get("evaluation") or {}
        for role, worker in point["workers"].items() or [("", {})]:
            row = dict(point, job=report["id"], role=role, validation_loss=evaluation.get("loss"),
                       evaluation_metrics=json.dumps(evaluation["metrics"], sort_keys=True) if evaluation.get("metrics") else None)
            writer.writerow(row | {key: value for key, value in worker.items() if key != "work_units"})
    return output.getvalue().encode("utf-8")


def queue_wait(record):
    submitted, started = record.get("submitted_at"), record.get("started_at")
    return max(0, started - submitted) if submitted is not None and started is not None else None


def queue_summary(records):
    """Measure one launcher slot from the first submission through the observation end."""
    import statistics
    import time

    observed = time.time()
    waits = []
    counts = {}
    timestamps = []
    starts = []
    busy = []
    jobs = []
    for name, record in records.items():
        submitted = record.get("submitted_at")
        started = record.get("started_at")
        finished = record.get("finished_at")
        state = record.get("status", "unknown")
        wait = queue_wait(record)
        counts[state] = counts.get(state, 0) + 1
        jobs.append({"id": name, "status": state, "submitted_at": submitted, "started_at": started,
                     "finished_at": finished, "queue_wait_seconds": wait,
                     "queue_depth_at_submission": record.get("queue_depth_at_submission")})
        if submitted is None:
            continue
        timestamps.append(submitted)
        if finished is not None:
            timestamps.append(finished)
        if wait is not None:
            waits.append(wait)
            busy.append((started, max(started, finished or observed)))
        elif state in ("queued", "recovering"):
            timestamps.append(observed)
        queued_until = started or finished or observed
        if queued_until > submitted:
            starts.extend(((submitted, 1), (queued_until, -1)))
    depth = peak = 0
    for _, change in sorted(starts):
        depth += change
        peak = max(peak, depth)
    busy_seconds = 0
    last_end = 0
    for start, stop in sorted(busy):
        busy_seconds += max(0, stop - max(start, last_end))
        last_end = max(stop, last_end)
    timestamps.extend(stop for _, stop in busy)
    interval = max(timestamps) - min(timestamps) if timestamps else 0
    waits.sort()
    return {"jobs": jobs, "counts": counts, "current_depth": counts.get("queued", 0),
            "peak_queue_depth": peak, "started_jobs": len(waits),
            "median_wait_seconds": statistics.median(waits) if waits else None,
            "p95_wait_seconds": waits[math.ceil(.95 * len(waits)) - 1] if waits else None,
            "max_wait_seconds": waits[-1] if waits else None, "observation_seconds": interval,
            "completed_jobs_per_hour": ratio(counts.get("completed", 0) * 3600, interval),
            "launcher_slot_utilization": ratio(busy_seconds, interval)}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Summarize an SE-315 notebook queue.")
    parser.add_argument("state_directory", type=Path)
    args = parser.parse_args()
    records = json.loads((args.state_directory / "project-queue.json").read_bytes())
    print(json.dumps(queue_summary(records), indent=2))
