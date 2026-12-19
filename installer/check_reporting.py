
"""Verify that the dashboard and CSV use only durable, token-weighted updates."""

from contextlib import closing
import csv
import io
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from reporting import build, csv_report


with TemporaryDirectory() as location:
    checkpoint = Path(location) / "state.sqlite"
    with closing(sqlite3.connect(checkpoint)) as db, db:
        db.execute("CREATE TABLE commits(step INTEGER PRIMARY KEY, metadata BLOB)")
        db.execute("CREATE TABLE receipts(step INTEGER, metadata BLOB)")
        db.execute("CREATE TABLE elastic_events(id INTEGER PRIMARY KEY, value BLOB)")
        db.execute("CREATE TABLE abandoned_receipts(step INTEGER)")
        db.execute("INSERT INTO abandoned_receipts VALUES (0)")
        db.execute("INSERT INTO receipts VALUES (1, '{}')")
        db.execute("INSERT INTO commits VALUES (0, ?)", (json.dumps({
            "valid_targets": 10, "coordinator_step_seconds": 2, "gradient_bytes": 1024, "recovered_step": True,
            "workers": [{"worker": "host", "count": 2, "loss_sum": 8, "compute_seconds": .5, "examples": ["a"]},
                        {"worker": "guest", "count": 8, "loss_sum": 2, "compute_seconds": 1,
                         "examples": ["b", "c"], "data_transfer_bytes": 200}]
        }),))
        db.execute("INSERT INTO elastic_events VALUES (1, ?)", (json.dumps({
            "step": 0, "replay": True, "reason": "Guest disconnected", "generation": 1
        }),))
    summary = build({"id": "trial", "checkpoint": str(checkpoint), "status": "completed"})
    point, = summary["updates"]
    assert point["training_loss"] == 1 and point["targets_per_second"] == 5
    assert summary["metrics"]["worker_compute_seconds"] == 1.5
    assert summary["metrics"]["replayed_updates"] == summary["abandoned_receipts"] == 1
    assert len(summary["recovery_events"]) == 1
    assert "checkpoint" not in summary
    rows = list(csv.DictReader(io.StringIO(csv_report(summary).decode())))
    assert {(row["role"], row["training_loss"], row["update"]) for row in rows} == {
        ("host", "1.0", "1"), ("guest", "1.0", "1")}



    with closing(sqlite3.connect(checkpoint)) as db, db:
        db.execute("DELETE FROM commits")
        db.execute("INSERT INTO commits VALUES (0, ?)", (json.dumps({
            "gradient_weight": 2, "work_units": 3, "work_unit": "images", "coordinator_step_seconds": 2,
            "evaluation": {"description": "held-out examples", "loss": .5, "metrics": {"accuracy": .75}},
            "workers": [{"worker": "host", "count": 2, "loss_sum": 4, "examples": ["a", "b", "c"],
                         "_work_units": 3, "compute_seconds": 1.5, "_receive_seconds": .2,
                         "adapter_download_seconds": .1, "peak_reserved_vram_bytes": 1234}]
        }),))
    summary = build({"id": "vision", "checkpoint": str(checkpoint), "status": "running"})
    point, = summary["updates"]
    assert point["valid_targets"] is None and "perplexity" not in summary
    assert point["work_units_per_second"] == 1.5 and point["training_loss"] == 2
    assert point["workers"]["host"]["work_units_per_compute_second"] == 2
    assert abs(point["gradient_sync_seconds"] - .3) < 1e-9
    assert summary["held_out_metrics"] == {"accuracy": .75}
    assert summary["metrics"]["peak_reserved_vram_bytes"] == 1234
