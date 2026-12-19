"""Check that a failed setup retry leaves a durable job available to resume."""

from contextlib import closing
import sqlite3
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gui import Controller, SetupError
from relay_host import save_json
from relay_paths import result_path


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        root = Path(folder)
        assert result_path(root).name == "se315_result.json"
        (root / "relay_result.json").write_text("{}")
        assert result_path(root).name == "relay_result.json"
        controller = Controller(root)
        assert not controller.state()["can_resume"]
        controller.view.update(busy=True, run_id="next")
        try:
            controller.stop_job("previous")
        except SetupError:
            assert not controller.stop.is_set()
        else:
            raise AssertionError("Cancellation reached the wrong job")
        controller.stop_job("next")
        assert controller.stop.is_set()
        job = root / "jobs" / "p3-example"
        job.mkdir(parents=True)
        checkpoint = job / "state.sqlite"
        with closing(sqlite3.connect(checkpoint)) as db:
            db.execute("create table commits (step integer, metadata text)")
            db.execute("insert into commits values (0, ?)",
                       ('{"plan":{"assignments":{"host":["h"],"guest":["g"]}}}',))
            db.commit()
        save_json(root / "setup.json", {"host_assets": str(root)})
        save_json(root / "last-screen.json", {"role": "shared", "stage": "error", "maximum": 2})
        save_json(root / "retained-job.json", {"role": "shared", "name": "example", "settings": {}})
        state = Controller(root).state()
        assert state["can_resume"] and state["job"] == "example"
        assert state["step"] == 1 and state["last_allocation"] == {"host": 1, "guest": 1}


    import base64
    from unittest.mock import patch
    import gui
    from assets import SetupError

    with TemporaryDirectory() as folder, patch("gui.threading.Thread") as thread:
        root = Path(folder)
        save_json(root / "setup.json", {"project_mode": "solo"})
        controller = Controller(root)

        def submit(index):
            row = {"tokens": [1, index + 2], "labels": [-100, index + 2]}
            data = dict(batch=8, steps=1, rows=[row] * 8, learning_rate=.0002,
                        frozen_sha256="a" * 64, initial=base64.b64encode(bytes(64)).decode())
            return controller.submit_project(data)["id"]

        active, *waiting = [submit(index) for index in range(9)]
        assert thread.call_count == 1 and controller.project_status(active)["status"] == "running"
        assert submit(0) == active and submit(8) == waiting[-1]
        try:
            submit(9)
        except SetupError as error:
            assert "already waiting" in str(error)
        else:
            raise AssertionError("The ninth waiting job was accepted")
        assert len(list((root / "submissions").iterdir())) == 9
        assert controller.project_status(waiting[-1])["queue_position"] == 8

        controller.cancel_project(waiting[0])
        assert controller.project_status(waiting[0])["status"] == "cancelled"
        history = {item["id"]: item for item in controller.state()["history"]}
        assert history[waiting[0]]["status"] == "cancelled"
        assert controller.job_report(waiting[0])["updates"] == []

        assert controller.project_status(waiting[1])["queue_position"] == 1
        new = submit(9)
        started = controller.project_status(active)["started_at"]

        controller = Controller(root)
        assert controller.project_status(active)["status"] == "recovering"
        assert controller.project_status(active)["started_at"] == started
        assert controller.project_status(new)["queue_position"] == 8

        (root / "submissions" / waiting[1] / "recipe.json").unlink()

        def finish(runtime, args, *_):
            output = Path(controller.project_status(args.job_name)["checkpoint"]).parent / "adapter"
            output.mkdir(parents=True)
            save_json(output / "relay_result.json", {"completed_updates": 1})
            gui.emit(stage="complete")

        with patch("gui.Runtime"), patch("gui.relay_host.host_setup", side_effect=finish):
            controller.run(*thread.call_args.kwargs["args"])
        result = controller.project_status(active)
        assert result["status"] == "completed"
        assert result["submitted_at"] <= result["started_at"] <= result["finished_at"]
        assert controller.project_status(waiting[1])["status"] == "failed"
        assert controller.project_status(waiting[2])["status"] == "running"
        assert controller.project_status(new)["queue_position"] == 6

    import p3_host
    from p3_host import use_rollback_journal

    with TemporaryDirectory() as folder:
        checkpoint = Path(folder) / "state.sqlite"
        with patch.object(p3_host, "JOB_ROOT", Path(folder)):
            mount = {"Type": "bind", "Destination": "/large/jobs", "Source": folder}
            assert p3_host.owns_job_mount({"Mounts": [mount]})
            assert not p3_host.owns_job_mount({"Mounts": [dict(mount, Source=str(Path(folder) / "other"))]})
        writer = ("import os, sqlite3, sys; db=sqlite3.connect(sys.argv[1]); "
                  "db.execute('PRAGMA journal_mode=WAL'); db.execute('CREATE TABLE commits(step INTEGER)'); "
                  "db.execute('INSERT INTO commits VALUES(0)'); db.commit(); os._exit(0)")
        subprocess.run([sys.executable, "-c", writer, str(checkpoint)], check=True)
        assert checkpoint.with_suffix(".sqlite-wal").is_file()
        use_rollback_journal(checkpoint)
        with closing(sqlite3.connect(checkpoint)) as db:
            assert db.execute("PRAGMA journal_mode").fetchone() == ("delete",)
            assert db.execute("SELECT step FROM commits").fetchall() == [(0,)]
        assert not checkpoint.with_suffix(".sqlite-wal").exists()
