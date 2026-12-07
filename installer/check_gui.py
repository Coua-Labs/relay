"""Check that a failed setup retry leaves a durable job available to resume."""

from contextlib import closing
import sqlite3
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gui import Controller
from se315 import save_json


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        root = Path(folder)
        assert not Controller(root).state()["can_resume"]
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
