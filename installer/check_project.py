"""Check inert source discovery and the job's original batch order."""
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpu_pool import text_rows
from project_job import stage
from project_scan import scan


with TemporaryDirectory() as location:
    root = Path(location)
    sentinel = root / "ran"
    (root / "first.py").write_text(
        "from transformers import Trainer as Workshop\n"
        f"open({str(sentinel)!r}, 'w').close()\n"
        "leader = Workshop()\nleader.train()\n", encoding="utf-8")
    (root / "second.py").write_text("import transformers as hf\ndemo = hf.Trainer()\ndemo.train()",
                                   encoding="utf-8")
    found = scan(root)
    assert {(x["location"], x["receiver"]) for x in found} == {("first.py", "leader"), ("second.py", "demo")}
    assert not sentinel.exists()
    notebook = root / "book.ipynb"
    notebook.write_text(json.dumps({"cells": [
        {"cell_type": "code", "source": ["from transformers import Trainer as T\n", "practice = T()"]},
        {"cell_type": "markdown", "source": "not code"},
        {"cell_type": "code", "source": "practice.train()"}
    ]}))
    assert scan(notebook)[0]["location"] == "Cell 3"
    rows = [{"tokens": [i, i+1], "labels": [-100, i+1]} for i in range(16)]
    submission = dict(batch=8, steps=2, rows=rows, learning_rate=.0002, frozen_sha256="a"*64,
                      initial=base64.b64encode(bytes(range(96))).decode())
    key = stage(root, submission)
    assert stage(root, submission) == key
    p = root / key / "data"
    host, guest = (json.loads((p / f"{name}.json").read_bytes()) for name in ("host", "guest"))
    order = [*host[:4], *guest[:4], *host[4:], *guest[4:]]
    assert [r["tokens"] for r in order] == [r["tokens"] for r in rows]

    contents = {
        "sample.txt": " first\n\n second\n",
        "sample.csv": "body\nfirst\nsecond\n",
        "sample.json": '[{"body": "first"}, {"body": "second"}]',
        "sample.jsonl": '{"body": "first"}\n{"body": "second"}\n',
    }
    for name, data in contents.items():
        source = root / name
        source.write_text(data, encoding="utf-8")
        assert text_rows(source, column="body", limit=1) == ["first"]
        assert text_rows(source, column="body") == ["first", "second"]
    assert text_rows([{"body": "first"}, {"body": "second"}], column="body") == ["first", "second"]
    assert stage(root, dict(submission, validation=rows[:2])) != key
    assert stage(root, dict(submission, model="HuggingFaceTB/SmolLM2-135M")) != key
