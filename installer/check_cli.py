"""Tests for the thin Relay CLI (installer/cli.py)."""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
INSTALLER = ROOT / "installer"
sys.path.insert(0, str(INSTALLER))
sys.path.insert(0, str(ROOT))

import cli


class CliTest(unittest.TestCase):
    def _run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with patch("sys.stdout", out), patch("sys.stderr", err):
            code = cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_runtime_post_uses_the_authenticated_controller_origin(self):
        base = "http://127.0.0.1:8080"
        client = cli.ControllerClient(Path("."))
        with patch.object(client, "_connect", return_value=(base, "fixture-key")), \
                patch.object(client.opener, "open") as opened:
            response = opened.return_value.__enter__.return_value
            response.read.return_value = b'{"busy": true}'
            self.assertTrue(client.json("/api/runtime", {"action": "setup"})["busy"])
            request = opened.call_args.args[0]
            self.assertEqual(request.get_method(), "POST")
            self.assertEqual(request.get_header("Origin"), base)
            self.assertEqual(request.get_header("X-se315-key"), "fixture-key")

    def test_global_options_survive_nested_commands(self):
        for args in (["--state-dir", "other", "--json", "jobs", "list"],
                     ["jobs", "list", "--state-dir", "other", "--json"]):
            parsed = cli.build_parser().parse_args(args)
            self.assertEqual(parsed.state_dir, Path("other"))
            self.assertTrue(parsed.json)

    def test_version_and_doctor(self):
        code, out, err = self._run_cli(["--version"])
        self.assertEqual(code, 0)
        self.assertIn("relay ", out)
        code, out, err = self._run_cli(["--version", "--json"])
        self.assertEqual(code, 0)
        self.assertIn("version", json.loads(out))

        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = self._run_cli(["doctor", "--state-dir", tmp, "--json"])
            self.assertEqual(code, 0)
            data = json.loads(out)
            self.assertTrue(data["python_ok"])
            self.assertFalse(data["controller"]["online"])

    def test_offline_controller_returns_exit_3(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = self._run_cli(["status", "--state-dir", tmp, "--json"])
            self.assertEqual(code, cli.EXIT_OFFLINE)
            self.assertEqual(out, "")
            self.assertIn("offline", err.lower())

    def test_declarative_config_validation(self):
        example = json.loads((INSTALLER / "examples/tabular_example.json").read_text(encoding="utf-8"))
        validated = cli.validate_declarative_config(example)
        self.assertEqual(validated["workload"], "tabular-mlp")

        for bad in (
            dict(example, command="rm -rf /"),
            dict(example, unknown_field=123),
            dict(example, workload="arbitrary-shell"),
            dict(example, batch_size=0),
            dict(example, learning_rate=-0.1),
            dict(example, schema_version=99),
        ):
            with self.assertRaises(ValueError):
                cli.validate_declarative_config(bad)

        with tempfile.TemporaryDirectory() as tmp:
            bad_file = Path(tmp) / "bad.json"
            bad_file.write_text(json.dumps(dict(example, command="echo hi")), encoding="utf-8")
            code, out, err = self._run_cli(["jobs", "submit", "--config", str(bad_file), "--state-dir", tmp])
            self.assertEqual(code, cli.EXIT_USAGE)
            self.assertIn("Forbidden", err)

    def test_redaction(self):
        raw = {
            "stage": "training",
            "key": "SUPER_SECRET_KEY",
            "token": "SUPER_SECRET_TOKEN",
            "nested": {"pairing_link": "relay-pair:abc123", "note": "use relay-pair:xyz999"},
        }
        clean = cli.redact(raw)
        dumped = json.dumps(clean)
        self.assertNotIn("SUPER_SECRET", dumped)
        self.assertNotIn("relay-pair:", dumped)
        self.assertEqual(clean["stage"], "training")

    def test_cancel_requires_confirmation(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = self._run_cli(["jobs", "cancel", "job-123", "--state-dir", tmp])
            self.assertEqual(code, cli.EXIT_USAGE)
            self.assertIn("--yes", err)

    def test_watch_ctrl_c_detaches_without_cancelling(self):
        class FakeClient:
            def __init__(self, *_):
                self.calls = 0
            def json(self, route, payload=None, **kw):
                self.calls += 1
                if self.calls == 1:
                    return {"status": "running", "step": 1, "maximum": 4}
                raise KeyboardInterrupt()

        with patch.object(cli, "ControllerClient", FakeClient):
            code, out, err = self._run_cli(["jobs", "watch", "job-123", "--interval", "0.01"])
            self.assertEqual(code, cli.EXIT_DETACHED)
            self.assertIn("job-123", out)
            self.assertIn("Detached", err)

    def test_live_controller_status_devices_list_show_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            # Seed one completed report so jobs list/show/export can be verified cleanly
            (state_dir / "reports.json").write_text(json.dumps({
                "job-demo-1": {
                    "id": "job-demo-1",
                    "model": "PyTorch/sequential",
                    "dataset": "Bundled tabular",
                    "status": "completed",
                    "started_at": 1700000000.0,
                    "finished_at": 1700000010.0,
                    "elapsed_seconds": 10.0,
                    "held_out_loss": 0.42,
                    "held_out_metrics": {"rmse": 0.65},
                }
            }), encoding="utf-8")
            env = dict(os.environ, PYTHONPATH=str(INSTALLER) + os.pathsep + str(ROOT))
            proc = subprocess.Popen(
                [sys.executable, "-u", str(INSTALLER / "gui.py"), "--serve", "--state-dir", str(state_dir)],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            try:
                disc = state_dir / "gui-service.json"
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline and not disc.is_file():
                    time.sleep(0.2)
                self.assertTrue(disc.is_file(), "Controller failed to start")
                info = json.loads(disc.read_text(encoding="utf-8"))

                code, out, err = self._run_cli(["status", "--state-dir", str(state_dir), "--json"])
                self.assertEqual(code, 0, err)
                self.assertNotIn(info["key"], out)
                st = json.loads(out)
                self.assertIn("history", st)

                code, out, err = self._run_cli(["devices", "--state-dir", str(state_dir), "--json"])
                self.assertEqual(code, 0, err)
                self.assertIsInstance(json.loads(out), list)

                code, out, err = self._run_cli(["jobs", "list", "--state-dir", str(state_dir), "--json"])
                self.assertEqual(code, 0, err)
                jobs = json.loads(out)
                self.assertTrue(any(j["id"] == "job-demo-1" for j in jobs))

                code, out, err = self._run_cli(["jobs", "show", "job-demo-1", "--state-dir", str(state_dir), "--json"])
                self.assertEqual(code, 0, err)
                shown = json.loads(out)
                self.assertEqual(shown["report"]["id"], "job-demo-1")

                export_path = state_dir / "exported.json"
                code, out, err = self._run_cli(["jobs", "export", "job-demo-1", "--format", "json", "--out", str(export_path), "--state-dir", str(state_dir)])
                self.assertEqual(code, 0, err)
                exported = json.loads(export_path.read_text(encoding="utf-8"))
                self.assertEqual(exported["id"], "job-demo-1")
                self.assertNotIn(info["key"], export_path.read_text(encoding="utf-8"))
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()
                time.sleep(0.2)


if __name__ == "__main__":
    unittest.main()
