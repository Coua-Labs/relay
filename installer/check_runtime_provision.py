import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from assets import SetupError
import runtime_provision as provisioning


class Reply(io.BytesIO):
    status = 206

    def __init__(self, data, byte_range, total):
        super().__init__(data)
        self.headers = {"Content-Range": f"bytes {byte_range}/{total}"}

    def geturl(self):
        return "https://files.pythonhosted.org/example.whl"


class Source:
    def __init__(self, content):
        self.content = content
        self.requests = []

    def open(self, request, timeout):
        interval = request.get_header("Range").removeprefix("bytes=")
        start, end = map(int, interval.split("-"))
        self.requests.append(start)
        return Reply(self.content[start:end + 1], interval, len(self.content))


class DownloadTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.content = b"release-pinned wheel"
        self.wheel = {"name": "release-fixture", "file": "fixture.whl",
                      "url": "https://files.pythonhosted.org/example.whl",
                      "bytes": len(self.content), "sha256": hashlib.sha256(self.content).hexdigest()}

    def test_resume_and_reuse(self):
        (self.folder / "fixture.partial").write_bytes(self.content[:6])
        server = Source(self.content)
        provisioning.obtain_wheel(server, self.wheel, self.folder)
        self.assertEqual(server.requests, [6])
        provisioning.obtain_wheel(server, self.wheel, self.folder)
        self.assertEqual(server.requests, [6])

    def test_reject_corrupt_artifact_and_retry(self):
        corrupt = b"X" + self.content[1:]
        with self.assertRaisesRegex(SetupError, "SHA-256"):
            provisioning.obtain_wheel(Source(corrupt), self.wheel, self.folder)
        self.assertFalse((self.folder / "fixture.whl").exists())
        self.assertFalse((self.folder / "fixture.partial").exists())
        provisioning.obtain_wheel(Source(self.content), self.wheel, self.folder)
        self.assertTrue(provisioning.artifact_matches(self.folder / "fixture.whl", self.wheel))

    def test_validate_worker_source(self):
        definition = provisioning.spec()
        definition["modules"]["worker.py"] = "0" * 64
        with self.assertRaisesRegex(SetupError, "worker.py failed verification"):
            provisioning.build_inputs(self.folder, definition)

    def test_reject_wrong_image_before_gpu_check(self):
        definition = provisioning.spec()
        with patch("runtime_provision.Runtime") as factory:
            runtime = factory.return_value
            runtime.loaded.return_value = True
            runtime.verify_image.side_effect = SetupError("Docker image identity differs")
            with self.assertRaisesRegex(SetupError, "image identity"):
                provisioning.verify_environment(runtime, "sha256:" + "1" * 64, definition)
            runtime.call.assert_not_called()

    def test_spec_lists_each_historical_pin(self):
        root = Path(__file__).resolve().parent.parent
        expected = (root / "requirements.lock").read_text(encoding="utf-8").splitlines()
        definition = provisioning.spec()
        self.assertEqual([w["name"] + "==" + w["version"] for w in definition["wheels"]], expected)
        for wheel in definition["wheels"]:
            provisioning.check_url(wheel["url"])
            self.assertEqual(len(wheel["sha256"]), 64)
            self.assertGreater(wheel["bytes"], 0)


if __name__ == "__main__":
    unittest.main()
