from errno import ENOSPC
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from assets import SetupError, manifest_files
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

    def test_disk_full_reports_storage_instead_of_retrying_network(self):
        server = Source(self.content)
        with patch.object(Path, "open", side_effect=OSError(ENOSPC, "disk full")):
            with self.assertRaisesRegex(SetupError, "runtime cache ran out of space"):
                provisioning.obtain_wheel(server, self.wheel, self.folder)
        self.assertEqual(server.requests, [0])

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

    def test_storage_failure_precedes_download(self):
        definition = dict(provisioning.spec(), image_id="sha256:" + "1" * 64)
        with patch.object(provisioning, "spec", return_value=definition), \
                patch.object(provisioning, "Runtime") as factory, \
                patch.object(provisioning, "obtain_wheel") as download:
            runtime = factory.return_value
            runtime.loaded.return_value = False
            runtime.containerd_store = True
            runtime.dxg = False
            runtime.storage = self.folder
            runtime.import_space.side_effect = SetupError("Insufficient disk space")
            with self.assertRaisesRegex(SetupError, "Insufficient disk space"):
                provisioning.provision(self.folder)
            download.assert_not_called()

    def test_wsl_checks_the_backing_windows_volume(self):
        definition = dict(provisioning.spec(), image_id="sha256:" + "1" * 64)
        with patch.object(provisioning, "spec", return_value=definition), \
                patch.object(provisioning, "Runtime") as factory, \
                patch("runtime.wsl_host_free", return_value=20 * provisioning.GIB), \
                patch.object(provisioning, "obtain_wheel") as download:
            runtime = factory.return_value
            runtime.loaded.return_value = False
            runtime.containerd_store = True
            runtime.dxg = True
            runtime.storage = self.folder
            with self.assertRaisesRegex(SetupError, "Windows drive backing WSL"):
                provisioning.provision(self.folder)
            download.assert_not_called()

    def test_wsl_checks_physical_free_space_again_before_import(self):
        definition = dict(provisioning.spec(), wheels=[])
        image = definition["image_id"]
        with patch.object(provisioning, "spec", return_value=definition), \
                patch.object(provisioning, "Runtime") as factory, \
                patch("runtime.wsl_host_free", side_effect=[26 * provisioning.GIB, 22 * provisioning.GIB, 2 * provisioning.GIB]), \
                patch.object(provisioning, "check_space"), \
                patch.object(provisioning, "build_layer") as build, \
                patch.object(provisioning, "image_records", return_value=({"digest": image},)), \
                patch.object(provisioning, "load_image") as load:
            runtime = factory.return_value
            runtime.loaded.side_effect = lambda candidate: candidate != image
            runtime.containerd_store = True
            runtime.dxg = True
            runtime.storage = self.folder
            with self.assertRaisesRegex(SetupError, "8.00 GiB on the Windows drive backing WSL"):
                provisioning.provision(self.folder)
            build.assert_called_once()
            load.assert_not_called()

    def test_failed_probe_invalidates_existing_readiness(self):
        definition = dict(provisioning.spec(), image_id="sha256:" + "1" * 64)
        runtime_folder = self.folder / "runtime-v1"
        runtime_folder.mkdir()
        marker = runtime_folder / "verified.json"
        marker.write_text(provisioning.spec_digest(), encoding="utf-8")
        with patch.object(provisioning, "spec", return_value=definition), \
                patch.object(provisioning, "Runtime", side_effect=SetupError("GPU probe failed")):
            with self.assertRaisesRegex(SetupError, "GPU probe failed"):
                provisioning.provision(self.folder, verify_only=True)
        self.assertFalse(marker.exists())

    def test_provisioned_guest_binds_host_specification(self):
        image = "sha256:" + "1" * 64
        build = "2" * 64
        invite = {"job": "sample", "image_id": image}
        manifest = {"job": "sample", "schema": 2, "files": [],
                    "training": {"precision": "fp32", "microbatch": 1, "global_batch": 32},
                    "image": {"id": image, "platform": "linux/amd64",
                              "archive_kind": "upstream-runtime-v1", "runtime_spec_sha256": build}}
        self.assertEqual(manifest_files(manifest, invite, build), (None, []))
        with self.assertRaisesRegex(SetupError, "different GPU runtime specification"):
            manifest_files(manifest, invite, "3" * 64)

    def test_spec_lists_each_historical_pin(self):
        root = Path(__file__).resolve().parent.parent
        expected = (root / "requirements.lock").read_text(encoding="utf-8").splitlines()
        definition = provisioning.spec()
        self.assertEqual([w["name"] + "==" + w["version"] for w in definition["wheels"]],
                         [*expected, "setuptools==65.5.1"])
        for wheel in definition["wheels"]:
            provisioning.check_url(wheel["url"])
            self.assertEqual(len(wheel["sha256"]), 64)
            self.assertGreater(wheel["bytes"], 0)


if __name__ == "__main__":
    unittest.main()
