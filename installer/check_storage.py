"""Verify cache cleanup only removes an idle app's matching archive."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from assets import SetupError
from storage_info import cleanup_archive, directory_bytes


with TemporaryDirectory() as folder:
    root = Path(folder)
    cache = root / "cache"
    cache.mkdir()
    archive = cache / "worker.tar.gz"
    archive.write_bytes(b"pinned worker")
    checkpoint = root / "state.sqlite"
    checkpoint.write_bytes(b"checkpoint")
    other = cache / "other.tar.gz"
    other.write_bytes(b"keep me")
    pin = {"archive_bytes": archive.stat().st_size, "archive_sha256": sha256(archive.read_bytes()).hexdigest()}
    before = directory_bytes(cache)

    for image_present, record in ((False, pin), (True, dict(pin, archive_sha256="0" * 64))):
        with patch("storage_info.pinned_image_loaded", return_value=image_present):
            try:
                cleanup_archive(root, "worker", record)
            except SetupError:
                pass
            else:
                raise AssertionError("Invalid cleanup was allowed.")
        assert archive.is_file()

    with patch("storage_info.pinned_image_loaded", return_value=True):
        assert cleanup_archive(root, "worker", pin) == pin["archive_bytes"]
    assert directory_bytes(cache) == before - pin["archive_bytes"]
    assert not archive.exists() and other.is_file() and checkpoint.is_file()
