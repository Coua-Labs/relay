"""Runnable regression check for interrupted and reused pinned assets."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from assets import obtain


class AssetReply(BytesIO):
    def __init__(self, data, offset):
        super().__init__(data[offset:])
        self.status = 206
        self.headers = {"Content-Length": str(len(data) - offset),
                        "Content-Range": f"bytes {offset}-{len(data) - 1}/{len(data)}"}


class TestAuthority:
    def __init__(self, data):
        self.data = data
        self.offsets = []

    def open(self, route, offset=0):
        assert route == "/artifact/model/test"
        self.offsets.append(offset)
        return AssetReply(self.data, offset)


if __name__ == "__main__":
    data = b"pinned model asset"
    digest = sha256(data).hexdigest()
    item = {"path": "model/test", "bytes": len(data), "sha256": digest}
    authority = TestAuthority(data)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "model").mkdir()
        (root / "model" / f"test.{digest}.part").write_bytes(data[:5])
        path, action, network = obtain(authority, item, root)
        assert path.read_bytes() == data and action == "resumed" and network == len(data) - 5
        assert obtain(authority, item, root) == (path, "reused", 0)
        assert authority.offsets == [5]
