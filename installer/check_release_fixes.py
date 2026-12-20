"""Focused regression tests for Section 2 release fixes."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent.parent
INSTALLER = ROOT / "installer"
sys.path.insert(0, str(INSTALLER))
sys.path.insert(0, str(ROOT))

import assets
import build
import p3_host
import runtime
import relay_host


class FakeResponse:
    def __init__(self, data, status=200, offset=0):
        self._buf = io.BytesIO(data[offset:])
        self.status = status
        self.headers = {"Content-Length": str(len(data) - offset)}
        if offset and status == 206:
            self.headers["Content-Range"] = f"bytes {offset}-{len(data) - 1}/{len(data)}"

    def read1(self, n):
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class FakeClient:
    def __init__(self, files):
        self.files = files
        self.downloads = 0

    def open(self, route, offset=0, value=None, timeout=40):
        key = route.removeprefix("/artifact/")
        data = self.files[key]
        self.downloads += 1
        return FakeResponse(data, status=206 if offset else 200, offset=offset)


class ReleaseFixesTest(unittest.TestCase):
    def test_project_creates_the_docker_asset_mount_beside_custom_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(host_assets=root / "assets", jobs=root / "checkpoints",
                                   project=root / "submitted", noninteractive=True)
            assets_dir, _ = relay_host.host_source(args, {}, lambda **_: None)
            self.assertTrue(assets_dir.is_dir())
            self.assertTrue(args.jobs.is_dir())

    def test_canonical_worker_program_across_crlf_and_lf(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            lf_dir = base / "lf"
            crlf_dir = base / "crlf"
            lf_dir.mkdir()
            crlf_dir.mkdir()
            for name in p3_host.TUNING_FILES:
                text = (ROOT / name).read_text(encoding="utf-8")
                (lf_dir / name).write_bytes(text.encode("utf-8"))
                (crlf_dir / name).write_bytes(text.replace("\n", "\r\n").encode("utf-8"))

            # Simulate Windows ZIP from CRLF checkout and Linux TAR.GZ from LF checkout
            win_out = base / "win_extracted"
            lin_out = base / "lin_extracted"
            win_zip = base / "win.zip"
            with ZipFile(win_zip, "w", ZIP_DEFLATED) as zf:
                for name in p3_host.TUNING_FILES:
                    zf.writestr(name, build.canonical_bytes(crlf_dir / name))
            with ZipFile(win_zip, "r") as zf:
                zf.extractall(win_out)

            lin_tar = base / "lin.tar.gz"
            with tarfile.open(lin_tar, "w:gz") as tf:
                for name in p3_host.TUNING_FILES:
                    data = build.canonical_bytes(lf_dir / name)
                    ti = tarfile.TarInfo(name)
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))
            with tarfile.open(lin_tar, "r:gz") as tf:
                tf.extractall(lin_out)

            orig_root = p3_host.ROOT
            try:
                p3_host.ROOT = win_out
                h_win = p3_host.worker_program()
                p3_host.ROOT = lin_out
                h_lin = p3_host.worker_program()
            finally:
                p3_host.ROOT = orig_root
            self.assertEqual(h_win, h_lin)

    def test_classic_vs_containerd_image_store_detection(self):
        classic = {"Driver": "overlay2", "DriverStatus": [["Backing Filesystem", "extfs"]]}
        containerd = {"Driver": "overlayfs", "DriverStatus": [["driver-type", "io.containerd.snapshotter.v1"]]}
        self.assertFalse(runtime.uses_containerd_image_store(classic))
        self.assertTrue(runtime.uses_containerd_image_store(containerd))

        class FakeRuntime:
            containerd_store = False
            docker_driver = "overlay2"
            def loaded(self, image):
                return False

        with self.assertRaises(assets.SetupError) as ctx:
            relay_host.ensure_worker(FakeRuntime(), "sha256:" + "9" * 64)
        self.assertIn("containerd-snapshotter", str(ctx.exception))
        self.assertIn("does not modify Docker daemon settings automatically", str(ctx.exception))

    def test_cache_isolation_qwen_gpt2_custom_qwen_and_hardlink_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache"
            preload = root / "preload"
            cache.mkdir()
            preload.mkdir()

            def make_workload(model_name, rev, config_bytes, weight_bytes):
                files = [
                    {"path": "model/config.json", "bytes": len(config_bytes), "sha256": hashlib.sha256(config_bytes).hexdigest()},
                    {"path": "model/model.safetensors", "bytes": len(weight_bytes), "sha256": hashlib.sha256(weight_bytes).hexdigest()},
                    {"path": "source.json", "bytes": len(model_name.encode()), "sha256": hashlib.sha256(model_name.encode()).hexdigest()},
                ]
                manifest = {"training": {"model": model_name, "model_revision": rev}, "source": {"model": model_name}}
                blobs = {
                    "model/config.json": config_bytes,
                    "model/model.safetensors": weight_bytes,
                    "source.json": model_name.encode(),
                }
                return manifest, files, blobs

            qwen_m, qwen_f, qwen_b = make_workload("Qwen/Qwen2.5-0.5B", "rev-qwen", b'{"arch":"qwen"}', b"QWEN_WEIGHTS_BYTES")
            gpt2_m, gpt2_f, gpt2_b = make_workload("tiny-random-gpt2", "rev-gpt2", b'{"arch":"gpt2"}', b"GPT2_WEIGHTS_BYTES")
            cust_m, cust_f, cust_b = make_workload("custom-oscillator", "rev-cust", b'{"arch":"cust"}', b"CUST_WEIGHTS_BYTES")

            # Seed preload with Qwen config and hardlink a shared copy to verify no in-place mutation
            (preload / "model").mkdir(parents=True)
            (preload / "model/config.json").write_bytes(qwen_b["model/config.json"])
            shared_guard = root / "shared_guard_config.json"
            os.link(preload / "model/config.json", shared_guard)

            k_qwen = assets.model_cache_key(qwen_m, qwen_f)
            k_gpt2 = assets.model_cache_key(gpt2_m, gpt2_f)
            k_cust = assets.model_cache_key(cust_m, cust_f)
            self.assertEqual(len({k_qwen, k_gpt2, k_cust}), 3)

            def fetch(key, files, blobs, preload_dir=None):
                client = FakeClient(blobs)
                mdir = cache / "models" / key
                mdir.mkdir(parents=True, exist_ok=True)
                total_moved = 0
                for item in files:
                    _, _, moved = assets.obtain(client, item, mdir, preload_dir, extra_preloads=(cache,))
                    total_moved += moved
                return mdir, total_moved

            # Sequence: Qwen -> GPT-2 -> custom -> Qwen
            q_dir, _ = fetch(k_qwen, qwen_f, qwen_b, preload)
            g_dir, _ = fetch(k_gpt2, gpt2_f, gpt2_b)
            c_dir, _ = fetch(k_cust, cust_f, cust_b)
            q_dir2, moved_on_return = fetch(k_qwen, qwen_f, qwen_b, preload)

            self.assertEqual(q_dir, q_dir2)
            self.assertEqual(moved_on_return, 0)
            self.assertEqual((q_dir / "model/config.json").read_bytes(), qwen_b["model/config.json"])
            self.assertEqual((q_dir / "model/model.safetensors").read_bytes(), qwen_b["model/model.safetensors"])
            self.assertEqual((g_dir / "model/config.json").read_bytes(), gpt2_b["model/config.json"])
            self.assertEqual((c_dir / "model/config.json").read_bytes(), cust_b["model/config.json"])
            self.assertEqual(shared_guard.read_bytes(), qwen_b["model/config.json"])

    def test_ubuntu_script_supports_22_24_26_and_python311_discovery(self):
        script = (INSTALLER / "ubuntu.run.sh").read_text(encoding="utf-8")
        self.assertIn("22.04|24.04|26.04", script)
        self.assertIn("python3.13 python3.12 python3.11 python3", script)
        self.assertIn('exec "$py" -E -s -u "$base/releases/$release/gui.py" "$@"', script)
        self.assertIn('exec "$py" -E -s -u "$base/releases/$release/relay_host.py" "$@"', script)


if __name__ == "__main__":
    unittest.main()
