"""Build the two downloads from an explicit list of launcher and preset files."""

import argparse
import base64
import gzip
import hashlib
import json
from io import BytesIO
import os
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile
import worker_release

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "installer"
VERSION = "0.7.1"
PYTHON_URL = "https://www.python.org/ftp/python/3.13.12/python-3.13.12-embed-amd64.zip"
PYTHON_SHA256 = "76f238f606250c87c6beac75dccd35ee99070a13490555936abb6cb64ecce3d0"
FILES = {
    **{name: HERE / name for name in ("assets.py", "relay_paths.py", "runtime.py", "relay_host.py", "cli.py", "events.py",
                                     "gui.py", "app.html", "app.css", "app.js", "worker_release.py", "pair_client.py",
                                     "project_job.py", "project_scan.py", "reporting.py", "storage_info.py", "health_monitor.py", "checkpoint_backup.py",
                                     "runtime_provision.py", "runtime_layer.py", "runtime-spec.json")},
    "prepare.py": ROOT / "scripts/experiments/prepare.py",
    "input_bundle.py": ROOT / "input_bundle.py",
    **{name: ROOT / name for name in ("p3_host.py", "session.py", "pairing.py", "train_on_pc.py", "adaptive.py",
                                     "execution.py", "elastic.py", "scheduling.py", "model_profiles.py", "evidence/manifest.json",
                                     "worker.py", "adaptive_worker.py", "worker_tuning.py", "train.py", "pytorch_workload.py", "torch_recipe.py",
                                     "evidence/adaptive/image.json", "evidence/adaptive/batch2048/training-manifest.json")},
}


TEXT_SUFFIXES = {".py", ".json", ".html", ".css", ".js", ".sh", ".md", ".txt", ".cfg", ".toml"}


def canonical_bytes(path):
    if path.suffix.lower() in TEXT_SUFFIXES:
        return path.read_text(encoding="utf-8").encode("utf-8")
    return path.read_bytes()


def build_client(folder):
    info = f"relay_training-{VERSION}.dist-info"
    output = folder / f"relay_training-{VERSION}-py3-none-any.whl"
    files = {
        "relay.py": canonical_bytes(HERE / "relay.py"),
        "relay_paths.py": canonical_bytes(HERE / "relay_paths.py"),
        "gpu_pool.py": canonical_bytes(HERE / "gpu_pool.py"),
        "relay_cli.py": canonical_bytes(HERE / "cli.py"),
        "project_scan.py": canonical_bytes(HERE / "project_scan.py"),
        "pytorch_client.py": canonical_bytes(ROOT / "pytorch_client.py"),
        "torch_recipe.py": canonical_bytes(ROOT / "torch_recipe.py"),
        "model_profiles.py": canonical_bytes(ROOT / "model_profiles.py"),
        info + "/METADATA": f"Metadata-Version: 2.1\nName: relay-training\nVersion: {VERSION}\nRequires-Python: >=3.11\n".encode(),
        info + "/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        info + "/entry_points.txt": b"[console_scripts]\nrelay = relay_cli:main\n",
    }
    records = []
    with ZipFile(output, "w", ZIP_DEFLATED) as wheel:
        for name, data in files.items():
            wheel.writestr(name, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            records.append(f"{name},sha256={digest},{len(data)}")
        wheel.writestr(info + "/RECORD", "\n".join([*records, info + "/RECORD,,", ""]))
    return output


def build_linux(output, files):
    with output.open("wb") as file:
        file.write((HERE / "ubuntu.run.sh").read_text(encoding="utf-8").encode())
        with gzip.GzipFile(fileobj=file, mode="wb", mtime=0) as compressed, tarfile.open(fileobj=compressed, mode="w") as archive:
            for name, path in files.items():
                data = canonical_bytes(path)
                item = tarfile.TarInfo(name)
                item.size, item.mode = len(data), 0o600
                archive.addfile(item, BytesIO(data))
    output.chmod(0o755)


def build_windows(output, python_zip, files):
    if python_zip:
        embedded = python_zip.read_bytes()
    else:
        with urlopen(PYTHON_URL, timeout=60) as response:
            embedded = response.read()
    if hashlib.sha256(embedded).hexdigest() != PYTHON_SHA256:
        raise ValueError("The official embeddable Python archive failed its pinned SHA-256 check.")
    csc = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    with TemporaryDirectory() as temporary:
        payload = Path(temporary) / "payload.zip"
        with ZipFile(payload, "w", ZIP_DEFLATED) as archive, ZipFile(BytesIO(embedded)) as python:
            for name, path in files.items():
                archive.writestr(name, canonical_bytes(path))
            for name in python.namelist():
                data = python.read(name)
                if name.endswith("._pth"):
                    data += b"\r\n..\r\n"
                archive.writestr("python/" + name, data)
        subprocess.run([str(csc), "/nologo", "/optimize+", "/platform:anycpu", "/target:winexe",
                        "/reference:System.IO.Compression.dll", "/reference:System.IO.Compression.FileSystem.dll",
                        "/reference:Microsoft.CSharp.dll", "/reference:System.Windows.Forms.dll", f"/resource:{payload},payload.zip",
                        f"/out:{output}", str(HERE / "Launcher.cs")], check=True)


LEGACY_INSTALLER = "https://github.com/Coua-Labs/relay/releases/download/v0.7.0/Relay-Ubuntu-x64.run"
LEGACY_INSTALLER_SHA256 = "c062ca9dae5d61604ed13ce7d8d387d38284d13c92b1bb1a45de4ba3c3eeeafe"


def legacy_worker(base, installer, output):
    if base:
        return worker_release.build(base, output)
    if installer:
        data = installer.read_bytes()
    else:
        with urlopen(LEGACY_INSTALLER, timeout=60) as response:
            data = response.read(191890)
    if hashlib.sha256(data).hexdigest() != LEGACY_INSTALLER_SHA256:
        raise ValueError("The public v0.7.0 installer failed its SHA-256 check.")
    payload = data.split(b"\n__RELAY_PAYLOAD__\n", 1)[1]
    with tarfile.open(fileobj=BytesIO(payload), mode="r:gz") as archive:
        for name in ("worker-release.json", "worker-release.tar"):
            (output / name).write_bytes(archive.extractfile(name).read())
    record = json.loads((output / "worker-release.json").read_bytes())
    if record["image_id"] != worker_release.WORKER_ID:
        raise ValueError("The legacy worker no longer matches the retained runtime pin.")
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--python-zip", type=Path)
    legacy = parser.add_mutually_exclusive_group()
    legacy.add_argument("--base-archive", type=Path)
    legacy.add_argument("--legacy-installer", type=Path)
    parser.add_argument("--linux-only", action="store_true")
    args = parser.parse_args()
    definition = json.loads((HERE / "runtime-spec.json").read_bytes())
    if not definition.get("image_id"):
        parser.error("A verified reproducible image digest is required before packaging.")
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as temporary:
        built = Path(temporary)
        record = legacy_worker(args.base_archive, args.legacy_installer, built)
        print("Pinned shared worker " + record["image_id"])
        release = {"version": VERSION, "notebook_version": VERSION, "worker_image": record["image_id"],
                   "worker_tag": record["tag"], "provisioned_worker_image": definition["image_id"]}
        (built / "release.json").write_text(json.dumps(release, indent=2) + "\n", encoding="utf-8")
        files = {**FILES, **{name: built / name for name in ("worker-release.tar", "worker-release.json", "release.json")}}
        linux = folder / "Relay-Ubuntu-x64.run"
        build_linux(linux, files)
        artifacts = [linux, build_client(folder)]
        if not args.linux_only:
            windows = folder / "Relay-Setup.exe"
            build_windows(windows, args.python_zip, files)
            artifacts.append(windows)
    report = []
    for path in artifacts:
        report.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
        print(f"{path} ({path.stat().st_size:,} bytes)")
    (folder / "SHA256SUMS.txt").write_text("\n".join(report) + "\n", encoding="ascii")
    print("\n".join(report))


if __name__ == "__main__":
    main()
