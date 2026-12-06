import hashlib
import json
import os
from pathlib import Path
import shutil
import ssl
import subprocess
import urllib.request

root = Path.home() / "project5"
cache = root / "cache"
env = dict(line.split("=", 1) for line in (root / "worker.env").read_text().splitlines())
url = env["PILOT_URL"]
context = ssl.create_default_context(cafile=root / "vm-test.crt")

def request(path):
    req = urllib.request.Request(url + path, headers={"Authorization": "Bearer " + env["PILOT_TOKEN"]})
    return urllib.request.urlopen(req, context=context, timeout=120)

def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()

def receive(remote, target, size, sha256):
    if target.exists() and target.stat().st_size == size and digest(target) == sha256:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with request("/artifact/" + remote) as src, temporary.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    if temporary.stat().st_size != size or digest(temporary) != sha256:
        raise ValueError(f"Artifact verification failed: {remote}")
    os.replace(temporary, target)

with request("/manifest") as reply:
    manifest = json.load(reply)
image = manifest["image"]
existing = subprocess.run(["docker", "inspect", "--type=image", "--format", "{{.Id}}", image["id"]],
                          capture_output=True, text=True)
if existing.returncode or existing.stdout.strip() != image["id"]:
    archive_sha256 = hashlib.sha256()
    transferred = 0
    with request("/artifact/worker.tar.gz") as source:
        with subprocess.Popen(["docker", "image", "load"], stdin=subprocess.PIPE) as loader:
            try:
                while chunk := source.read(1024 * 1024):
                    transferred += len(chunk)
                    archive_sha256.update(chunk)
                    loader.stdin.write(chunk)
            finally:
                loader.stdin.close()
            if loader.wait() != 0:
                raise RuntimeError("Docker rejected the streamed archive")
    if transferred != image["archive_bytes"] or archive_sha256.hexdigest() != image["archive_sha256"]:
        raise ValueError("Streamed archive differs from the pinned manifest")
    loaded = subprocess.check_output(["docker", "inspect", "--type=image", "--format", "{{.Id}}", image["id"]],
                                     text=True).strip()
    if loaded != image["id"]:
        raise ValueError("Loaded image differs from manifest")
for item in manifest["files"]:
    receive(item["path"], cache / item["path"], item["bytes"], item["sha256"])
print(json.dumps({"pass": True, "image": image["id"], "verified_static_files": len(manifest["files"])}))
