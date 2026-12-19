"""Build/install the pinned shared runtime as an OCI layer over the existing base."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parent.parent
MODULES = ("session.py", "adaptive.py", "adaptive_worker.py", "scheduling.py", "input_bundle.py", "worker.py")
TAG = "se315-packaged-adaptive:3.1"
WORKER_SOURCE = "d75ae624f2ae09e1bf614dbadfdf0262076094ac"
WORKER_ID = "sha256:9cfa492a70ab7dfdae168bbedbf177fc2523920291ef5ab1fff064bb608624fa"
OCI = "application/vnd.oci.image."


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def descriptor(kind, data):
    return {"mediaType": OCI + kind, "digest": "sha256:" + sha(data), "size": len(data)}


def blob_path(digest):
    return "blobs/" + digest.replace(":", "/")


def add(archive, name, data):
    entry = tarfile.TarInfo(name)
    entry.size = len(data)
    entry.mode = 0o644
    archive.addfile(entry, io.BytesIO(data))


def base_manifest(archive, pin):
    with archive.open("rb") as source:
        if archive.stat().st_size != pin["archive_bytes"] or hashlib.file_digest(source, "sha256").hexdigest() != pin["archive_sha256"]:
            raise ValueError("The worker base archive differs from its pinned size or SHA-256.")
    records = {}
    with tarfile.open(archive, "r|gz") as source:
        for entry in source:
            if entry.isfile() and entry.size <= 128 * 1024 and entry.name.startswith("blobs/sha256/"):
                records[entry.name] = source.extractfile(entry).read()
    digest = pin["image_id"]
    while True:
        blob = records[blob_path(digest)]
        if sha(blob) != digest.removeprefix("sha256:"):
            raise ValueError("Unable to verify a base image descriptor.")
        manifest = json.loads(blob)
        if "layers" in manifest:
            return manifest, json.loads(records[blob_path(manifest["config"]["digest"])])
        digest = next(item["digest"] for item in manifest["manifests"]
                      if item.get("platform") == {"architecture": "amd64", "os": "linux"})


def build(archive, output):
    pin = json.loads((ROOT / "evidence/adaptive/image.json").read_bytes())
    manifest, config = base_manifest(archive, pin)
    layer = io.BytesIO()
    hashes = {}
    with tarfile.open(fileobj=layer, mode="w", format=tarfile.USTAR_FORMAT) as content:
        for name in MODULES:
            # Pairing overlays just the host coordinator. The shipped worker and legacy jobs keep their pin.
            code = subprocess.check_output(["git", "show", f"{WORKER_SOURCE}:{name}"], cwd=ROOT)
            hashes[name] = sha(code)
            add(content, "app/" + name, code)
    raw = layer.getvalue()
    packed = gzip.compress(raw, compresslevel=9, mtime=0)
    base_config_digest = manifest["config"]["digest"]
    config["rootfs"]["diff_ids"].append("sha256:" + sha(raw))
    config["history"].append({"created_by": "Install pinned SE-315 shared runtime 3.1"})
    config["config"].setdefault("Labels", {})["org.opencontainers.image.version"] = "se315-3.1"
    config_bytes = canonical(config)
    layer_desc = descriptor("layer.v1.tar+gzip", packed)
    config_desc = descriptor("config.v1+json", config_bytes)
    manifest = {"schemaVersion": 2, "mediaType": OCI + "manifest.v1+json",
                "config": config_desc, "layers": manifest["layers"] + [layer_desc]}
    manifest_bytes = canonical(manifest)
    target = descriptor("manifest.v1+json", manifest_bytes)
    if target["digest"] != WORKER_ID:
        raise ValueError("Rebuilt Feature 3.1 worker differs from the retained runtime pin.")
    index_desc = dict(target, annotations={"org.opencontainers.image.ref.name": TAG,
                                           "io.containerd.image.name": TAG})
    distribution = canonical({"schemaVersion": 2, "mediaType": OCI + "index.v1+json", "manifests": [index_desc]})
    output.mkdir(parents=True, exist_ok=True)
    delta = output / "worker-release.tar"
    with tarfile.open(delta, "w", format=tarfile.USTAR_FORMAT) as bundle:
        add(bundle, "index.json", distribution)
        add(bundle, "oci-layout", b'{"imageLayoutVersion":"1.0.0"}')
        add(bundle, blob_path(target["digest"]), manifest_bytes)
        add(bundle, blob_path(config_desc["digest"]), config_bytes)
        add(bundle, blob_path(layer_desc["digest"]), packed)
    record = {"image_id": target["digest"], "config_id": config_desc["digest"],
              "base_config_id": base_config_digest, "platform": "linux/amd64", "tag": TAG,
              "base_id": pin["image_id"], "delta_sha256": sha(delta.read_bytes()),
              "delta_bytes": delta.stat().st_size, "modules": hashes,
              "base_layers": [item["digest"] for item in manifest["layers"][:-1]]}
    (output / "worker-release.json").write_bytes(canonical(record) + b"\n")
    return record


def stream_image(docker, base_id, delta, layers):
    """Compose Docker's local base export and the release layer without a second archive."""
    expected = {blob_path(digest) for digest in layers}
    with subprocess.Popen([*docker, "image", "save", base_id], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as export, subprocess.Popen(
                              [*docker, "image", "load"], stdin=subprocess.PIPE,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as load:
        try:
            with tarfile.open(fileobj=load.stdin, mode="w|", format=tarfile.USTAR_FORMAT) as merged:
                with tarfile.open(delta, "r:") as overlay:
                    for entry in overlay:
                        merged.addfile(entry, overlay.extractfile(entry))
                with tarfile.open(fileobj=export.stdout, mode="r|*") as source:
                    for entry in source:
                        if entry.name in expected:
                            merged.addfile(entry, source.extractfile(entry))
                            expected.remove(entry.name)
            load.stdin.close()
            return not expected and export.wait() == 0 and load.wait() == 0
        finally:
            for process in (export, load):
                if process.poll() is None:
                    process.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.base_archive, args.out), indent=2))
