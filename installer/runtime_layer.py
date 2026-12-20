"""Build a canonical worker layer inside the pinned Linux Python base."""
import gzip
import hashlib
from importlib.metadata import distributions
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def name(value):
    return value.lower().replace("_", "-")


def main():
    inputs = Path("/inputs")
    wheels = Path("/wheels")
    root = Path("/tmp/relay-runtime")
    site = root / "opt/relay/site"
    app = root / "app"
    app.mkdir(parents=True)
    spec = json.loads((inputs / "runtime-spec.json").read_bytes())
    requirements = root / "requirements.txt"
    pins = []
    for wheel in spec["wheels"]:
        path = wheels / wheel["file"]
        if path.stat().st_size != wheel["bytes"] or sha256(path) != wheel["sha256"]:
            raise ValueError(f"Wheel integrity check failed: {wheel['name']}")
        pins.append(f"{wheel['name']}=={wheel['version']} --hash=sha256:{wheel['sha256']}")
    requirements.write_text("\n".join(pins) + "\n", encoding="ascii")
    subprocess.run([
        sys.executable, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check", "install",
        "--no-cache-dir", "--no-index", "--only-binary=:all:", "--ignore-installed", "--require-hashes",
        "--no-compile", "--find-links", str(wheels), "--target", str(site), "-r", str(requirements),
    ], check=True, stdout=sys.stderr)
    required = {name(w["name"]): w["version"] for w in spec["wheels"]}
    installed = {name(d.metadata["Name"]): d.version for d in distributions(path=[str(site)])}
    if installed != required:
        raise ValueError("The installed wheel inventory differs from the pinned specification.")
    for module, expected in spec["modules"].items():
        source = inputs / module
        if sha256(source) != expected:
            raise ValueError(f"Worker source changed: {module}")
        shutil.copyfile(source, app / module)

    # A fixed archive order and metadata remove host filesystem and clock inputs.
    with gzip.GzipFile(filename="", mode="wb", compresslevel=1, fileobj=sys.stdout.buffer, mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w|", format=tarfile.GNU_FORMAT) as layer:
            entries = sorted([*site.rglob("*"), *app.rglob("*"), app], key=lambda path: path.as_posix())
            for path in entries:
                member = layer.gettarinfo(str(path), str(path.relative_to(root)))
                if not (member.isfile() or member.isdir()):
                    raise ValueError(f"Unexpected installed entry type: {member.name}")
                member.uid = member.gid = member.mtime = 0
                member.uname = member.gname = ""
                member.mode = 0o755 if member.isdir() or member.mode & 0o111 else 0o644
                if member.isfile():
                    with path.open("rb") as source:
                        layer.addfile(member, source)
                else:
                    layer.addfile(member)


if __name__ == "__main__":
    main()
