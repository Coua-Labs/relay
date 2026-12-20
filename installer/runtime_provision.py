"""Provision a release-pinned CUDA worker exclusively from official upstream artifacts."""
from errno import ENOSPC
import gzip
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

from assets import GIB, SetupError
from events import check_cancel, emit, interruptible_wait
from runtime import Runtime, app_lock, check_space, check_wsl_host_space, free_volume, output, run
from worker_release import add, blob_path, canonical, descriptor


HERE = Path(__file__).resolve().parent
SPEC_PATH = HERE / "runtime-spec.json"
BASE_HOSTS = {"download.pytorch.org", "download-r2.pytorch.org", "files.pythonhosted.org", "pypi.nvidia.com", "developer.download.nvidia.com"}
BLOCK = 1024 * 1024
RUNTIME_TAG = "relay-local-worker:cuda128-v1"
CACHE_LAYER_SPACE = 6 * GIB
DOCKER_SETUP_SPACE = 16 * GIB
DOCKER_STAGE_SPACE = 10 * GIB


def spec():
    return json.loads(SPEC_PATH.read_bytes())


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def artifact_matches(path, wheel):
    return path.is_file() and path.stat().st_size == wheel["bytes"] and sha256(path) == wheel["sha256"]


def check_url(url):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc not in BASE_HOSTS:
        raise SetupError("A runtime dependency URL is outside the approved HTTPS providers.")


class ApprovedRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def obtain_wheel(opener, wheel, folder):
    check_url(wheel["url"])
    filename = wheel["file"]
    if not re.fullmatch(r"[A-Za-z0-9_.+-]+[.]whl", filename):
        raise SetupError("Invalid wheel filename in the release specification.")
    target = folder / filename
    if artifact_matches(target, wheel):
        return
    partial = target.with_suffix(".partial")
    if target.is_symlink() or partial.is_symlink() or target.parent.resolve() != folder.resolve():
        raise SetupError("The wheel cache must stay within Relay's runtime directory.")
    if partial.is_file() and partial.stat().st_nlink != 1:
        raise SetupError("Remove the linked partial wheel from the Relay runtime cache and retry.")
    size = wheel["bytes"]
    for attempt in range(3):
        check_cancel()
        offset = partial.stat().st_size if partial.is_file() else 0
        if offset >= size:
            if artifact_matches(partial, wheel):
                partial.replace(target)
                return
            partial.unlink()
            offset = 0
        try:
            while offset < size:
                end = min(size, offset + 16 * BLOCK) - 1
                request = Request(wheel["url"], headers={
                    "Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity",
                    "User-Agent": "Relay-runtime/1",
                })
                with opener.open(request, timeout=25) as reply:
                    check_url(reply.geturl())
                    if reply.status == 206 and reply.headers.get("Content-Range") == f"bytes {offset}-{end}/{size}":
                        expected = end - offset + 1
                        mode = "ab"
                    elif reply.status == 200 and offset == 0 and reply.headers.get("Content-Length") == str(size):
                        expected = size
                        mode = "wb"
                    else:
                        raise SetupError(f"Upstream returned an unexpected byte range for {wheel['name']}.")
                    with partial.open(mode) as stream:
                        remaining = expected
                        while remaining:
                            check_cancel()
                            data = reply.read(min(remaining, BLOCK))
                            if not data:
                                raise OSError("incomplete download")
                            stream.write(data)
                            remaining -= len(data)
                        if reply.read(1):
                            raise SetupError("Upstream returned more data than the pinned wheel size.")
                offset = partial.stat().st_size
                emit(f"Downloading {wheel['name']} ({100 * offset // size}%)", stage="downloading")
            if not artifact_matches(partial, wheel):
                partial.unlink()
                raise SetupError(f"SHA-256 mismatch for {wheel['name']}. Retry to fetch a clean copy.")
            partial.replace(target)
            return
        except (OSError, HTTPException) as error:
            if getattr(error, "errno", None) == ENOSPC:
                raise SetupError("The Relay runtime cache ran out of space. Free disk space and retry the download.") from error
            if attempt == 2:
                raise SetupError(f"Could not download {wheel['name']}. Check your connection and retry.") from error
            interruptible_wait(attempt + 1)


def build_inputs(folder, specification):
    shutil.copyfile(SPEC_PATH, folder / SPEC_PATH.name)
    builder = HERE / "runtime_layer.py"
    candidates = [HERE, HERE.parent]
    builder_source = builder.read_text(encoding="utf-8").encode()
    if hashlib.sha256(builder_source).hexdigest() != specification["layer_builder_sha256"]:
        raise SetupError("The release's runtime layer builder failed verification.")
    (folder / builder.name).write_bytes(builder_source)
    for module, digest in specification["modules"].items():
        paths = [root / module for root in candidates]
        if module == "prepare.py":
            paths.append(HERE.parent / "scripts/experiments/prepare.py")
        source = next((path for path in paths if path.is_file()), None)
        if source is None:
            raise SetupError(f"Missing packaged worker module: {module}.")
        data = source.read_text(encoding="utf-8").encode()
        if hashlib.sha256(data).hexdigest() != digest:
            raise SetupError(f"The packaged worker module {module} failed verification.")
        (folder / module).write_bytes(data)


def build_layer(runtime, specification, inputs, wheels, layer):
    name = "relay-runtime-build-" + uuid4().hex
    command = [*runtime.command, "run", "--rm", "--name", name, "--network", "none", "--log-driver", "none", "--pull", "never",
               "--platform", specification["platform"], "--mount", f"type=bind,src={inputs},dst=/inputs,readonly",
               "--mount", f"type=bind,src={wheels},dst=/wheels,readonly", specification["base"],
               "python", "-I", "/inputs/runtime_layer.py"]
    with layer.open("wb") as data, layer.with_suffix(".log").open("w+b") as log:
        with subprocess.Popen(command, stdout=data, stderr=log) as process:
            try:
                while process.poll() is None:
                    interruptible_wait(.5)
                if process.returncode:
                    log.seek(max(0, log.seek(0, 2) - 4096))
                    reasons = log.read().decode(errors="replace").strip()
                    raise SetupError(f"The offline worker build failed. {reasons}")
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                    runtime.call("container", "rm", "-f", name, timeout=25)


def image_records(specification, layer):
    with gzip.open(layer, "rb") as raw:
        layer_id = "sha256:" + hashlib.file_digest(raw, "sha256").hexdigest()
    layer_desc = {"mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                  "digest": "sha256:" + sha256(layer), "size": layer.stat().st_size}
    config = canonical({
        "architecture":"amd64", "os":"linux",
        "config":{"Env":["PATH=/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin",
                         "PYTHONPATH=/opt/relay/site", "PYTHONDONTWRITEBYTECODE=1", "PYTHONUNBUFFERED=1",
                         "TOKENIZERS_PARALLELISM=false", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1",
                         "CUBLAS_WORKSPACE_CONFIG=:4096:8"],
                  "WorkingDir":"/app", "Cmd":["python","worker.py","--help"],
                  "Labels":{"org.opencontainers.image.title":"Relay locally provisioned CUDA worker"}},
        "rootfs":{"type":"layers", "diff_ids":[*specification["base_diff_ids"], layer_id]},
    })
    conf = descriptor("config.v1+json", config)
    manifest = canonical({"schemaVersion":2, "mediaType":"application/vnd.oci.image.manifest.v1+json",
                          "config":conf, "layers":[*specification["base_layers"], layer_desc]})
    image = descriptor("manifest.v1+json", manifest)
    return image, manifest, conf, config, layer_desc


class CancelReader:
    def __init__(self, stream, total=0):
        self.stream = stream
        self.total = total
        self.read_bytes = 0
        self.reported = -1

    def read(self, size):
        check_cancel()
        data = self.stream.read(size)
        self.read_bytes += len(data)
        if self.total:
            percent = 100 * self.read_bytes // self.total
            if percent // 5 > self.reported:
                self.reported = percent // 5
                emit(f"Importing the verified Docker layer ({percent}%)", stage="verifying")
        return data


def load_image(runtime, specification, layer, records):
    image, manifest, conf, config, layer_desc = records
    index = canonical({"schemaVersion":2,"mediaType":"application/vnd.oci.image.index.v1+json",
                       "manifests":[dict(image, platform={"os":"linux","architecture":"amd64"},
                                         annotations={"org.opencontainers.image.ref.name":RUNTIME_TAG,
                                                      "io.containerd.image.name":RUNTIME_TAG})]})
    remaining = {blob_path(record["digest"]) for record in specification["base_layers"]}
    with subprocess.Popen([*runtime.command, "image", "save", specification["base"]],
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as export, subprocess.Popen(
                        [*runtime.command, "image", "load"], stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as load:
        try:
            with tarfile.open(fileobj=load.stdin, mode="w|", format=tarfile.USTAR_FORMAT, bufsize=4 * BLOCK, copybufsize=4 * BLOCK) as archive:
                add(archive, "oci-layout", b'{"imageLayoutVersion":"1.0.0"}')
                add(archive, "index.json", index)
                add(archive, blob_path(image["digest"]), manifest)
                add(archive, blob_path(conf["digest"]), config)
                with tarfile.open(fileobj=export.stdout, mode="r|*") as base:
                    for entry in base:
                        check_cancel()
                        if entry.name in remaining:
                            archive.addfile(entry, CancelReader(base.extractfile(entry)))
                            remaining.remove(entry.name)
                if remaining:
                    raise SetupError("Docker did not export the official base's pinned layers.")
                entry = tarfile.TarInfo(blob_path(layer_desc["digest"]))
                entry.mode, entry.size = 0o644, layer_desc["size"]
                with layer.open("rb") as source:
                    archive.addfile(entry, CancelReader(source, entry.size))
            load.stdin.close()
            while load.poll() is None:
                interruptible_wait(.5)
            if export.wait() != 0 or load.returncode != 0:
                raise SetupError("Docker could not import the verified runtime. Check engine storage and retry.")
        except (OSError, tarfile.TarError) as error:
            raise SetupError("Docker failed while importing the verified runtime.") from error
        finally:
            for process in (export, load):
                if process.poll() is None:
                    process.terminate()


def verify_environment(runtime, image, specification):
    runtime.verify_image(image)
    expected = {w["name"].lower().replace("_", "-"): w["version"] for w in specification["wheels"]}
    program = (
        "from importlib.metadata import distributions; from pathlib import Path; import hashlib; "
        f"expected={expected!r}; modules={specification['modules']!r}; "
        "actual={d.metadata['Name'].lower().replace('_','-'):d.version "
        "for d in distributions(path=['/opt/relay/site'])}; "
        "assert actual==expected, 'Unexpected package inventory'; "
        "assert all(hashlib.sha256(Path('/app',p).read_bytes()).hexdigest()==h for p,h in modules.items()); "
        "import torch; x=torch.tensor([2.,3.],device='cuda'); "
        "assert torch.version.cuda=='12.8' and x.square().sum().item()==13; print('CUDA verified')"
    )
    result = runtime.call("run", "--rm", "--network", "none", "--pull", "never", *runtime.gpu_args,
                          image, "python", "-c", program, timeout=150)
    if result.returncode or output(result).splitlines()[-1:] != ["CUDA verified"]:
        raise SetupError("The runtime failed its pinned environment or CUDA execution check.")


def worker_id():
    return spec().get("image_id")


def spec_digest():
    return sha256(SPEC_PATH)


def status(directory=None):
    from runtime import local_engine
    image = worker_id()
    docker = local_engine()
    installed = image and docker and run(*docker, "image", "inspect", "--format", "{{.Id}} {{.Os}}/{{.Architecture}}", image,
                               timeout=5)
    present = bool(installed and output(installed) == image + " linux/amd64")
    ready = False
    if present and directory:
        try:
            ready = (directory / "runtime-v1" / "verified.json").read_text(encoding="utf-8") == spec_digest()
        except OSError:
            pass
    return {"installed": ready, "image_present": present, "image": image, "platform": "linux/amd64",
            "download_bytes": sum(w["bytes"] for w in spec()["wheels"])}


def finish(runtime, directory, definition):
    cache = directory / "runtime-v1"
    cache.mkdir(parents=True, exist_ok=True)
    marker = cache / "verified.json"
    emit("Testing the verified runtime on the GPU", stage="testing")
    verify_environment(runtime, definition["image_id"], definition)
    candidate = cache / ("verified-" + uuid4().hex + ".tmp")
    candidate.write_text(spec_digest(), encoding="utf-8")
    candidate.replace(marker)
    return status(directory)


def check_setup_space(runtime, cache, cache_required, engine_required, *, initial=False):
    if runtime.dxg:
        check_wsl_host_space(cache_required + engine_required)
    shared = free_volume(cache)[0] == free_volume(runtime.storage)[0]
    if not shared:
        check_space(cache, cache_required, "Relay runtime cache")
    physical_required = engine_required + (cache_required if shared else 0)
    if initial:
        runtime.import_space(physical_required, internal_required=DOCKER_SETUP_SPACE)
    else:
        check_space(runtime.storage, physical_required, "Docker storage volume for runtime setup")


def provision(directory, *, verify_only=False):
    definition = spec()
    image = definition.get("image_id")
    if not image:
        raise SetupError("This developer build has no verified GPU runtime image pin.")
    cache = directory / "runtime-v1"
    cache.mkdir(parents=True, exist_ok=True)
    with app_lock(cache / "provision.lock"):
        (cache / "verified.json").unlink(missing_ok=True)
        emit("Checking the system and NVIDIA GPU", stage="checking")
        runtime = Runtime(image, lambda **_: None, probe_base=definition["base"])
        if runtime.loaded(image):
            return finish(runtime, directory, definition)
        if verify_only:
            raise SetupError("Set up the pinned GPU runtime before verification.")
        if not runtime.containerd_store:
            raise SetupError("Enable Docker's containerd image store before provisioning.")
        wheel_dir = cache / "wheels"
        wheel_dir.mkdir(exist_ok=True)
        outstanding = sum(w["bytes"] for w in definition["wheels"]
                          if not artifact_matches(wheel_dir / w["file"], w))
        check_setup_space(runtime, cache, outstanding + CACHE_LAYER_SPACE, DOCKER_SETUP_SPACE, initial=True)
        opener = build_opener(ApprovedRedirect())
        for wheel in definition["wheels"]:
            obtain_wheel(opener, wheel, wheel_dir)
        if not runtime.loaded(definition["base"]):
            emit("Downloading the digest-pinned Python base from Docker Hub", stage="downloading")
            result = runtime.call("pull", "--platform", definition["platform"], definition["base"], timeout=240)
            if result.returncode:
                raise SetupError("Could not fetch the pinned Python base from Docker Hub.")
        check_setup_space(runtime, cache, CACHE_LAYER_SPACE, DOCKER_STAGE_SPACE)
        with TemporaryDirectory(dir=cache) as temporary:
            stage = Path(temporary)
            inputs = stage / "inputs"
            inputs.mkdir()
            build_inputs(inputs, definition)
            layer = stage / "worker.tar.gz"
            emit("Building the runtime from verified wheels", stage="building")
            build_layer(runtime, definition, inputs, wheel_dir, layer)
            emit("Verifying the runtime image digest", stage="verifying")
            records = image_records(definition, layer)
            if records[0]["digest"] != image:
                raise SetupError("The built worker image differs from the release pin.")
            if runtime.dxg:
                check_wsl_host_space(DOCKER_STAGE_SPACE)
            check_space(runtime.storage, DOCKER_STAGE_SPACE, "Docker storage volume for runtime import")
            load_image(runtime, definition, layer, records)
        return finish(runtime, directory, definition)
