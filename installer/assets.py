"""Keep authenticated transfers and their verification independent of setup."""

import base64
import hashlib
import json
import os
from pathlib import Path
import re
import ssl
from events import check_cancel, emit
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPSHandler, HTTPRedirectHandler, ProxyHandler, Request, build_opener

GIB = 1024 ** 3


from project_job import SUPPORTED_BATCHES


class SetupError(Exception):
    pass


class RouteError(SetupError):
    pass


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified(path, size, digest):
    return path.is_file() and path.stat().st_size == size and sha(path) == digest


def origin(value, local=False):
    parts = urlsplit(value)
    loopback = parts.hostname in ("127.0.0.1", "localhost")
    if (parts.scheme != "https" and not (local and loopback and parts.scheme == "http")
            or not parts.hostname or parts.username or parts.password or parts.query
            or parts.fragment or parts.path not in ("", "/")
            or not re.fullmatch(r"[A-Za-z0-9.:-]+", parts.netloc)
            or (parts.port is not None and not 0 < parts.port < 65536)):
        raise ValueError("invalid origin")
    return value.rstrip("/")


def parse_invite(text, local=False):
    try:
        if not text.startswith(("relay:", "se315:")):
            raise ValueError
        payload = json.loads(base64.urlsafe_b64decode(text[6:] + "=" * (-len(text[6:]) % 4)))
        payload["url"] = origin(payload["url"], local)
        for key, pattern in (
            ("role", r"host|guest"), ("token", r"[A-Za-z0-9_-]{32,128}"),
            ("job", r"[a-f0-9]{24}"), ("image_id", r"sha256:[a-f0-9]{64}"),
        ):
            if not re.fullmatch(pattern, payload[key]):
                raise ValueError
        return payload
    except (ValueError, KeyError, TypeError, AttributeError):
        raise SetupError("Paste the complete private Relay invite supplied by the host.") from None


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Authority:
    def __init__(self, invite, ca=None, *, pin=False):
        self.invite = invite
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT) if ca and pin else ssl.create_default_context()
        if ca:
            try:
                context.load_verify_locations(cafile=str(ca))
            except OSError:
                raise SetupError("Select the PEM certificate provided privately by the host.") from None
        self.opener = build_opener(ProxyHandler({}), HTTPSHandler(context=context), NoRedirect())

    def open(self, route, offset=0, value=None, timeout=40):
        headers = {"Authorization": "Bearer " + self.invite["token"]}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        data = json.dumps(value).encode() if value is not None else None
        req = Request(self.invite["url"] + route, headers=headers, data=data)
        try:
            return self.opener.open(req, timeout=timeout)
        except HTTPError as exc:
            if route.startswith("/pairing/"):
                if exc.code == 410:
                    raise SetupError("This pairing link expired or was revoked. Ask the host for a new one.") from None
                if exc.code == 409:
                    raise SetupError("This guest slot is already enrolled. Reopen the enrolled app to resume.") from None
                if exc.code in (401, 403):
                    raise SetupError("This pairing link was rejected or replaced. Ask the host to copy the active link.") from None
                if exc.code == 404:
                    raise SetupError("This route reaches a different coordinator or an older job. Ask the host to check its private route.") from None
            message = {
                401: "Invite rejected. Ask the host for a fresh invite for this job.",
                403: "Access denied. Ask the host to confirm your role and device-share access.",
            }.get(exc.code, f"The host returned HTTP {exc.code}. Ask the host to check the session.")
            raise SetupError(message) from None
        except (URLError, OSError):
            raise RouteError("Cannot reach the private HTTPS session. Check the tunnel or Tailscale "
                             "sign-in and device share. For a private certificate, select the PEM from the host.") from None

    def json(self, route, value=None, *, timeout=40):
        with self.open(route, value=value, timeout=timeout) as response:
            return json.load(response)


def manifest_files(manifest, invite, runtime_spec=None):
    image = manifest["image"]
    training = manifest["training"]
    contract = training.get("workload_contract")
    generic = contract in ("causal-lora-v2", "torch-supervised-v1")
    if (manifest["job"] != invite["job"] or image["id"] != invite["image_id"]
            or image["platform"] != "linux/amd64" or manifest["schema"] < 2
            or training["precision"] != "fp32"
            or (not generic and (training["microbatch"] != 1
                                 or training["global_batch"] not in SUPPORTED_BATCHES))):
        raise SetupError("The host returned a different job, image, or training preset. Ask for a current invite.")
    if generic:
        from model_profiles import generic_recipe, model_identity

        try:
            validate = generic_recipe
            if contract == "torch-supervised-v1":
                from torch_recipe import recipe as validate
            validate(dict(training, batch=training["global_batch"], steps=training["max_steps"],
                          learning_rate=training["lr"]))
        except (ValueError, TypeError, KeyError) as error:
            raise SetupError("The host returned an invalid workload recipe.") from error
        if not re.fullmatch(r"[a-f0-9]{64}", training.get("worker_program", "")):
            raise SetupError("The host did not pin the generic worker program.")
    if runtime_spec:
        if image.get("archive_kind") != "upstream-runtime-v1" or image.get("runtime_spec_sha256") != runtime_spec:
            raise SetupError("The host used a different GPU runtime specification. Install the matching Relay release.")
        archive = None
    else:
        archive = dict(path="worker.tar.gz", bytes=image["archive_bytes"], sha256=image["archive_sha256"])
    files = manifest["files"]
    seen = set()
    for item in ([archive] if archive else []) + files:
        path = item["path"]
        allowed = (path in ("source.json", "worker.tar.gz")
                   or re.fullmatch(r"model/[A-Za-z0-9_-][A-Za-z0-9_.-]*", path))
        if (not allowed or path.lower() in seen or not re.fullmatch(r"[a-f0-9]{64}", item["sha256"])
                or not isinstance(item["bytes"], int) or item["bytes"] <= 0):
            raise SetupError("The host returned an invalid asset list. Ask the host to verify the release.")
        seen.add(path.lower())
    if generic:
        identity = model_identity({item["path"].removeprefix("model/"): (item["bytes"], item["sha256"])
                                   for item in files if item["path"].startswith("model/")})
        if identity != training.get("model_content_sha256"):
            raise SetupError("The host model file list differs from its pinned content identity.")
    return archive, files


def model_cache_key(manifest, files):
    """Return a deterministic, safe content-addressed folder name for immutable model assets."""
    training = manifest.get("training") or {}
    source = manifest.get("source") or {}
    raw_name = (training.get("model") or source.get("model")
                or training.get("workload") or "model")
    slug = re.sub(r"[^a-z0-9]+", "-", str(raw_name).lower()).strip("-")[:32] or "model"
    fingerprint_items = sorted(
        (item["path"], int(item["bytes"]), item["sha256"])
        for item in files
        if item["path"] == "source.json" or item["path"].startswith("model/")
    )
    payload = json.dumps({
        "model": raw_name,
        "revision": training.get("model_revision") or source.get("model_revision"),
        "content_sha256": training.get("model_content_sha256") or source.get("model_content_sha256"),
        "files": fingerprint_items,
    }, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"{slug}-{hashlib.sha256(payload).hexdigest()[:16]}"


def _unlink_if_shared_hardlink(path):
    """Never mutate a shared hardlink target during writable staging."""
    try:
        st = path.lstat()
    except FileNotFoundError:
        return
    if path.is_symlink() or st.st_nlink > 1:
        path.unlink()


def obtain(client, item, cache, preload=None, *, extra_preloads=()):
    check_cancel()
    relative, size, digest = item["path"], item["bytes"], item["sha256"]
    path = cache / relative
    partial = path.with_name(f"{path.name}.{digest}.part")
    preload_roots = [p for p in (preload, *extra_preloads) if p is not None]
    source = next((p / relative for p in preload_roots if verified(p / relative, size, digest)), None)
    root = cache.resolve()
    if (path.is_symlink() or not path.resolve().is_relative_to(root) or partial.is_symlink()
            or not partial.resolve().is_relative_to(root)):
        raise SetupError("Choose a cache where the asset and its partial download stay within the cache folder.")
    if verified(path, size, digest):
        emit(f"Reused {relative} ({size:,} bytes) at {path}", asset_done=relative, asset_size=size, asset_source="reused")
        return path, "reused", 0
    if relative == "worker.tar.gz" and source is not None:
        emit(f"Reused verified preload {relative} ({size:,} bytes) directly from {source}",
             asset_done=relative, asset_size=size, asset_source="preload")
        return source, "preload", 0
    path.parent.mkdir(parents=True, exist_ok=True)
    _unlink_if_shared_hardlink(partial)
    downloaded = 0
    if verified(partial, size, digest):
        action = "reused interrupted transfer"
    elif source is not None:
        import shutil
        staging = path.with_name(f"{path.name}.{digest}.{os.getpid()}.tmp")
        try:
            shutil.copyfile(source, staging)
            if not verified(staging, size, digest):
                raise SetupError(f"SHA-256 check failed for preloaded {relative}.")
            os.replace(staging, partial)
        except Exception:
            staging.unlink(missing_ok=True)
            raise
        action = "copied verified preload"
    else:
        offset = partial.stat().st_size if partial.is_file() else 0
        if offset >= size:
            partial.unlink()
            offset = 0
        emit(f"{relative} ({size:,} bytes) → {path}", stage="downloading", asset=relative,
             asset_size=size, asset_received=offset, destination=str(path))
        with client.open("/artifact/" + relative, offset=offset) as response:
            received = 0
            if offset and response.status == 206:
                if response.headers.get("Content-Range") != f"bytes {offset}-{size - 1}/{size}":
                    raise SetupError("The host returned the wrong download range. Ask the host to check the session.")
                received = offset
            elif response.status != 200:
                raise SetupError("The host returned an invalid download response.")
            if response.headers.get("Content-Length") != str(size - received):
                raise SetupError("The host returned a different asset size. Ask the host to verify the release.")
            action = "resumed" if received else "downloaded"
            if offset and not received:
                emit("This coordinator restarts partial files. Verified files are still reused.")
            emit(f"{action.capitalize()} transfer at {received:,}/{size:,} bytes.", asset_received=received)
            next_update = received
            with partial.open("ab" if received else "wb") as target:
                while chunk := response.read1(min(1024 ** 2, size - received)):
                    check_cancel()
                    target.write(chunk)
                    received += len(chunk)
                    downloaded += len(chunk)
                    if received >= next_update or received == size:
                        emit(f"  {received:,}/{size:,} bytes ({received / size:.0%})", asset_received=received)
                        next_update = received + 64 * 1024 ** 2
            if received != size:
                raise SetupError("Download interrupted. Retry the same invite to resume verified release assets.")
    if not verified(partial, size, digest):
        partial.unlink(missing_ok=True)
        raise SetupError(f"SHA-256 check failed for {relative}. Retry or ask the host to verify its copy.")
    try:
        os.replace(partial, path)
    except OSError:
        if verified(path, size, digest):
            partial.unlink(missing_ok=True)
        else:
            raise
    emit(f"{action.capitalize()} and verified {relative}.", asset_done=relative, asset_size=size, asset_source=action)
    return path, action, downloaded
