
"""Read-only setup checks and bounded cleanup of the app-owned guest archive."""

import ctypes
import json
import os
from pathlib import Path
import platform
import shutil
import time

from assets import GIB, SetupError, verified
from runtime import (GPU_MIN_MIB, PROGRAM_FILES, WINDOWS, free_volume, gpu_samples, output, run,
                     storage_path, uses_containerd_image_store)


def docker_command():
    path = shutil.which("docker")
    if not path and WINDOWS:
        candidate = PROGRAM_FILES / "Docker/Docker/resources/bin/docker.exe"
        if candidate.is_file():
            path = str(candidate)
    return path


def pinned_image_loaded(command, image):
    return bool(command and image and output(run(command, "image", "inspect", "--format", "{{.Id}}", image,
                                                 timeout=4)) == image)


def available_ram():
    if not WINDOWS:
        pages, page_size = os.sysconf("SC_AVPHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        return pages * page_size if min(pages, page_size) > 0 else None
    values = (ctypes.c_ulonglong * 8)()
    values[0] = ctypes.sizeof(values)
    return values[2] if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(values)) else None


def directory_bytes(root):
    if root is None or not root.is_dir():
        return 0
    root = root.resolve()
    total = 0
    for current, folders, files in os.walk(root, followlinks=False):
        parents = Path(current)
        folders[:] = [name for name in folders if not (parents / name).is_symlink()
                      and (parents / name).resolve().is_relative_to(root)]
        for name in files:
            file = parents / name
            try:
                if not file.is_symlink():
                    total += file.stat().st_size
            except OSError:
                continue
    return total


def inventory(directory, app_root, assets, jobs, image, base):
    cli = docker_command()
    info = None
    if cli:
        result = run(cli, "info", "--format", "{{json .}}", timeout=5)
        if result.returncode == 0:
            info = json.loads(output(result))
    command = cli if info else None
    loaded = pinned_image_loaded(command, image)
    image_size = None
    if loaded:
        size = output(run(command, "image", "inspect", "--format", "{{.Size}}", image, timeout=4))
        image_size = int(size) if size.isdecimal() else None
    gpu = gpu_samples()
    linux = platform.freedesktop_os_release() if not WINDOWS else {}
    supported = platform.machine().lower() in ("amd64", "x86_64") and (
        WINDOWS or (linux.get("ID") == "ubuntu" and linux.get("VERSION_ID") in ("22.04", "24.04", "26.04")))
    docker_free = None
    if info:
        try:
            docker_free = free_volume(storage_path(info))[1]
        except SetupError:
            pass
    default_guest_cache = directory / "cache"
    helper_archive = default_guest_cache / "worker.tar.gz"
    partials = (path for path in default_guest_cache.glob("worker.tar.gz.*.part")
                if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(directory.resolve()))
    owned_archive = helper_archive if helper_archive.resolve().is_relative_to(directory.resolve()) else None
    reclaim = (base["archive_bytes"] if loaded and owned_archive and owned_archive.is_file()
               and not owned_archive.is_symlink() and owned_archive.stat().st_size == base["archive_bytes"] else 0)
    containerd_ok = uses_containerd_image_store(info) if info else True
    widgets = {
        "Operating system": ("Supported" if supported else "Use Windows x64 or Ubuntu 22.04/24.04/26.04 x86-64."),
        "NVIDIA GPU": ", ".join(f"{d['name']} ({d['total_mib']} MiB, driver {d['driver']})" for d in gpu)
        if gpu else "No NVIDIA GPU reported. Install or update the NVIDIA driver.",
        "GPU capacity": "GPU capacity detected" if any((d["total_mib"] or 0) >= GPU_MIN_MIB for d in gpu)
        else f"The current runtime expects an NVIDIA GPU with at least {GPU_MIN_MIB / 1024:g} GiB VRAM.",
        "Docker": (("Docker " + info["ServerVersion"]
                    + ("" if containerd_ok else " (classic image store — enable containerd-snapshotter for pinned OCI images)"))
                   if info and info.get("OSType") == "linux"
                   else "Start local Docker with Linux containers." if cli
                   else "Open a training role to set up Docker."),
        "CUDA in Docker": "Checked when a training or lending role starts.",
        "Private network": "Checked when you open a shared session or verify a pairing link.",
        "Pinned runtime": "Reusable now" if loaded else "The first run needs a verified worker archive.",
    }
    disk = {
        "Available system RAM": available_ram(),
        "Available app disk space": free_volume(directory)[1],
        "Available Docker disk space": docker_free,
        "Cold import host space budget": 20 * GIB,
        "Cold import engine space budget": 14 * GIB,
        "Runtime archive download": base["archive_bytes"],
        "Runtime bytes to download for this computer": 0 if loaded else base["archive_bytes"],
        "Pinned Docker image size": image_size,
        "App payload": directory_bytes(app_root),
        "Guest model cache": (directory_bytes(default_guest_cache / "model")
                              + directory_bytes(default_guest_cache / "models")),
        "Guest downloaded worker archive": helper_archive.stat().st_size if owned_archive and owned_archive.is_file() else 0,
        "Temporary worker downloads": sum(path.stat().st_size for path in partials),
        "Host models": sum(directory_bytes(assets / folder / "model") for folder in ("qwen", "smollm2")) if assets else 0,
        "Host reference dataset": directory_bytes(assets / "qwen/data") if assets else 0,
        "Notebook submissions": directory_bytes(directory / "submissions"),
        "Checkpoint jobs and exports": directory_bytes(jobs),
        "Reclaimable verified archive": reclaim,
    }
    return {"checks": widgets, "storage": disk, "reclaimable": reclaim, "checked_at": time.time()}


def cleanup_archive(directory, image, base):
    cache = directory / "cache"
    archive = cache / "worker.tar.gz"
    if archive.is_symlink() or not archive.resolve().is_relative_to(directory.resolve()):
        raise SetupError("Use the default application cache without symbolic links to clean it.")
    if not pinned_image_loaded(docker_command(), image):
        raise SetupError("The pinned Docker image must be available before removing its cached archive.")
    if not verified(archive, base["archive_bytes"], base["archive_sha256"]):
        raise SetupError("The default cache has no matching verified worker archive to remove.")
    archive.unlink()
    return base["archive_bytes"]
