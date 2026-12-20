"""Discover the active engine and provision only missing platform prerequisites."""

import base64
from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import time
import webbrowser

from assets import GIB, SetupError
from events import check_cancel, emit, graphical

WINDOWS = os.name == "nt"
NVIDIA_DRIVERS = "https://www.nvidia.com/Download/index.aspx"
PROGRAM_FILES = Path(os.environ.get("ProgramFiles", "C:/Program Files"))
DXG = Path("/dev/dxg")
WSL_LIB = Path("/usr/lib/wsl/lib")
APPSANDBOX_LIB = Path("/opt/appsandbox/wsl-deps")


@contextmanager
def app_lock(path):
    with path.open("ab") as lock:
        try:
            if WINDOWS:
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SetupError("Relay is already open with this setup or cache. Use its existing window.") from None
        yield


def run(*args, timeout=45):
    try:
        return subprocess.run(args, capture_output=True, timeout=timeout)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return subprocess.CompletedProcess(args, 127, b"", b"")


def output(result):
    data = result.stdout
    return data.decode("utf-16-le" if b"\0" in data else "utf-8-sig", errors="replace").strip()


def require(*args, message):
    check_cancel()
    if graphical() and args[0] == "sudo" and run("sudo", "-n", "true").returncode:
        if not shutil.which("pkexec"):
            raise SetupError("Ask the Ubuntu administrator to enable Docker access and reopen Relay.")
        args = ("pkexec", *args[1:])
    if subprocess.call(args):
        raise SetupError(message)


def powershell(script, timeout=45):
    return run("powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script, timeout=timeout)


def winget(package):
    if not shutil.which("winget"):
        raise SetupError("Install or update Microsoft App Installer from the Microsoft Store, then reopen Relay.")
    require("winget", "install", "--id", package, "--exact", "--source", "winget",
            "--accept-package-agreements", "--accept-source-agreements", "--disable-interactivity",
            message="The official installer did not finish. Resolve its prompt, then reopen Relay.")


def elevate(executable, arguments):
    result = powershell(f"$p=Start-Process '{executable}' -ArgumentList '{arguments}' "
                        "-Verb RunAs -Wait -PassThru; exit $p.ExitCode", timeout=300)
    return result.returncode


GPU_MIN_MIB = 3072
IDLE_UTILIZATION = 15


def gpu_samples():
    executable = shutil.which("nvidia-smi") or str(WSL_LIB / "nvidia-smi")
    fields = "index,name,memory.total,memory.free,driver_version,compute_cap,uuid,utilization.gpu"
    def query(fields):
        return output(run(executable, "--query-gpu=" + fields, "--format=csv,noheader,nounits", timeout=5))
    info = query(fields)
    if not info:
        info = "\n".join(line + ", N/A" for line in query(fields.rsplit(",", 1)[0]).splitlines())
    devices = []
    for line in info.splitlines():
        columns = [part.strip() for part in line.split(",")]
        if len(columns) != 8:
            continue
        index, name, total, free, driver, capability, uuid, utilization = columns
        if not index.isdecimal() or not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", uuid):
            continue
        number = lambda value: int(value) if value.isdecimal() else None
        devices.append(dict(index=int(index), name=name, total_mib=number(total), free_mib=number(free),
                            driver=driver, capability=capability, uuid=uuid, utilization=number(utilization)))
    return devices


def gpu_info(save, uuid=None, lender=False, *, prepared=False):
    devices = gpu_samples()
    if not devices:
        if prepared:
            raise SetupError("Install a supported NVIDIA driver and enable GPU access before setting up Relay.")
        if WINDOWS:
            nvidia = output(powershell("(Get-CimInstance Win32_VideoController).PNPDeviceID"))
            if "VEN_10DE" in nvidia.upper():
                webbrowser.open(NVIDIA_DRIVERS)
                raise SetupError("Install the NVIDIA Windows driver from the page that opened, restart, then reopen Relay.")
        elif not DXG.exists() and any(
                (device / "vendor").read_text().strip() == "0x10de"
                and (device / "class").read_text().startswith("0x03")
                for device in Path("/sys/bus/pci/devices").glob("*") if (device / "vendor").is_file()):
            save(pending="NVIDIA driver")
            require("sudo", "apt-get", "install", "-y", "ubuntu-drivers-common",
                    message="Ubuntu could not install its NVIDIA driver tool. Check apt and retry.")
            require("sudo", "ubuntu-drivers", "install",
                    message="Ubuntu could not install the recommended NVIDIA driver. Resolve apt or Secure Boot and retry.")
            raise SetupError("Restart Ubuntu to activate the driver. If Secure Boot asks, enroll the driver key. Then reopen Relay.")
        raise SetupError("No usable NVIDIA GPU found. Use a supported NVIDIA PC or enable GPU sharing in the VM.")
    gpu = next((device for device in devices if device["uuid"] == uuid), None) if uuid else devices[0]
    emit(gpus=devices)
    if gpu is None:
        raise SetupError("The selected GPU is unavailable. Reconnect it or select a different GPU.")
    def version(value):
        return tuple(map(int, value.split("."))) if re.fullmatch(r"\d+(?:\.\d+)+", value) else ()
    if version(gpu["capability"]) < (7, 5):
        raise SetupError(f'{gpu["name"]} requires NVIDIA compute capability 7.5 or newer.')
    if version(gpu["driver"]) < ((572, 61) if WINDOWS or DXG.exists() else (570, 26)):
        if WINDOWS:
            webbrowser.open(NVIDIA_DRIVERS)
        raise SetupError("Update the NVIDIA driver on the GPU owner OS, restart, then reopen Relay.")
    if gpu["total_mib"] is None or gpu["total_mib"] < GPU_MIN_MIB:
        raise SetupError("Relay needs a supported GPU with at least 3 GiB of measurable VRAM.")
    if not lender and (gpu["free_mib"] is None or gpu["free_mib"] < GPU_MIN_MIB):
        raise SetupError("Free at least 3 GiB of VRAM on the selected GPU, then retry.")
    return gpu


class IdleWindow:
    def __init__(self, required, seconds):
        self.required = required
        self.seconds = seconds
        self.since = None

    def observe(self, sample, now, manual=False, memory_only=False):
        free = sample.get("free_mib")
        utilization = sample.get("utilization")
        manual_available = False
        if free is None:
            reason = "Waiting for GPU memory telemetry. Free VRAM is unknown."
        elif free < self.required:
            reason = f"Waiting for free GPU memory. {free / 1024:.1f} GiB available, {self.required / 1024:.1f} GiB required."
        elif memory_only or (manual and utilization is None):
            return None, False
        elif utilization is None:
            reason = "GPU activity is unknown. You can explicitly start if this GPU is free."
            manual_available = True
        elif utilization > IDLE_UTILIZATION:
            reason = f"Waiting for GPU activity to fall. GPU utilization is {utilization}%."
        else:
            if self.since is None:
                self.since = now
            if now - self.since >= self.seconds:
                return None, False
            return "Checking that the GPU stays quiet before starting.", False
        self.since = None
        return reason, manual_available


def docker_info(command):
    result = run(*command, "info", "--format", "{{json .}}")
    return json.loads(output(result)) if result.returncode == 0 else None


def uses_containerd_image_store(info):
    if not isinstance(info, dict):
        return False
    status = info.get("DriverStatus") or []
    for item in status:
        if (isinstance(item, (list, tuple)) and len(item) >= 2
                and str(item[0]).strip().lower() == "driver-type"
                and "containerd.snapshotter" in str(item[1]).lower()):
            return True
    return str(info.get("Driver") or "").strip().lower() == "overlayfs"


def classic_image_store_error(driver, image):
    return SetupError(
        f"Docker is using the classic image store (driver {driver or 'unknown'}) instead of the containerd image store, "
        f"so it indexes OCI images by config digest rather than the pinned manifest digest ({image}). "
        'Enable the containerd image store in /etc/docker/daemon.json ({"features": {"containerd-snapshotter": true}}), '
        "restart Docker, and retry. Relay does not modify Docker daemon settings automatically."
    )


def start_windows_engine(save):
    cli = PROGRAM_FILES / "Docker/Docker/resources/bin/docker.exe"
    desktop = PROGRAM_FILES / "Docker/Docker/Docker Desktop.exe"
    existing = [shutil.which("docker") or str(cli)]
    context = output(run(*existing, "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"))
    endpoint = os.environ.get("DOCKER_HOST", context)
    if endpoint and not endpoint.startswith("npipe:"):
        raise SetupError("Select the local Docker Desktop Linux context before running Relay.")
    info = docker_info(existing)
    if info:
        return existing, info
    installed = output(run("wsl.exe", "--version"))
    status = run("wsl.exe", "--status")
    if status.returncode:
        save(pending="WSL2")
        emit("Approving the Windows administrator prompt installs WSL2. Setup resumes from this point after restart.")
        code = elevate("wsl.exe", "--install --no-distribution")
        if code not in (0, 3010):
            raise SetupError("WSL setup needs administrator approval and hardware virtualization. Resolve the Windows prompt and reopen Relay.")
        if run("wsl.exe", "--status").returncode or code == 3010:
            raise SetupError("Restart Windows to finish enabling WSL2, then reopen Relay from the Start menu.")
    version = re.search(r"\d+\.\d+\.\d+", installed)
    if not version or tuple(map(int, version[0].split("."))) < (2, 1, 5):
        save(pending="WSL update")
        require("wsl.exe", "--update", message="Complete the WSL update or restart Windows, then reopen Relay.")
    if not desktop.exists():
        root = Path(os.environ["SystemDrive"] + "/")
        check_space(root, 5 * GIB, "Windows system volume for Docker Desktop")
        save(pending="Docker Desktop")
        emit("Installing Docker Desktop through Microsoft WinGet. Approve the Windows installer if prompted.")
        winget("Docker.DockerDesktop")
    if not desktop.exists():
        raise SetupError("Finish the Docker Desktop installation and any requested restart, then reopen Relay.")
    subprocess.Popen([str(desktop)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    emit("Starting Docker Desktop. Complete its first-run terms if shown.")
    for _ in range(30):
        info = docker_info(existing)
        if info:
            return existing, info
        time.sleep(2)
    raise SetupError("Open Docker Desktop, finish any first-run prompt, and wait for Engine running. Then retry.")


def start_linux_engine(save):
    context = run("docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}")
    endpoint = os.environ.get("DOCKER_HOST", output(context))
    if endpoint and endpoint != "unix:///var/run/docker.sock":
        raise SetupError("Select the local system Docker Engine context before running Relay.")
    info = docker_info(["docker"])
    if info:
        return ["docker"], info
    if not shutil.which("docker"):
        if shutil.which("podman") or Path("/var/lib/docker").exists():
            raise SetupError("A container runtime or Docker data already exists. Restore the native Docker Engine before retrying.")
        save(pending="Docker Engine")
        emit("Installing Ubuntu's Docker Engine. Enter the sudo password if requested.")
        require("sudo", "apt-get", "update", message="Ubuntu apt update failed. Fix its network or package sources, then retry.")
        require("sudo", "apt-get", "install", "-y", "docker.io",
                message="Ubuntu could not install Docker Engine. Resolve apt and retry.")
    if run("systemctl", "is-active", "--quiet", "docker").returncode:
        require("sudo", "systemctl", "start", "docker",
                message="Docker is stopped. Resolve the Docker service error, then reopen Relay.")
    info = docker_info(["docker"])
    if info:
        return ["docker"], info
    if graphical() and run("sudo", "-n", "docker", "info").returncode:
        import getpass
        emit("Approve Docker access for your account. This grants Docker administrator privileges.")
        require("sudo", "usermod", "-aG", "docker", getpass.getuser(),
                message="Docker access was not approved. Ask your system administrator and reopen Relay.")
        raise SetupError("Sign out of Ubuntu and sign back in to activate Docker access, then reopen Relay.")
    emit("Docker needs administrator permission for this account. Enter the sudo password if requested.")
    require("sudo", "-v", message="Docker access was denied. Ask this PC's administrator for Docker access.")
    command = ["sudo", "-n", "docker"]
    info = docker_info(command)
    if not info:
        raise SetupError("Docker is unavailable. Start its system service and retry.")
    return command, info


def linux_toolkit():
    command = r"""
set -eu
if ! command -v nvidia-ctk >/dev/null; then
  if ! grep -rq 'nvidia\.github\.io/libnvidia-container' /etc/apt/sources.list /etc/apt/sources.list.d/ 2>/dev/null; then
    apt-get install -y curl gpg
    key=$(mktemp)
    trap 'rm -f "$key"' EXIT
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey -o "$key"
    gpg --batch --yes --dearmor -o /usr/share/keyrings/se315-nvidia-container.gpg "$key"
    printf '%s\n' 'deb [signed-by=/usr/share/keyrings/se315-nvidia-container.gpg] https://nvidia.github.io/libnvidia-container/stable/deb/amd64 /' > /etc/apt/sources.list.d/se315-nvidia-container.list
  fi
  apt-get update
  apt-get install -y nvidia-container-toolkit
fi
nvidia-ctk runtime configure --runtime=docker
systemctl restart docker
"""
    require("sudo", "sh", "-c", command,
            message="NVIDIA Container Toolkit setup failed. Resolve apt or Docker service errors and retry.")


def wsl_host_free():
    """Resolve the real Windows volume backing the current WSL2 distribution."""
    name = os.environ.get("WSL_DISTRO_NAME")
    if not name:
        raise SetupError("Cannot identify the WSL distribution's Windows storage volume.")
    encoded = base64.b64encode(name.encode()).decode()
    script = r"""
$ErrorActionPreference = 'Stop'
$name = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('DISTRO_IDENTIFIER'))
$entry = Get-ChildItem 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss' |
    Where-Object { $_.GetValue('DistributionName') -eq $name } | Select-Object -First 1
if (!$entry) { throw 'WSL distribution registration missing' }
$filename = $entry.GetValue('VhdFileName', 'ext4.vhdx')
$vhd = Join-Path $entry.GetValue('BasePath') $filename
(Get-Volume -FilePath $vhd).SizeRemaining
""".replace("DISTRO_IDENTIFIER", encoded)
    result = powershell(script, timeout=15)
    value = output(result)
    if result.returncode or not value.isdecimal():
        raise SetupError("Cannot verify free space on the Windows drive backing WSL. Enable Windows interop and retry.")
    return int(value)


def check_wsl_host_space(required):
    free = wsl_host_free()
    emit(f"Windows drive backing WSL: {free / GIB:.2f} GiB free, {required / GIB:.2f} GiB required.")
    if free < required:
        raise SetupError(f"Free {(required - free) / GIB:.2f} GiB on the Windows drive backing WSL and retry. "
                         "Ubuntu reports the virtual disk's capacity, which can exceed the available Windows space.")


def free_volume(path):
    existing = path.resolve()
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    if WINDOWS:
        import ctypes
        volume = ctypes.create_unicode_buffer(32768)
        if not ctypes.windll.kernel32.GetVolumePathNameW(str(existing), volume, len(volume)):
            raise SetupError("Cannot identify the storage volume. Choose a local cache or Docker storage path.")
        return volume.value.lower(), shutil.disk_usage(existing).free
    try:
        return existing.stat().st_dev, shutil.disk_usage(existing).free
    except PermissionError:
        stat = output(run("sudo", "-n", "stat", "-c", "%d", str(existing)))
        free = output(run("sudo", "-n", "df", "-B1", "--output=avail", str(existing))).splitlines()
        if not stat or not free:
            raise SetupError("Cannot check Docker storage. Enable Docker access and retry.")
        return int(stat), int(free[-1])


def check_space(path, required, label):
    volume, free = free_volume(path)
    emit(f"{label} ({path}): {free / GIB:.2f} GiB free, {required / GIB:.2f} GiB required.")
    if free < required:
        raise SetupError(f"Free {(required - free) / GIB:.2f} GiB on the {label}. "
                         "Choose another cache drive or a verified preload if offered, or use a PC with more storage.")
    return volume


def storage_path(info):
    if not WINDOWS:
        path = Path(info["DockerRootDir"])
        if not path.is_dir():
            raise SetupError("Cannot locate the native Docker data root on this PC.")
        return path
    appdata = Path(os.environ["APPDATA"]) / "Docker"
    locations = []
    for name in ("settings-store.json", "settings.json"):
        file = appdata / name
        if file.is_file():
            settings = json.loads(file.read_text(encoding="utf-8-sig"))
            locations.extend(Path(settings[key]) for key in ("diskImageLocation", "dataFolder")
                             if isinstance(settings.get(key), str) and settings[key])
    volumes = powershell("Get-ItemProperty HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Lxss\\* "
                         "-ErrorAction SilentlyContinue | Where-Object DistributionName -EQ 'docker-desktop-data' "
                         "| Select-Object -ExpandProperty BasePath")
    locations.extend(Path(path.removeprefix("\\\\?\\")) for path in output(volumes).splitlines())
    locations.append(Path(os.environ["LOCALAPPDATA"]) / "Docker/wsl")
    for folder in locations:
        if folder.is_dir():
            for name in ("docker_data.vhdx", "ext4.vhdx"):
                for disk in folder.rglob(name):
                    if name == "docker_data.vhdx" or disk.parent != locations[-1] / "main":
                        return disk
    raise SetupError("Cannot locate Docker's data disk. Check Docker Desktop Settings → Resources → "
                     "Advanced → Disk image location, then retry.")


def local_engine():
    command = [shutil.which("docker") or "docker"]
    endpoint = None if os.environ.get("DOCKER_CONTEXT") else os.environ.get("DOCKER_HOST")
    endpoint = endpoint or output(run(*command, "context", "inspect", "--format",
                                      "{{.Endpoints.docker.Host}}", timeout=4))
    if WINDOWS:
        return command if endpoint.startswith("npipe:") else None
    return command if endpoint == "unix:///var/run/docker.sock" else None


class Runtime:
    def __init__(self, image, save, *, lender=False, uuid=None, probe_base=None):
        arch = platform.machine().lower()
        distro = platform.freedesktop_os_release() if not WINDOWS else {}
        if arch not in ("amd64", "x86_64") or (not WINDOWS and
                (distro.get("ID") != "ubuntu" or distro.get("VERSION_ID") not in ("22.04", "24.04", "26.04"))):
            raise SetupError("This release supports Windows x64 and Ubuntu 22.04/24.04/26.04 x86-64.")
        emit(f"{platform.system()} {distro.get('VERSION_ID', platform.release())} | {arch}")
        self.gpu = gpu_info(save, uuid, lender, prepared=bool(probe_base))
        emit(gpu=self.gpu)
        if probe_base:
            for attempt in range(3):
                check_cancel()
                self.command = local_engine()
                info = docker_info(self.command) if self.command else None
                if info:
                    break
                if attempt < 2:
                    time.sleep(1)
            if not info:
                raise SetupError("Start the local Docker engine and complete any installer or license prompts, then retry.")
        elif WINDOWS:
            self.command, info = start_windows_engine(save)
        else:
            self.command, info = start_linux_engine(save)
        if WINDOWS and ("wsl2" not in info["KernelVersion"].lower()
                        or not info.get("OperatingSystem", "").startswith("Docker Desktop")):
            raise SetupError("Select Docker Desktop's local Linux context and enable the WSL 2 engine.")
        if info["OSType"] != "linux" or info["Architecture"] not in ("x86_64", "amd64"):
            raise SetupError("A Linux x86-64 Docker Engine is required. Switch to Linux containers and retry.")
        self.docker_driver = info.get("Driver", "")
        self.containerd_store = uses_containerd_image_store(info)
        self.storage = storage_path(info)
        emit(docker={"version": info["ServerVersion"], "free": free_volume(self.storage)[1]})
        emit(f"Docker {info['ServerVersion']} | storage {self.storage}")
        self.gpu_args = ["--gpus", "all"]
        probe = "nvidia-smi"
        if not WINDOWS and DXG.exists() and WSL_LIB.is_dir():
            self.gpu_args = ["--device", "/dev/dxg", "--mount",
                             "type=bind,source=/usr/lib/wsl,target=/usr/lib/wsl,readonly"]
            libraries = "/usr/lib/wsl/lib"
            if APPSANDBOX_LIB.is_dir():
                self.gpu_args += ["--mount", f"type=bind,source={APPSANDBOX_LIB},target={APPSANDBOX_LIB},readonly"]
                libraries += f":{APPSANDBOX_LIB}"
            self.gpu_args += ["-e", f"LD_LIBRARY_PATH={libraries}"]
            probe = str(WSL_LIB / "nvidia-smi")
        self.dxg = probe != "nvidia-smi"
        self.probe = probe
        if lender and not self.dxg:
            self.gpu_args = ["--gpus", "device=" + self.gpu["uuid"]]
        has_worker = bool(image and self.loaded(image))
        probe_image = image if has_worker else probe_base or f"ubuntu:{distro.get('VERSION_ID', '26.04') or '26.04'}"
        if not has_worker and not self.loaded(probe_image):
            check_space(self.storage, GIB, "Docker volume for the GPU probe")
            if probe_base and self.dxg:
                check_wsl_host_space(GIB)
            emit("Downloading the digest-pinned Python base from Docker Hub." if probe_base else
                 "Downloading the standard Ubuntu GPU-check image.")
            require(*self.command, "pull", probe_image,
                    message="The GPU-check image could not be downloaded. Connect to Docker Hub and retry.")
        args = ("run", "--rm", "--network", "none", *self.gpu_args, probe_image, "sh", "-ec",
                f"{probe} -L; df -kP /")
        result = self.call(*args, timeout=90)
        if result.returncode and WINDOWS:
            # Docker Desktop can report its engine before its GPU bridge settles.
            for _ in range(2):
                check_cancel()
                time.sleep(2)
                result = self.call(*args, timeout=90)
                if not result.returncode:
                    break
        if result.returncode and not WINDOWS and not DXG.exists() and probe_base is None:
            if output(self.call("ps", "-q")):
                raise SetupError("GPU support needs NVIDIA Container Toolkit. Stop your running containers when safe, then reopen Relay.")
            save(pending="NVIDIA Container Toolkit")
            linux_toolkit()
            result = self.call(*args, timeout=90)
        if result.returncode:
            raise SetupError(f"Docker could not see the NVIDIA GPU (exit {result.returncode}). "
                             "Check Docker Desktop, the NVIDIA driver and the GPU passthrough, then retry.")
        self.container_free = int(output(result).splitlines()[-1].split()[-3]) * 1024
        emit(f"GPU visible inside Docker. Engine filesystem has {self.container_free / GIB:.2f} GiB free.")
        save(pending=None)

    def call(self, *args, timeout=45):
        return run(*self.command, *args, timeout=timeout)

    def loaded(self, image):
        return self.call("image", "inspect", image).returncode == 0

    def import_space(self, physical_required, *, internal_required=14 * GIB):
        check_space(self.storage, physical_required, "Docker storage volume for first image import")
        if self.container_free < internal_required:
            raise SetupError(f"Docker's internal filesystem has {self.container_free / GIB:.2f} GiB free. "
                             f"Setup requires {internal_required / GIB:.0f} GiB. "
                             "Increase its disk limit or move the data disk to a larger volume using Docker's settings.")

    def load(self, archive, image):
        emit("Importing the SHA-256 verified worker image into Docker. This can take several minutes.")
        require(*self.command, "image", "load", "--input", str(archive),
                message="Image import failed. Check the Docker storage volume and retry with the verified archive.")
        self.verify_image(image)

    def verify_image(self, image, *, config_id=None):
        for attempt in range(5):
            check_cancel()
            inspection = self.call("image", "inspect", "--format", "{{.Id}} {{.Os}}/{{.Architecture}}", image)
            if not inspection.returncode:
                break
            if attempt < 4:
                time.sleep(1)
        if inspection.returncode:
            if not self.containerd_store:
                raise classic_image_store_error(self.docker_driver, image)
            raise SetupError("Docker could not inspect the pinned worker image. Wait for the local Linux engine "
                             "to start, then retry.")
        value = output(inspection)
        if value != image + " linux/amd64":
            if not self.containerd_store:
                raise classic_image_store_error(self.docker_driver, image)
            raise SetupError("Docker image identity differs from the invite. Ask the host to check the release archive.")
        emit("Verified exact Docker image ID and platform.")


def tailscale_connect(save):
    check_cancel()
    executable = PROGRAM_FILES / "Tailscale/tailscale.exe"
    if not executable.is_file():
        save(pending="Tailscale")
        emit("The invite uses Tailscale. Installing its official Windows package.")
        winget("Tailscale.Tailscale")
    if not executable.is_file():
        raise SetupError("Finish Tailscale installation and reopen Relay.")
    status = run(str(executable), "status", "--json")
    if not output(status):
        if elevate("sc.exe", "start Tailscale") not in (0, 1056):
            raise SetupError("Start Tailscale from the Windows Start menu, then retry.")
    info = json.loads(output(run(str(executable), "status", "--json")) or "{}")
    if info.get("BackendState") != "Running":
        emit("Sign in to your Tailscale account in the browser, then accept the host's device-share link with that account.")
        if graphical():
            tray = executable.with_name("tailscale-ipn.exe")
            if tray.is_file():
                subprocess.Popen([str(tray)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            raise SetupError("Open Tailscale from the system tray, sign in, and accept the host's device share. "
                             "Then return here and verify the same invite.")
        require(str(executable), "up", message="Tailscale sign-in was not completed. Open its Start menu app and retry.")
    save(pending=None)
    return str(executable)
