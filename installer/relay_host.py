"""Local role selection and setup for the existing Relay training protocol."""

import argparse
import base64
from contextlib import contextmanager
from getpass import getpass
import json
import os
from pathlib import Path
import re
import secrets as random
import socket
import subprocess
import threading
import time
from urllib.parse import urlsplit
from uuid import uuid4

import execution
import p3_host as host
from assets import (Authority, GIB, RouteError, SetupError, manifest_files, model_cache_key, obtain, origin,
                    parse_invite, verified)
from events import interruptible_wait, Cancelled, cancelled, check_cancel, emit, graphical
from runtime import (GPU_MIN_MIB, IdleWindow, gpu_samples, WINDOWS, Runtime, check_space,
                     classic_image_store_error, free_volume, output, run, tailscale_connect)
from worker_release import stream_image
import pair_client
import project_job
import runtime_provision

from relay_paths import state_dir
HOME = state_dir()
# Bridge the pinned worker runtime's original approval variable.
if "RELAY_APPROVED_WORKLOADS" in os.environ:
    os.environ["SE315_APPROVED_WORKLOADS"] = os.environ["RELAY_APPROVED_WORKLOADS"]
IMAGE = host.IMAGE["image_id"]
SHARED = host.shared_release()
SHARED_IMAGE = SHARED["image_id"] if SHARED else None


def ensure_worker(runtime, image, archive=None):
    if runtime.loaded(image):
        runtime.verify_image(image)
        return
    if image == runtime_provision.worker_id():
        raise SetupError("Set up this release's pinned GPU runtime before starting a job.")
    if not runtime.containerd_store:
        raise classic_image_store_error(runtime.docker_driver, image)
    if not runtime.loaded(IMAGE):
        if archive is None:
            raise SetupError("The verified base worker archive is missing. Select the prepared host assets or retry the authorized download.")
        emit("Loading the verified base image.", stage="starting")
        runtime.load(archive, IMAGE)
    if image == IMAGE:
        return
    if image != SHARED_IMAGE:
        raise SetupError("This job uses a different worker release. Ask the host for its matching installer.")
    delta = Path(__file__).resolve().with_name("worker-release.tar")
    if not verified(delta, SHARED["delta_bytes"], SHARED["delta_sha256"]):
        raise SetupError("The shared worker package failed verification. Reopen a fresh installer download.")
    emit("Installing the verified adaptive worker layer.", stage="starting")
    runtime.call("image", "load", "--input", str(delta), timeout=120)
    if not runtime.loaded(image) and not stream_image(runtime.command, IMAGE, delta, SHARED["base_layers"]):
        raise SetupError("Docker could not combine the verified worker layer with the local base. Check Docker storage and retry.")
    runtime.verify_image(image)


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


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


def path_prompt(label, default=None):
    value = input(f"{label}" + (f" [{default}]" if default else " (Enter to skip)") + ": ").strip().strip('"')
    return Path(value).expanduser().resolve() if value else default


def select_role(state, explicit):
    if explicit:
        return explicit
    if state.get("role"):
        print(f"Relay | {'Host training on this PC' if state['role'] == 'host' else 'Lend this PC’s GPU'}")
        if input("Enter to continue, or R to change role: ").strip().lower() != "r":
            return state["role"]
    print("Relay\n  1  Host training on this PC\n  2  Lend this PC’s GPU")
    while True:
        role = {"1": "host", "2": "guest"}.get(input("Choose 1 or 2: ").strip())
        if role:
            return role


def choose_storage(runtime, cache, preload, archive, files, image=IMAGE, *, model_cache=None):
    same = free_volume(cache)[0] == free_volume(runtime.storage)[0]
    cold = not runtime.loaded(IMAGE) and not runtime.loaded(image)
    if preload and not preload.is_dir():
        raise SetupError("The preload folder is unavailable. Reconnect that drive or select another folder.")
    archive_on_preload = cold and preload and (preload / archive["path"]).is_file() and verified(
        preload / archive["path"], archive["bytes"], archive["sha256"])
    residual = 0
    allocated = 0
    model_root = model_cache or cache
    for item in [*files, *([archive] if cold and not archive_on_preload else [])]:
        base_dir = cache if item is archive else model_root
        target = base_dir / item["path"]
        if verified(target, item["bytes"], item["sha256"]):
            allocated += item["bytes"]
            continue
        partial = target.with_name(f"{target.name}.{item['sha256']}.part")
        partial_size = partial.stat().st_size if partial.is_file() else 0
        credited = min(partial_size, item["bytes"])
        residual += item["bytes"] - credited
        allocated += credited
    if cold:
        # The supported 20 GiB includes the cache when both use one volume.
        # Bytes already occupying that budget must not block an interrupted retry.
        credit = allocated if same else 0
        if archive_on_preload and free_volume(preload / archive["path"])[0] == free_volume(runtime.storage)[0]:
            credit += archive["bytes"]
        runtime.import_space(20 * GIB - credit)
    elif not same:
        check_space(runtime.storage, GIB, "Docker storage volume")
    if not (same and cold):
        check_space(cache, 4 * GIB + residual, "asset cache volume")


def get_manifest(invite, ca, save):
    authority = Authority(invite, ca)
    try:
        return authority, authority.json("/manifest")
    except RouteError:
        if not WINDOWS or not urlsplit(invite["url"]).hostname.endswith(".ts.net"):
            raise
    tailscale_connect(save)
    try:
        return authority, authority.json("/manifest")
    except RouteError:
        raise SetupError("Open the host's Tailscale device-share link in your browser and accept it using "
                         "the same account signed in to Tailscale. Ask the host to confirm access, then retry.") from None


def job_update(status, maximum):
    clients = {
        role: {key: value.get(key) for key in ("phase", "gpu_name", "gpu_uuid", "observed_unix", "sampled_unix", "utilization", "free_vram_mib", "total_vram_mib")}
        for role, value in status.get("clients", {}).items() if role in execution.ROLES
    }
    emit(step=status["step"], maximum=maximum, clients=clients,
         last_allocation=status.get("last_allocation", {}), pending=status.get("pending", []),
         allocation_history=status.get("allocation_history", []), last_inputs=status.get("last_inputs", {}),
         scheduler_decision=status.get("scheduler_decision"), prefetched=status.get("prefetched", {}))
    if "execution" in status:
        emit(execution=status["execution"])
    if "elastic_guest" in status:
        emit(guest_participation=status["elastic_guest"])
    if "pairing" in status:
        emit(pairing_state=status["pairing"])


def training_settings(training, release):
    fields = {"batch": training["global_batch"], "prefetch": training.get("prefetch", False),
              "policy": training.get("policy", "fixed"),
              "delivery": ("bundle" if training.get("input_bundle") else "individual") if release else "legacy",
              "workload": training.get("workload", "qwen")}
    if training.get("workload_contract") in ("causal-lora-v2", "torch-supervised-v1"):
        fields.update(trainable_parameters=training["trainable_parameters"],
                      parameter_bytes=training["parameter_bytes"])
    return fields


class GpuContention(Exception):
    pass


def await_gpu(runtime, lending, announce, authority, maximum, *, memory_only=False):
    window = IdleWindow(GPU_MIN_MIB + lending.reserve, lending.idle_seconds)
    previous = None
    heartbeat = float("-inf")
    while True:
        check_cancel()
        sample = next((gpu for gpu in gpu_samples() if gpu["uuid"] == runtime.gpu["uuid"]), {})
        now = time.monotonic()
        reason, manual = window.observe(sample, now, lending.manual.is_set(), memory_only)
        if reason is None:
            check_cancel()
            emit(manual_gpu_start=False)
            return
        emit(reason, stage="gpu_wait", cuda=False, gpu=dict(runtime.gpu, **{
            key: sample.get(key) for key in ("free_mib", "utilization")}), manual_gpu_start=manual)
        if reason != previous or now >= heartbeat:
            try:
                announce("preflight")
                status = authority.json("/status")
                job_update(status, maximum)
                if status["step"] >= maximum:
                    raise SetupError("The shared job completed while you were waiting.")
            except RouteError:
                emit("Host unreachable. Check the private route or stop lending.", stage="disconnected",
                     manual_gpu_start=False)
                window.since = None
            previous, heartbeat = reason, now + 4
        interruptible_wait(2)


class MembershipChanged(Exception):
    pass


class Lease:
    """Keep control-plane liveness independent of Docker and asset I/O."""

    def __init__(self, authority, role):
        self.authority, self.role = authority, role
        self.done = threading.Event()
        self.guard = threading.Lock()
        self.phase = "enrolled"
        self.view = {}
        self.last_contact = time.monotonic()
        self.thread = threading.Thread(target=self.keepalive, daemon=True)

    def send(self, phase=None):
        with self.guard:
            self.view = self.authority.json("/execution/heartbeat", {"phase": phase or self.phase}, timeout=3)
            self.last_contact = time.monotonic()

    def keepalive(self):
        while not self.done.wait(2):
            try:
                self.send()
            except SetupError:
                pass

    def __enter__(self):
        self.send()
        self.thread.start()
        return self

    def __exit__(self, kind, *_):
        self.done.set()
        self.thread.join(timeout=4)
        if self.role != "host" and kind is not None:
            try:
                self.send("stopped" if cancelled() else "unavailable")
            except SetupError:
                pass


def run_elastic_worker(runtime, invite, authority, cache, state_dir, *, lease, lending=None, **kwargs):
    maximum = kwargs["max_steps"]
    failures = 0
    while True:
        check_cancel()
        try:
            status = authority.json("/status", timeout=3)
        except RouteError:
            emit("Temporarily disconnected. Retrying the same job.", stage="disconnected", cuda=False)
            interruptible_wait(2)
            continue
        if status["step"] >= maximum:
            job_update(status, maximum)
            emit("Training complete.", stage="complete")
            return
        if invite["role"] != "host" and (invite["role"] not in lease.view.get("active", [])
                                        or lending and lending.pause.is_set()):
            if not wait_for_selection(runtime, authority, maximum, 0, lending, lease):
                return
        elif invite["role"] == "host" and invite["role"] not in lease.view.get("active", []):
            lease.phase = "enrolled"
            emit("Waiting for an available GPU. Your progress is saved.", stage="waiting")
            interruptible_wait(1)
            continue
        try:
            worker(runtime, invite, authority, cache, state_dir, lending=lending, lease=lease, **kwargs)
            return
        except MembershipChanged:
            if lease.phase not in ("waiting", "paused"):
                lease.phase = "enrolled"
            emit("The worker group changed. Keeping verified inputs and checking the saved update.", stage="recovering")
            interruptible_wait(1)
        except GpuContention:
            lease.phase = "unavailable"
            lease.send(lease.phase)
            failures += 1
            interruptible_wait(min(30, 2 ** min(failures, 5)))


def outside_cuda_memory(runtime, container):
    """Native Linux can match Docker's host PID to reliable CUDA-process metrics."""
    if WINDOWS or runtime.dxg:
        return None
    info = runtime.call("inspect", "--format", "{{.State.Pid}}", container, timeout=3)
    pid = output(info).strip()
    if info.returncode or not pid.isdecimal() or pid == "0":
        return None
    result = run("nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
                 "--format=csv,noheader,nounits", timeout=3)
    if result.returncode:
        return None
    rows = [line.strip().split(", ") for line in output(result).splitlines() if line.strip()]
    own = False
    outside = 0
    for row in rows:
        if len(row) != 3:
            return None
        process, uuid, memory = row
        if uuid != runtime.gpu["uuid"]:
            continue
        if not process.isdecimal() or not memory.isdecimal():
            return None
        if process == pid:
            own = True
        else:
            outside += int(memory)
    return outside if own else None


def worker(runtime, invite, authority, cache, state_dir, *, ca=None, network=None,
           worker_url=None, prepare_only=False, telemetry=None, model_source=None, max_steps, lending=None, lease=None,
           training=None):
    initial = authority.json("/status")
    generation = lease.view.get("generation") if lease else None
    if initial["step"] >= max_steps:
        raise SetupError("This job already completed. Ask the host for a fresh invite.")
    attempt = uuid4().hex[:10]
    job, role = invite["job"], invite["role"]
    image = invite["image_id"]
    name = f"relay-install-{job[:8]}-{role}-{attempt}"
    log = f"/cache/p3-worker-{job}-{role}-{attempt}.jsonl"
    environment = dict(os.environ, PILOT_TOKEN=invite["token"], PILOT_URL=worker_url or invite["url"],
                       PILOT_ROLE=role, PILOT_LOG=log)
    flags = [*runtime.gpu_args, "--env", "CUDA_VISIBLE_DEVICES=" + (runtime.gpu["uuid"] if lending else "0"),
             "--env", "SE315_DEVICE=" + (runtime.gpu["uuid"] if lending else ""), "--log-driver", "none",
             "--mount", f"type=bind,source={cache},target=/cache", "--shm-size", "1g"]
    try:
        flags.extend(host.project_security(training or {}, image))
    except ValueError as error:
        raise SetupError(str(error)) from error
    program = (training or {}).get("worker_program")
    if program:
        if program != host.worker_program():
            raise SetupError("Use the matching Relay version for this notebook job's pinned worker program.")
        for file in host.TUNING_FILES:
            flags += ["--mount", f"type=bind,source={host.ROOT / file},target=/app/{file},readonly"]
    if model_source:
        for file in ("model", "source.json"):
            if (model_source / file).exists():
                flags += ["--mount", f"type=bind,source={model_source / file},target=/cache/{file},readonly"]
    if network:
        flags += ["--network", network]
    elif not WINDOWS:
        flags += ["--network", "host"]
    if ca and urlsplit(environment["PILOT_URL"]).scheme == "https":
        flags += ["--mount", f"type=bind,source={ca},target=/relay-ca.pem,readonly",
                  "--env", "SSL_CERT_FILE=/relay-ca.pem"]
    for key in ("PILOT_TOKEN", "PILOT_URL", "PILOT_ROLE", "PILOT_LOG"):
        flags += ["--env", key]
    # Explicit test harness hooks. The invite cannot enable an injected service delay.
    if image == SHARED_IMAGE and os.environ.get("SE315_TEST_DELAY_ROLE") == role:
        for key in ("PILOT_DELAY_PER_TARGET", "PILOT_SLOW_BEGIN", "PILOT_SLOW_END", "PILOT_SLOW_MULTIPLIER"):
            if key in environment:
                flags += ["--env", key]
    code = (
        "import json,os,re,sys,torch,worker\n"
        "verified_uuid=None\n"
        "try:\n"
        " expected=os.environ['SE315_DEVICE'].lower().removeprefix('gpu-')\n"
        " if expected:\n"
        "  if torch.cuda.device_count()!=1: sys.exit(76)\n"
        "  actual=str(getattr(torch.cuda.get_device_properties(0),'uuid','')).lower().removeprefix('gpu-')\n"
        "  if re.fullmatch(r'[0-9a-f-]{36}',actual):\n"
        "   if actual!=expected: sys.exit(76)\n"
        "   verified_uuid='GPU-'+actual\n"
        " result=worker.run(os.environ['PILOT_URL'],'/cache',os.environ['PILOT_ROLE'],"
        "os.environ['PILOT_TOKEN'],'cuda',os.environ['PILOT_LOG'],smoke_only=sys.argv[1]=='smoke')\n"
        " if sys.argv[1]=='smoke': print(json.dumps(dict(result,verified_uuid=verified_uuid)),flush=True)\n"
        "except Exception as error:\n"
        " if isinstance(error,torch.cuda.OutOfMemoryError) or 'cuda error: out of memory' in str(error).lower(): sys.exit(75)\n"
        " print('Relay worker failure: '+type(error).__name__,flush=True); sys.exit(1)\n"
    )
    base = [*runtime.command, "run", "--rm", "--name", name, *flags, image, "python", "-c", code]
    record = {"job": job, "role": role, "gpu": runtime.gpu, "image": image,
              "initial_step": initial["step"], **(telemetry or {})}
    record_path = state_dir / f"attempt-{attempt}.json"
    marker = state_dir / f"elastic-worker-{job}-{role}.json"
    if lease and marker.is_file():
        old = json.loads(marker.read_bytes()).get("container", "")
        if re.fullmatch(re.escape(f"relay-install-{job[:8]}-{role}-") + r"[0-9a-f]{10}", old):
            runtime.call("stop", "--time", "2", old)
    if lease:
        save_json(marker, {"container": name})
    start = time.monotonic()
    record.update(started_unix=time.time(), outcome="open")

    sample = {}
    telemetry_supported = True

    def announce(phase):
        nonlocal telemetry_supported
        info = {"phase": phase, "image_id": image, "gpu_name": runtime.gpu["name"],
                "driver": runtime.gpu["driver"], "free_vram_mib": sample.get("free_vram_mib", runtime.gpu["free_mib"])}
        try:
            measured = sample if telemetry_supported else {}
            authority.json("/client", dict(info, gpu_uuid=runtime.gpu["uuid"], **{
                key: value for key, value in measured.items() if key != "free_vram_mib"}),
                timeout=3 if lease else 40)
        except SetupError as error:
            if lease and (isinstance(error, RouteError) or role not in lease.view.get("active", [])):
                return
            if "HTTP 400" not in str(error):
                raise
            if measured:
                telemetry_supported = False
                try:
                    authority.json("/client", dict(info, gpu_uuid=runtime.gpu["uuid"]), timeout=3 if lease else 40)
                    return
                except SetupError as legacy_error:
                    if "HTTP 400" not in str(legacy_error):
                        raise
            authority.json("/client", info, timeout=3 if lease else 40)

    def check_membership():
        if not lease:
            return
        if lending and lending.pause.is_set():
            lease.phase = "paused"
            lease.send(lease.phase)
            raise MembershipChanged
        if time.monotonic() - lease.last_contact > 8 or role not in lease.view.get("active", []):
            raise MembershipChanged
        if generation != lease.view.get("generation"):
            raise MembershipChanged

    try:
        save_json(record_path, record)
        check_cancel()
        if lease:
            lease.phase = "profiling"
            check_membership()
        if lending:
            await_gpu(runtime, lending, announce, authority, max_steps)
        emit("Running the pinned CUDA forward/backward smoke test.", stage="verifying")
        announce("verifying")
        smoke = subprocess.Popen([*base, "smoke"], env=environment, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, text=True)
        try:
            deadline = time.monotonic() + 240
            heartbeat = time.monotonic() + 4
            while time.monotonic() < deadline:
                check_cancel()
                check_membership()
                if time.monotonic() >= heartbeat:
                    announce("verifying")
                    heartbeat = time.monotonic() + 4
                job_update(authority.json("/status"), max_steps)
                try:
                    stdout, _ = smoke.communicate(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    continue
            else:
                raise SetupError("CUDA check timed out. Free GPU memory and retry.")
        finally:
            if smoke.poll() is None:
                runtime.call("stop", "--time", "2", name)
                smoke.terminate()
                smoke.communicate()
        if smoke.returncode == 75 and lending:
            raise GpuContention
        if smoke.returncode == 76:
            raise SetupError("Docker could not isolate the selected GPU. Check GPU passthrough and try again.")
        if smoke.returncode:
            raise SetupError("CUDA smoke failed. Check free VRAM, the driver and the container's HTTPS route. Retry this invite.")
        result = json.loads(stdout.splitlines()[-1])
        if result.get("pass") is not True or not result.get("gpu"):
            raise SetupError("The worker did not confirm CUDA. Check NVIDIA GPU access and retry.")
        record.update(verified_gpu_uuid=result.get("verified_uuid"), cuda_smoke=True, smoke_seconds=round(time.monotonic() - start, 2))
        if initial.get("execution_planning"):
            device = dict(runtime.gpu, ready=True, missing=0, startup=record["smoke_seconds"])
            if "required_vram_bytes" in result:
                device["required_vram_bytes"] = result["required_vram_bytes"]
            authority.json("/execution/device", device)
        emit("GPU ready. CUDA smoke passed.", stage="gpu_ready", cuda=True,
             **({"required_vram_bytes": result["required_vram_bytes"]} if "required_vram_bytes" in result else {}))
        announce("Ready")
        if prepare_only:
            record["outcome"] = "prepared"
            return
        if lending:
            await_gpu(runtime, lending, announce, authority, max_steps, memory_only=True)
        if lease:
            lease.phase = "active"
        with subprocess.Popen([*base, "train"], env=environment, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL) as process:
            try:
                latest = initial["step"]
                next_sample = next_telemetry = 0
                pressure = 0
                while True:
                    check_cancel()
                    try:
                        if lease and lending and lending.yield_gpu and time.monotonic() >= next_sample:
                            next_sample = time.monotonic() + 3
                            external = outside_cuda_memory(runtime, name)
                            pressure = pressure + 1 if external is not None and external >= 1024 else 0
                            if external is None:
                                emit(auto_pause_note="This PC does not expose attributable CUDA memory here. Use Pause lending.")
                            if pressure >= 3:
                                lease.phase = "waiting"
                                lease.send()
                                emit("Another CUDA process needs GPU memory. Lending will retry when the GPU is free.",
                                     stage="gpu_wait", cuda=False)
                                raise MembershipChanged
                        now = time.monotonic()
                        if now >= next_telemetry:
                            next_telemetry = now + 4
                            if telemetry_supported:
                                reading = next((gpu for gpu in gpu_samples() if gpu["uuid"] == runtime.gpu["uuid"]), None)
                                if reading:
                                    sample = dict(sampled_unix=time.time(), utilization=reading["utilization"],
                                                  total_vram_mib=reading["total_mib"], free_vram_mib=reading["free_mib"])
                            announce("running")
                        status = authority.json("/status", timeout=3 if lease else 40)
                        job_update(status, max_steps)
                        emit(stage="waiting" if role in status.get("pending", []) else "training")
                        if status["step"] > latest:
                            latest = status["step"]
                            emit(f"Committed update {latest} of {max_steps}.")
                            record.setdefault("first_commit_seconds", round(time.monotonic() - start, 2))
                            record["committed_step"] = latest
                        if latest < max_steps:
                            check_membership()
                        if process.poll() is not None:
                            if latest < max_steps and process.returncode == 75:
                                if lending:
                                    raise GpuContention
                                raise SetupError("CUDA ran out of memory on this host. Free GPU memory, then resume the retained job.")
                            if latest < max_steps and process.returncode == 76:
                                raise SetupError("The selected GPU could not be verified inside the worker.")
                            if latest < max_steps and lease:
                                raise GpuContention
                            if latest < max_steps:
                                raise SetupError("Worker stopped before the job finished. Check the GPU and host, then retry the same invite.")
                            try:
                                announce("complete")
                            except SetupError:
                                pass  # The committed step is authoritative.
                            record["outcome"] = "completed" if process.returncode == 0 else "failed_after_commit"
                            emit("Training complete.", stage="complete")
                            break
                    except RouteError:
                        check_membership()
                        if process.poll() is not None:
                            raise
                        emit("Host unreachable. Check the private route or stop lending and rejoin.", stage="disconnected")
                    time.sleep(1)
            finally:
                if process.poll() is None:
                    runtime.call("stop", "--time", "2", name)
                    process.terminate()
    except GpuContention:
        record["outcome"] = "failed"
        try:
            announce("preflight")
        except SetupError:
            pass
        raise
    except MembershipChanged:
        record["outcome"] = "interrupted"
        raise
    except Cancelled:
        record["outcome"] = "interrupted"
        try:
            announce("left")
        except SetupError:
            pass
        raise
    except Exception:
        record["outcome"] = "failed"
        raise
    finally:
        runtime.call("stop", "--time", "2", name)
        record["finished_unix"] = time.time()
        record["worker_wall_seconds"] = round(time.monotonic() - start, 2)
        save_json(record_path, record)
        if lease:
            marker.unlink(missing_ok=True)


def wait_for_selection(runtime, authority, maximum, missing, lending, lease=None):
    required = GPU_MIN_MIB + (lending.reserve if lending else 0)
    window = IdleWindow(required, lending.idle_seconds if lending else 6)
    network = {}
    sampled = False
    last_phase = None
    try:
        while True:
            check_cancel()
            sample = next((g for g in gpu_samples() if g["uuid"] == runtime.gpu["uuid"]), {})
            reason, _ = window.observe(sample, time.monotonic(), False)
            if lease:
                paused = lending and lending.pause.is_set()
                if paused:
                    reason = "Lending paused. Click Resume lending when you are ready."
                phase = "paused" if paused else "waiting" if reason else "enrolled"
                if phase != lease.phase:
                    lease.phase = phase
                    try:
                        lease.send(phase)
                    except RouteError:
                        pass
            device = dict(runtime.gpu, free_mib=sample.get("free_mib"), utilization=sample.get("utilization"),
                          ready=reason is None, missing=missing, **network)
            try:
                phase = authority.json("/execution/device", device, timeout=3 if lease else 40)["phase"]
                if phase == "selected" and (not lease or not paused and not reason):
                    check_cancel()
                    return True
                status = authority.json("/status")
                job_update(status, maximum)
                if status["step"] >= maximum:
                    emit("The host finished training.", stage="complete")
                    return False
                if lease and paused:
                    emit(reason, stage="paused", cuda=False)
                elif phase == "standby" and not reason:
                    emit("Connected — on standby. The host currently has enough compute capacity.", stage="standby")
                else:
                    emit(reason or "GPU available. Waiting for the host to select a worker group.", stage="execution_wait", cuda=False)
                    if not sampled and reason is None:
                        sampled = True
                        started = time.monotonic()
                        authority.json("/execution/status", timeout=3 if lease else 40)
                        rtt = time.monotonic() - started
                        started = time.monotonic()
                        with authority.open("/execution/probe", timeout=5) as response:
                            received = len(response.read(execution.PROBE_BYTES))
                        down = received / max(time.monotonic() - started - rtt, 0.001)
                        started = time.monotonic()
                        authority.json("/execution/probe", "0" * (execution.PROBE_BYTES - 2), timeout=5)
                        up = execution.PROBE_BYTES / max(time.monotonic() - started - rtt, 0.001)
                        network = dict(rtt=rtt, down=down, up=up, probe_seconds=time.monotonic() - started)
                last_phase = phase
            except RouteError:
                if last_phase != "standby":
                    emit("Waiting for the host. Check the private route or stop lending.", stage="disconnected")
            interruptible_wait(2)
    finally:
        if cancelled() and not lease:
            try:
                authority.json("/execution/device", dict(runtime.gpu, ready=False, missing=missing))
            except SetupError:
                pass


class ExecutionStart:
    def __init__(self, authority, timing_path, threshold, policy):
        self.authority = authority
        self.timing_path = timing_path
        self.threshold = threshold
        self.policy = policy

    def start(self, manual):
        history = json.loads(self.timing_path.read_bytes()) if self.timing_path.is_file() else []
        return self.authority.json("/execution/start", dict(manual=manual, history=history[-96:],
                                                            threshold=self.threshold, **self.policy))

    def control(self, action):
        return self.authority.json("/execution/control", action)


def execution_lobby(runtime, authority, timing_path, threshold, pairing, policy):
    status = authority.json("/execution/status")
    manager = ExecutionStart(authority, timing_path, threshold, policy)
    if status["plan"]:
        emit(execution=status, execution_manager=manager)
        return status["plan"]
    while True:
        check_cancel()
        status = authority.json("/execution/device", dict(runtime.gpu, ready=True, missing=0))
        emit(execution=status, execution_manager=manager)
        if status["plan"]:
            return status["plan"]
        emit("Copy a pairing link or start now with the devices already available." if pairing else
             "Start now on this PC. To invite guests, configure a private route in Advanced.", stage="planning")
        interruptible_wait(1)


def guest(runtime, args, state, save, state_dir):
    emit("Ready to join. Paste the private pairing link from your host.",
         stage="ready")
    if args.setup_only:
        return
    cache = args.cache or Path(state.get("guest_cache", HOME / "cache"))
    preload = args.preload or (Path(state["preload"]) if state.get("preload") else None)
    ca = args.ca or (Path(state["tunnel_ca"]) if state.get("tunnel_ca") else None)
    invite_text = getattr(args, "invite", None)
    retained = None
    if getattr(args, "resume", False) and state.get("guest_job"):
        retained_path = state_dir / "private" / ("guest-" + state["guest_job"] + ".json")
        retained = json.loads(retained_path.read_bytes())
        invite_text = retained.get("code")
    if invite_text is None and retained is None:
        invite_text = args.invite_file.read_text(encoding="utf-8-sig") if args.invite_file else getpass("Relay invite (hidden): ")
    link = pair_client.decode(invite_text.strip()) if invite_text and invite_text.strip().startswith(pair_client.PREFIX) else None
    previewing = getattr(args, "preview", False)
    pending = None
    if link:
        ca = pair_client.certificate(link, state_dir)
        if not previewing:
            folder = state_dir / "private"
            folder.mkdir(mode=0o700, exist_ok=True)
            retained_path = folder / ("guest-" + link["job"] + ".json")
            pending = json.loads(retained_path.read_bytes()) if retained_path.is_file() else {}
            if pending.get("invite"):
                retained, link = pending, None
            else:
                pending = {"code": invite_text.strip(), "device": pending.get("device") or random.token_urlsafe(32)}
                save_json(retained_path, pending)
                save(guest_job=link["job"])
                emit(job=link["job"])
    began = time.monotonic()
    if link:
        invite = {"url": link["url"], "job": link["job"], "image_id": link["image_id"], "role": "guest"}
        authority = pair_client.PairClient(link, ca, pending.get("device") if pending else None)
        try:
            pairing = authority.json("/pairing/preview")
        except RouteError:
            if not WINDOWS or not urlsplit(link["url"]).hostname.endswith(".ts.net"):
                raise
            try:
                tailscale_connect(save)
                pairing = authority.json("/pairing/preview")
            except (RouteError, SetupError):
                emit("Sign in to Tailscale with your own account and accept the host device share. Then retry this pairing attempt.",
                     stage="network_action", device_share_available=bool(link.get("share")))
                return
        manifest = pairing["manifest"]
        status = {"step": pairing["step"]}
        emit(pairing_host=pairing["host"], pairing_expires=pairing["expires"], device_share_available=False)
    else:
        invite = retained["invite"] if retained else parse_invite(invite_text.strip())
        if retained and retained.get("ca"):
            ca = Path(retained["ca"])
        if retained and state.get("lending_armed"):
            while True:
                check_cancel()
                try:
                    authority, manifest = get_manifest(invite, ca, save)
                    break
                except RouteError:
                    emit("Temporarily disconnected. Retrying the enrolled job.", stage="disconnected")
                    interruptible_wait(3)
        else:
            try:
                authority, manifest = get_manifest(invite, ca, save)
            except RouteError:
                if args.noninteractive or ca or not (ca := path_prompt("PEM certificate from your tunnel host")):
                    raise
                authority, manifest = get_manifest(invite, ca, save)
                save(tunnel_ca=str(ca))
        status = authority.json("/status")
    image = invite["image_id"]
    planning = bool(manifest["training"].get("execution_selection"))
    valid_roles = execution.ROLES[1:] if planning else ("guest",)
    local_image = runtime_provision.worker_id()
    provisioned = image == local_image
    if invite["role"] not in valid_roles or image not in (IMAGE, SHARED_IMAGE, local_image):
        raise SetupError("Request a guest invite for this Relay installer release.")
    archive, files = manifest_files(manifest, invite, runtime_provision.spec_digest() if provisioned else None)
    if provisioned:
        ensure_worker(runtime, image)
    training = manifest["training"]
    if image == SHARED_IMAGE and (manifest["image"].get("archive_kind") != "verified-base"
            or manifest["image"].get("base_id") != IMAGE
            or manifest["image"].get("release_sha256") != SHARED["delta_sha256"]
            or archive["sha256"] != host.IMAGE["archive_sha256"] or archive["bytes"] != host.IMAGE["archive_bytes"]):
        raise SetupError("The shared runtime pin differs from this installer. Ask for the host's matching installer.")
    emit(**training_settings(training, image == SHARED_IMAGE or provisioned), job=manifest["job"],
         dataset_fingerprint=manifest["source"].get("dataset_fingerprint"))
    if retained and retained.get("invite"):
        emit(enrolled=True)
    max_steps = manifest["training"]["max_steps"]
    if status["step"] >= max_steps:
        raise SetupError("This job already completed. Ask the host for a fresh invite.")
    image_reused = runtime.loaded(image)
    cold = not image_reused and not runtime.loaded(IMAGE)
    size = sum(item["bytes"] for item in files) + (archive["bytes"] if cold else 0)
    model_dir = cache / "models" / model_cache_key(manifest, files)
    if previewing:
        remaining = sum(item["bytes"] for item in files
                        if not (model_dir / item["path"]).is_file() and not (cache / item["path"]).is_file())
        if cold and not (cache / archive["path"]).is_file():
            remaining += archive["bytes"]
        emit("Review the workload and click Lend when free.", stage="invite_ready", maximum=max_steps,
             step=status["step"], expected_download=remaining, static_asset_bytes=size)
        return
    lending = getattr(args, "lending", None)
    elastic = bool(training.get("elastic"))
    if planning:
        if link:
            check_cancel()
            granted = authority.json("/pairing/redeem", {})
            if granted["job"] != invite["job"] or granted.get("role") not in valid_roles:
                raise SetupError("The host returned a different job or device slot. Retry the same pairing link.")
            invite.update(role=granted["role"], token=granted["token"])
            save_json(retained_path, {"invite": invite, "ca": str(ca) if ca else None})
            authority = Authority(invite, ca, pin=bool(ca))
            link = None
        emit(enrolled=True, lending_role=invite["role"])
        missing = sum(item["bytes"] for item in ([archive] if cold else []) + files
                      if not (((cache if item is archive else model_dir) / item["path"]).is_file()
                              and ((cache if item is archive else model_dir) / item["path"]).stat().st_size == item["bytes"])
                      and not (item is not archive and (cache / item["path"]).is_file()
                               and (cache / item["path"]).stat().st_size == item["bytes"]))
        if elastic:
            check_cancel()
            save(lending_armed=True, lending_paused=bool(lending and lending.pause.is_set()))
            emit(elastic_lending=True)
        elif not wait_for_selection(runtime, authority, max_steps, missing, lending):
            return
    from contextlib import nullcontext
    with Lease(authority, invite["role"]) if elastic else nullcontext() as lease:
        if lease and not wait_for_selection(runtime, authority, max_steps, missing, lending, lease):
            save(lending_armed=False, lending_paused=False)
            return
        if lease:
            lease.phase = "profiling"
        began = time.monotonic() if planning else began
        emit(f"Authorized release assets to check or download: {size:,} bytes. Assigned examples arrive during training.",
             stage="downloading", total_assets=size)
        if not args.noninteractive:
            print(f"Cache: {cache}. Enter keeps it. Type a path to use another drive.")
            cache = path_prompt("Cache directory", cache)
            preload = path_prompt("Verified USB/LAN preload folder, if supplied", preload)
        cache.mkdir(parents=True, exist_ok=True)
        model_dir = cache / "models" / model_cache_key(manifest, files)
        model_dir.mkdir(parents=True, exist_ok=True)
        save(guest_cache=str(cache), preload=str(preload) if preload else None)
        with app_lock(cache / ".se315.lock"):
            check_cancel()
            choose_storage(runtime, cache, preload, archive, files, image, model_cache=model_dir)
            records = []
            base_path = None
            for item in ([archive] if cold else []) + files:
                transfer_start = time.monotonic()
                if item is archive:
                    path, source, moved = obtain(authority, item, cache, preload)
                else:
                    path, source, moved = obtain(authority, item, model_dir, preload, extra_preloads=(cache,))
                records.append({"file": item["path"], "source": source, "downloaded_bytes": moved,
                                "elapsed_seconds": time.monotonic() - transfer_start})
                if item is archive:
                    base_path = path
            if not cold:
                emit("Reused the pinned worker image." if image_reused else "Reused the existing verified base image.")
            ensure_worker(runtime, image, base_path)
            if link:
                check_cancel()
                pair_client.probe_container(runtime, link, authority, ca, WINDOWS)
                granted = authority.json("/pairing/redeem", {})
                if granted["job"] != invite["job"]:
                    raise SetupError("The host returned a different job. Retry the same pairing link.")
                invite["token"] = granted["token"]
                save_json(retained_path, {"invite": invite, "ca": str(ca) if ca else None})
                authority = Authority(invite, ca, pin=bool(ca))
                emit("Enrolled. You can reopen Relay and rejoin this job without a new link.",
                     stage="enrolled", enrolled=True)
            elif not retained:
                folder = state_dir / "private"
                folder.mkdir(mode=0o700, exist_ok=True)
                save_json(folder / ("guest-" + invite["job"] + ".json"),
                          {"invite": invite, "ca": str(ca) if ca else None})
                save(guest_job=invite["job"])
            lending = getattr(args, "lending", None)
            if lending and GPU_MIN_MIB + lending.reserve > runtime.gpu["total_mib"]:
                raise SetupError("The memory reserve exceeds the selected GPU’s capacity. Reduce it in Advanced settings.")
            if lease:
                lease.phase = "profiling"
                run_elastic_worker(runtime, invite, authority, cache, state_dir, ca=ca, model_source=model_dir,
                                   max_steps=max_steps, lease=lease, lending=lending, training=manifest["training"],
                                   telemetry={"assets": records, "image_reused": image_reused})
                save(lending_armed=False, lending_paused=False)
                return
            backoff = 2
            while True:
                try:
                    worker(runtime, invite, authority, cache, state_dir, ca=ca, model_source=model_dir,
                           prepare_only=args.prepare_only, max_steps=max_steps, lending=lending,
                           training=manifest["training"],
                           telemetry={"assets": records, "image_reused": image_reused,
                                      "asset_and_auth_seconds": round(time.monotonic() - began, 2)})
                    break
                except GpuContention:
                    emit(f"CUDA ran out of memory. Waiting {backoff} seconds before rechecking the selected GPU.",
                         stage="gpu_wait", cuda=False, manual_gpu_start=False)
                    interruptible_wait(backoff)
                    backoff = min(30, backoff * 2)



def tailscale_host(save, port):
    executable = tailscale_connect(save)
    state = json.loads(output(run(executable, "status", "--json")) or "{}")
    target = f"http://127.0.0.1:{port}"
    serving = json.loads(output(run(executable, "serve", "status", "--json")) or "{}")
    if any(serving.get("AllowFunnel", {}).values()):
        raise SetupError("Public Funnel is enabled. Select an existing private HTTPS origin to continue.")
    name = state.get("Self", {}).get("DNSName", "").rstrip(".")
    if not name:
        raise SetupError("Finish Tailscale sign-in and enable MagicDNS and HTTPS on your tailnet.")
    web = serving.get("Web", {})
    root_handler = web.get(f"{name}:443", {}).get("Handlers", {}).get("/", {})
    if root_handler.get("Proxy") != target:
        if web or serving.get("TCP"):
            raise SetupError("Tailscale already serves another app. Preserve its settings and enter a private "
                             "HTTPS origin forwarded to the Relay coordinator.")
        served = run(executable, "serve", "--bg", "--https=443", "--yes", target, timeout=60)
        if served.returncode:
            raise SetupError("Open Tailscale's admin console, enable HTTPS certificates if prompted, then retry "
                             "or enter an existing private HTTPS origin.")
    return "https://" + name


def host_source(args, state, save):
    assets = args.host_assets or (Path(state["host_assets"]) if state.get("host_assets") else None)
    if not args.host_assets and not args.noninteractive:
        if assets is None:
            print("Select your prepared workspace or the private host artifact folder. It needs "
                  "adaptive-worker-final.tar.gz and qwen/ with the pinned model and source data.")
        assets = path_prompt("Prepared workspace or host artifact folder", assets)
    if not assets:
        raise SetupError("Ask the project owner for the verified host artifact folder, then reopen and select it.")
    if (assets / "artifacts").is_dir():
        assets = assets / "artifacts"
    assets = assets.resolve()
    archive = assets / Path(host.IMAGE["archive_path"].replace("\\", "/")).name
    if not getattr(args, "project", None) and (not archive.is_file() or not (assets / "qwen/source.json").is_file()):
        raise SetupError("That folder is missing the pinned worker export or reference assets. Select the prepared "
                         "workspace or a complete host artifact folder.")
    try:
        (getattr(args, "jobs", None) or assets / "jobs").mkdir(parents=True, exist_ok=True)
    except OSError:
        raise SetupError("This host artifact folder is read-only. Copy it to a writable drive and select that copy.") from None
    save(host_assets=str(assets))
    return assets, archive


class HostPairing:
    def __init__(self, authority, endpoint, invite, ca, share, path):
        self.authority = authority
        self.details = {key: invite[key] for key in ("job", "image_id")}
        self.details.update(url=endpoint, ca=ca, share=share)
        self.path = path

    def action(self, action):
        current = self.authority.json("/pairing/manage", {"action": "status"})
        if action == "copy" and current["state"] == "active" and self.path.is_file():
            prior = json.loads(self.path.read_bytes())
            if prior.get("link_id") == current["link_id"]:
                return current, pair_client.encode(dict(self.details, secret=prior["secret"]))
        reply = self.authority.json("/pairing/manage", {"action": "revoke" if action == "revoke" else "generate"})
        secret = reply.pop("secret", None)
        if secret:
            save_json(self.path, {"secret": secret, "link_id": reply["link_id"]})
            return reply, pair_client.encode(dict(self.details, secret=secret))
        self.path.unlink(missing_ok=True)
        return reply, None


def host_setup(runtime, args, state, save, state_dir):
    if args.setup_only:
        return
    project = getattr(args, "project", None)
    if project and not args.host_assets and not state.get("host_assets"):
        args.host_assets = state_dir / "project-assets"
    assets, archive = host_source(args, state, save)
    host.ARTIFACTS, host.PRIVATE, host.EVIDENCE = assets, state_dir / "private", state_dir / "host-evidence"
    host.JOB_ROOT = getattr(args, "jobs", None)
    host.DOCKER = runtime.command
    host.IMAGE["archive_path"] = str(archive)
    mode = getattr(args, "execution", None)
    route = {}
    profile = state_dir / "private" / "route.json"
    if getattr(args, "shared", False):
        route = state.get("verified_host_route", {})
        if profile.is_file() and not route:
            route = json.loads(profile.read_bytes())
    endpoint = args.host_endpoint or route.get("endpoint")
    if getattr(args, "shared", False) and not endpoint and mode != "auto":
        if not WINDOWS:
            raise SetupError("Configure the existing HTTPS/SSH route once in Advanced. Relay can reuse it after the guest verifies it.")
        endpoint = "T"
    route_selection = endpoint
    if not args.host_endpoint and "port" in route:
        args.port = int(route["port"])
    if WINDOWS and endpoint and endpoint.lower() == "t":
        endpoint = tailscale_host(save, args.port)
    if mode == "auto" and not endpoint:
        emit("Only this PC is available. To invite guests, set a private route in Advanced before opening a session.")
    if not args.noninteractive and not endpoint:
        print("Enter runs solo, offline with the verified assets. For a paired job, paste the private HTTPS "
              f"origin already forwarded to this PC on port {args.port}.")
        if WINDOWS:
            print("Type T to use private Tailscale Serve for this job.")
        endpoint = input("Paired HTTPS origin (Enter for solo): ").strip() or None
        if WINDOWS and endpoint and endpoint.lower() == "t":
            endpoint = tailscale_host(save, args.port)
    if endpoint:
        try:
            endpoint = origin(endpoint)
        except ValueError:
            raise SetupError("Enter the private HTTPS origin for your existing tunnel, or use private Tailscale Serve.") from None
    ca_path = getattr(args, "ca", None) or (Path(route["ca"]) if route.get("ca") else None)
    handoff = getattr(args, "share", None)
    if handoff and (not endpoint or not urlsplit(endpoint).hostname.endswith(".ts.net")):
        raise SetupError("A Tailscale device share can be attached only to a Tailscale route.")
    handoff = pair_client.share_url(handoff)
    cache = args.cache or Path(state.get("host_cache", HOME / "host-cache"))
    if not args.noninteractive:
        cache = path_prompt("Host cache directory", cache)
    cache.mkdir(parents=True, exist_ok=True)
    save(host_cache=str(cache))
    try:
        model_files = host.model_files(project)
        model_root = host.model_root(project)
    except (OSError, ValueError, KeyError) as error:
        raise SetupError("The selected notebook model is unavailable. Prepare the pinned model files under host assets.") from error
    for relative, (size, digest) in model_files.items():
        if not verified(model_root / relative, size, digest):
            raise SetupError(f"Host asset {model_root.name}/{relative} is missing or changed. Restore the pinned model.")
    job_key = "automatic_job" if mode == "auto" else "paired_job" if endpoint else "solo_job"
    name = args.job_name or state.get(job_key) or ("installer-" + uuid4().hex[:10])
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", name):
        raise SetupError("Use a job name of 1–40 lowercase letters, digits or hyphens.")
    with app_lock(cache / ".se315.lock"):
        check_cancel()
        save(**{job_key: name})
        existing = (host.job(name) / "host.json").is_file()
        local_image = runtime_provision.worker_id()
        use_shared = bool((endpoint or project or mode) and SHARED)
        if existing:
            image = host.config(name)["image_id"]
        elif project and not archive.is_file() and local_image and runtime.loaded(local_image):
            image = local_image
        else:
            image = SHARED_IMAGE if use_shared else IMAGE
        provisioned = bool(local_image and image == local_image)
        if image is None or image not in (IMAGE, SHARED_IMAGE, local_image):
            raise SetupError("This retained job requires its matching Relay worker release.")
        if not provisioned and not archive.is_file() and (not project or endpoint or not runtime.loaded(image)):
            raise SetupError("The verified worker archive is required for a cold start or a private shared session. "
                             "Restore it to the host asset folder.")
        if not provisioned and not runtime.loaded(image) and not runtime.loaded(IMAGE):
            runtime.import_space(20 * GIB)
            if not verified(archive, host.IMAGE["archive_bytes"], host.IMAGE["archive_sha256"]):
                raise SetupError("The host worker archive failed verification. Copy the exact export from the project owner.")
        ensure_worker(runtime, image, archive)
        if (host.job(name) / "host.json").is_file():
            host.start(name)
            past = json.loads((host.job(name) / "manifest.json").read_text())
            if host.request(name)["step"] >= past["training"]["max_steps"] and not args.job_name:
                runtime.call("stop", host.config(name)["container"])
                runtime.call("rm", host.config(name)["container"])
                name = "installer-" + uuid4().hex[:10]
                save(**{job_key: name})
        if not (host.job(name) / "host.json").is_file():
            emit("Preparing the bounded job from the verified host assets.", stage="starting")
            if use_shared or provisioned:
                ensure_worker(runtime, local_image if provisioned else SHARED_IMAGE, archive)
                batch = getattr(args, "batch", 8)
                roles = execution.ROLES[:batch] if endpoint and mode else ("host", "guest") if endpoint else ("host",)
                host.create(name, args.port, args.steps, False, batch=batch, workers=",".join(roles),
                            policy=("adaptive" if mode == "auto" else getattr(args, "policy", "adaptive")) if endpoint else "equal",
                            prefetch=getattr(args, "prefetch", "on"), delivery=getattr(args, "delivery", "bundle"),
                            pairing_host=socket.gethostname()[:80] if endpoint and getattr(args, "shared", False) else None,
                            project=project, execution=mode,
                            worker_optimization=getattr(args, "worker_optimization", None),
                            provisioned_image=local_image if provisioned else None)
            else:
                host.create(name, args.port, args.steps, False, batch=getattr(args, "batch", 8),
                            workers="host,guest" if endpoint else "host")
        config = host.config(name)
        manifest = json.loads((host.job(name) / "manifest.json").read_text())
        emit(checkpoint=str(host.job(name) / "state.sqlite"), job=name, coordinator_job=manifest["job"],
             dataset_fingerprint=manifest["source"].get("dataset_fingerprint"),
             maximum=manifest["training"]["max_steps"],
             **training_settings(manifest["training"], manifest["image"]["id"] in (SHARED_IMAGE, local_image)))
        local_url = f"http://127.0.0.1:{config['port']}"
        secrets = json.loads((host.job(name) / "secrets.json").read_text())
        invite = {"url": local_url, "token": secrets["host"], "role": "host",
                  "job": manifest["job"], "image_id": manifest["image"]["id"]}
        authority = Authority(invite)
        try:
            if endpoint and manifest.get("host_pairing_module_sha256"):
                host.PRIVATE.mkdir(mode=0o700, exist_ok=True)
                pending_handoff = host.PRIVATE / f"{name}-route.json"
                if not handoff and pending_handoff.is_file():
                    handoff = json.loads(pending_handoff.read_bytes()).get("share")
                if handoff:
                    save_json(pending_handoff, {"share": handoff})
                try:
                    certificate = ca_path.read_text(encoding="ascii") if ca_path else None
                    # Apply identical limits on the sender before a code can be copied.
                    pair_client.decode(pair_client.encode(dict(
                        url=endpoint, job=invite["job"], image_id=invite["image_id"],
                        secret="A" * 43, ca=certificate, share=handoff)))
                except OSError:
                    raise SetupError("Choose the PEM certificate for the existing HTTPS tunnel in Advanced.") from None
                if route_selection.lower() == "t":
                    try:
                        Authority(dict(invite, url=endpoint)).json("/pairing/manage", {"action": "status"})
                    except SetupError:
                        raise SetupError("Tailscale Serve could not reach this job. Check sign-in, HTTPS certificates and the forwarded coordinator port.") from None
                manager = HostPairing(authority, endpoint, invite, certificate, handoff,
                                      host.PRIVATE / f"{name}-pairing.json")
                emit("Copy one private pairing link for your guest.", pairing_manager=manager, invite_available=True)
            elif endpoint:
                # A reverse SSH tunnel may expose HTTPS from the guest side only.
                guest_invite = dict(invite, url=endpoint, token=secrets["guest"], role="guest")
                host.PRIVATE.mkdir(mode=0o700, exist_ok=True)
                path = host.PRIVATE / f"{name}-guest.invite"
                descriptor = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
                with os.fdopen(descriptor, "w", encoding="ascii") as file:
                    file.write("relay:" + base64.urlsafe_b64encode(json.dumps(guest_invite).encode()).decode().rstrip("="))
                if graphical():
                    emit("The guest invite is available. Send it privately.", invite_path=path)
                else:
                    print(f"Send this invite privately: {path}")
                if urlsplit(endpoint).hostname.endswith(".ts.net"):
                    emit("Share this host device with your guest in Tailscale if they do not already have access.")
            manifest_files(authority.json("/manifest"), invite)
            check_space(cache, GIB // 2, "host example cache volume")
            final = {}
            plan = None
            timings = None
            timing_path = state_dir / "private" / "device-performance.json"
            if manifest["training"].get("execution_selection"):
                plan = execution_lobby(runtime, authority, timing_path, getattr(args, "threshold", execution.BENEFIT), endpoint,
                                       getattr(args, "elastic_policy", {}))
            if not project or authority.json("/status")["step"] < manifest["training"]["max_steps"]:
                options = dict(network="container:" + config["container"], worker_url="http://127.0.0.1:8765",
                               model_source=model_root, prepare_only=args.prepare_only,
                               max_steps=manifest["training"]["max_steps"], training=manifest["training"])
                if manifest["training"].get("elastic"):
                    with Lease(authority, "host") as lease:
                        run_elastic_worker(runtime, invite, authority, cache, state_dir, lease=lease, **options)
                else:
                    worker(runtime, invite, authority, cache, state_dir, **options)
            if plan:
                timings = authority.json("/execution/history")
        finally:
            try:
                final = authority.json("/status")
                job_update(final, manifest["training"]["max_steps"])
                if endpoint and (route_selection.lower() == "t" or any(r != "host" for r in final.get("clients", {}))
                                 or any(d["role"] != "host" for d in final.get("execution", {}).get("devices", []))):
                    save(verified_host_route={"endpoint": route_selection, "port": config["port"],
                                              "ca": str(ca_path) if ca_path else None})
            except SetupError:
                pass
            runtime.call("stop", config["container"])
            runtime.call("rm", config["container"])
        export_seconds = 0
        if project:
            check_cancel()
            export_started = time.monotonic()
            emit("Exporting the PEFT adapter and recording its evaluation.", stage="exporting")
            runner = Path(project_job.__file__).resolve()
            workload = host.workload_module(name, manifest)
            extra = host.project_security(manifest["training"], config["image_id"])
            for module in ("model_profiles.py", "pytorch_workload.py", "torch_recipe.py"):
                pin = manifest.get("execution_modules", {}).get(module)
                if not pin:
                    continue
                model_module = host.job(name) / module
                if host.sha(model_module) != pin:
                    raise SetupError("The workload loader differs from this job's pinned implementation.")
                extra += ["--mount", f"type=bind,source={model_module},target=/app/{module},readonly"]
            host.docker("run", "--rm", "--network", "none", *host.container_owner(), *host.job_mounts(),
                        *host.project_mounts(project), "--mount", f"type=bind,source={runner},target=/app/project_job.py,readonly",
                        "--mount", f"type=bind,source={workload},target=/app/train.py,readonly",
                        *extra, config["image_id"], "python", "/app/project_job.py", "/large/jobs/" + host.job(name).name,
                        "/submitted")
            export_seconds = time.monotonic() - export_started
            emit("Training and adapter export complete.", stage="complete", adapter_path=str(host.job(name) / "adapter"))
        if plan and final.get("step") == manifest["training"]["max_steps"]:
            emit(execution_elapsed=round(time.time() - plan["started_unix"], 2))
            if timings:
                for timing in timings:
                    if timing["local"]:
                        timing["export"] = round(export_seconds, 2)
                previous = json.loads(timing_path.read_bytes()) if timing_path.is_file() else []
                timing_path.parent.mkdir(mode=0o700, exist_ok=True)
                save_json(timing_path, (previous + timings)[-96:])



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=("host", "guest"))
    for option in ("state-dir", "cache", "preload", "ca", "invite-file", "host-assets"):
        parser.add_argument("--" + option, type=lambda path: Path(path).expanduser().resolve())
    parser.add_argument("--job-name")
    parser.add_argument("--host-endpoint")
    parser.add_argument("--policy", choices=("adaptive", "equal"), default="adaptive")
    parser.add_argument("--delivery", choices=("bundle", "individual"), default="bundle")
    parser.add_argument("--prefetch", choices=("on", "off"), default="on")
    parser.add_argument("--steps", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--port", type=int, default=8871)
    parser.add_argument("--setup-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--noninteractive", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    state_dir = args.state_dir or HOME
    state_dir.mkdir(parents=True, exist_ok=True)
    file = state_dir / "setup.json"
    with app_lock(state_dir / "setup.lock"):
        state = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}

        def save(**updates):
            state.update(updates)
            save_json(file, state)

        role = select_role(state, args.role)
        save(role=role)
        if state.get("pending"):
            print(f"Resuming setup at {state['pending']}.")
        runtime = Runtime(IMAGE, save)
        (guest if role == "guest" else host_setup)(runtime, args, state, save, state_dir)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nRelay interrupted. Reopen it to reuse the setup and any partial downloads.")
        raise SystemExit(130) from None
    except (EOFError, SetupError) as error:
        print(str(error) or "Setup closed. Reopen Relay to continue.")
        raise SystemExit(1) from None
    except (AssertionError, ValueError, RuntimeError, OSError, KeyError, subprocess.SubprocessError) as error:
        print(f"Setup could not finish ({type(error).__name__}). Check the selected paths, Docker and "
              "network, then reopen Relay. For host setup, verify the job folder and pinned host assets.")
        raise SystemExit(1) from None
