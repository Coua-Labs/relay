"""Thin CLI for Relay reusing the authenticated local controller and SDK."""

import argparse
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

if __package__:
    from .relay_paths import state_dir
else:
    from relay_paths import state_dir

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_OFFLINE = 3
EXIT_DETACHED = 130

HERE = Path(__file__).resolve().parent
WINDOWS = os.name == "nt"
DEFAULT_STATE_DIR = state_dir()

SECRET_KEYS = {"key", "token", "invite", "secret", "password", "private_key", "pairing_link"}
ALLOWED_CONFIG_KEYS = {
    "schema_version", "workload", "batch_size", "steps", "epochs", "learning_rate",
    "seed", "validation_rows", "checkpoint_interval", "hidden_dim", "samples",
}
ALLOWED_WORKLOADS = {"tabular-mlp", "vision-cnn"}
FORBIDDEN_CONFIG_KEYS = {"command", "cmd", "exec", "eval", "shell", "script", "python", "code"}


def redact(value):
    """Strip secrets, keys, tokens, and pairing links from output structures."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            kl = str(k).lower()
            if kl in SECRET_KEYS or any(s in kl for s in ("secret", "token", "password")):
                continue
            out[k] = redact(v)
        return out
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, str):
        if any(prefix in value for prefix in ("relay-pair:", "relay:", "se315-pair:", "se315:")):
            return "<REDACTED_PAIRING_SECRET>"
        return value
    return value


def app_version():
    release_file = HERE / "release.json"
    if release_file.is_file():
        try:
            data = json.loads(release_file.read_text(encoding="utf-8"))
            if data.get("version"):
                return str(data["version"])
        except Exception:
            pass
    try:
        from importlib.metadata import version
        return version("relay-training")
    except Exception:
        return "0.7.1-dev"


def controller_discovery(state_dir):
    discovery = Path(state_dir) / "gui-service.json"
    if not discovery.is_file():
        return None
    try:
        info = json.loads(discovery.read_text(encoding="utf-8"))
        if isinstance(info.get("port"), int) and isinstance(info.get("key"), str):
            return info
    except Exception:
        return None
    return None


class ControllerOffline(Exception):
    pass


class ApiError(Exception):
    pass


class ControllerClient:
    def __init__(self, state_dir):
        self.state_dir = Path(state_dir).resolve()
        self.opener = build_opener(ProxyHandler({}))

    def _connect(self):
        info = controller_discovery(self.state_dir)
        if not info:
            raise ControllerOffline(
                f"Relay controller is offline (no gui-service.json in {self.state_dir}). "
                "Start the local app with `relay ui` or `relay ui --no-browser`."
            )
        return f"http://127.0.0.1:{info['port']}", info["key"]

    def request_bytes(self, route, payload=None, *, timeout=20):
        base, key = self._connect()
        headers = {"X-SE315-Key": key}
        data = None
        if payload is not None:
            headers["Origin"] = base
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode("utf-8")
        req = Request(base + route, data=data, headers=headers)
        try:
            with self.opener.open(req, timeout=timeout) as resp:
                return resp.read()
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                msg = json.loads(body).get("error", body)
            except Exception:
                msg = body or f"HTTP {exc.code}"
            raise ApiError(f"Controller returned HTTP {exc.code}: {msg}") from None
        except (URLError, OSError):
            raise ControllerOffline(
                f"Relay controller is not reachable at {base}. "
                "Start it with `relay ui` or `relay ui --no-browser`."
            ) from None

    def json(self, route, payload=None, *, timeout=20):
        raw = self.request_bytes(route, payload=payload, timeout=timeout)
        return json.loads(raw.decode("utf-8"))


def validate_declarative_config(data):
    if not isinstance(data, dict):
        raise ValueError("Configuration must be a JSON object.")
    bad_forbidden = FORBIDDEN_CONFIG_KEYS & set(data.keys())
    if bad_forbidden:
        raise ValueError(f"Forbidden executable keys in config: {', '.join(sorted(bad_forbidden))}.")
    unknown = set(data.keys()) - ALLOWED_CONFIG_KEYS
    if unknown:
        raise ValueError(f"Unknown configuration keys: {', '.join(sorted(unknown))}.")
    if data.get("schema_version") != 1:
        raise ValueError("schema_version must be 1.")
    workload = data.get("workload")
    if workload not in ALLOWED_WORKLOADS:
        raise ValueError(f"Unsupported workload {workload!r}. Supported: {', '.join(sorted(ALLOWED_WORKLOADS))}.")
    batch = data.get("batch_size", 32)
    if type(batch) is not int or not 1 <= batch <= 2048:
        raise ValueError("batch_size must be an integer between 1 and 2048.")
    epochs = data.get("epochs", 1)
    if type(epochs) is not int or not 1 <= epochs <= 100:
        raise ValueError("epochs must be an integer between 1 and 100.")
    lr = data.get("learning_rate", 0.01)
    if not isinstance(lr, (int, float)) or isinstance(lr, bool) or not 0 < float(lr) <= 1.0:
        raise ValueError("learning_rate must be a number in (0, 1.0].")
    seed = data.get("seed", 315)
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    samples = data.get("samples", 128)
    if type(samples) is not int or samples < batch or samples > 4096:
        raise ValueError("samples must be an integer between batch_size and 4096.")
    val_rows = data.get("validation_rows", 32)
    if type(val_rows) is not int or not 4 <= val_rows <= 512:
        raise ValueError("validation_rows must be an integer between 4 and 512.")
    hidden_dim = data.get("hidden_dim", 32)
    if type(hidden_dim) is not int or not 4 <= hidden_dim <= 256:
        raise ValueError("hidden_dim must be an integer between 4 and 256.")
    ckpt = data.get("checkpoint_interval", 0)
    if type(ckpt) is not int or ckpt < 0:
        raise ValueError("checkpoint_interval must be a non-negative integer.")
    return {
        "schema_version": 1,
        "workload": workload,
        "batch_size": batch,
        "epochs": epochs,
        "learning_rate": float(lr),
        "seed": seed,
        "samples": samples,
        "validation_rows": val_rows,
        "hidden_dim": hidden_dim,
        "checkpoint_interval": ckpt,
    }


def submit_declarative_config(cfg, state_dir):
    """Build a bundled declarative PyTorch workload and submit via relay SDK."""
    try:
        import torch
        from torch import nn
        from torch.utils.data import TensorDataset
    except ImportError as exc:
        raise ApiError(
            "Submitting a declarative PyTorch config requires torch and relay in the active Python environment. "
            "Run via your training Python environment (e.g. `python -m relay_cli jobs submit --config ...`)."
        ) from exc

    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    if str(HERE.parent) not in sys.path:
        sys.path.insert(0, str(HERE.parent))
    import relay

    prev_state = os.environ.get("RELAY_STATE_DIR")
    os.environ["RELAY_STATE_DIR"] = str(Path(state_dir).resolve())
    try:
        gen = torch.Generator().manual_seed(cfg["seed"])
        if cfg["workload"] == "tabular-mlp":
            n_train, n_val, n_feat = cfg["samples"], cfg["validation_rows"], 10
            w_true = torch.randn(n_feat, 1, generator=gen)
            x_train = torch.randn(n_train, n_feat, generator=gen)
            y_train = x_train @ w_true + 0.1 * torch.randn(n_train, 1, generator=gen)
            x_val = torch.randn(n_val, n_feat, generator=gen)
            y_val = x_val @ w_true + 0.1 * torch.randn(n_val, 1, generator=gen)
            model = nn.Sequential(
                nn.Linear(n_feat, cfg["hidden_dim"]),
                nn.ReLU(),
                nn.Linear(cfg["hidden_dim"], 1),
            )
            job = relay.train(
                model,
                TensorDataset(x_train, y_train),
                validation_dataset=TensorDataset(x_val, y_val),
                loss_fn="mse",
                optimizer="adamw",
                learning_rate=cfg["learning_rate"],
                batch_size=cfg["batch_size"],
                epochs=cfg["epochs"],
                checkpoint_interval=cfg["checkpoint_interval"],
            )
        else:
            n_train, n_val = cfg["samples"], cfg["validation_rows"]
            x_train = torch.randn(n_train, 1, 28, 28, generator=gen)
            y_train = torch.randint(0, 10, (n_train,), generator=gen)
            x_val = torch.randn(n_val, 1, 28, 28, generator=gen)
            y_val = torch.randint(0, 10, (n_val,), generator=gen)
            model = nn.Sequential(
                nn.Conv2d(1, 8, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Flatten(),
                nn.Linear(8 * 14 * 14, 10),
            )
            job = relay.train(
                model,
                TensorDataset(x_train, y_train),
                validation_dataset=TensorDataset(x_val, y_val),
                loss_fn="cross_entropy",
                optimizer="adamw",
                learning_rate=cfg["learning_rate"],
                batch_size=cfg["batch_size"],
                epochs=cfg["epochs"],
                checkpoint_interval=cfg["checkpoint_interval"],
            )
        return {"id": job.id, "workload": cfg["workload"], "status": "submitted"}
    finally:
        if prev_state is None:
            os.environ.pop("RELAY_STATE_DIR", None)
        else:
            os.environ["RELAY_STATE_DIR"] = prev_state


def cmd_doctor(args):
    checks = {
        "version": app_version(),
        "python": platform.python_version(),
        "python_ok": sys.version_info >= (3, 11),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "state_dir": str(Path(args.state_dir).resolve()),
    }
    # GPU check
    smi = shutil.which("nvidia-smi")
    if smi:
        res = subprocess.run([smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5)
        checks["gpu"] = res.stdout.strip().splitlines() if res.returncode == 0 else []
    else:
        checks["gpu"] = []
    # Docker check
    docker_cli = shutil.which("docker")
    if docker_cli:
        res = subprocess.run([docker_cli, "info", "--format", "{{json .}}"], capture_output=True, text=True, timeout=6)
        if res.returncode == 0:
            info = json.loads(res.stdout)
            status_pairs = info.get("DriverStatus") or []
            containerd = any(
                isinstance(p, list) and len(p) >= 2 and str(p[0]).lower() == "driver-type"
                and "containerd.snapshotter" in str(p[1]).lower()
                for p in status_pairs
            ) or str(info.get("Driver", "")).lower() == "overlayfs"
            checks["docker"] = {
                "available": True,
                "version": info.get("ServerVersion"),
                "os_type": info.get("OSType"),
                "driver": info.get("Driver"),
                "containerd_image_store": containerd,
            }
        else:
            checks["docker"] = {"available": False, "error": "Docker daemon not running"}
    else:
        checks["docker"] = {"available": False, "error": "docker CLI not found"}
    # Controller check
    client = ControllerClient(args.state_dir)
    try:
        st = redact(client.json("/api/status", timeout=3))
        checks["controller"] = {"online": True, "stage": st.get("stage"), "busy": st.get("busy")}
    except ControllerOffline:
        checks["controller"] = {"online": False}
    except ApiError as exc:
        checks["controller"] = {"online": False, "error": str(exc)}

    if args.json:
        print(json.dumps(redact(checks), indent=2))
    else:
        print(f"Relay {checks['version']} | Python {checks['python']} | {checks['os']}")
        print(f"GPUs: {', '.join(checks['gpu']) if checks['gpu'] else 'None detected'}")
        dk = checks["docker"]
        if dk.get("available"):
            store = "containerd image store" if dk.get("containerd_image_store") else f"classic store ({dk.get('driver')}) — enable containerd-snapshotter"
            print(f"Docker: {dk.get('version')} ({dk.get('os_type')}, {store})")
        else:
            print(f"Docker: unavailable ({dk.get('error')})")
        ctl = checks["controller"]
        print(f"Controller ({checks['state_dir']}): {'online' if ctl.get('online') else 'offline (start with `relay ui`)'}")
    return EXIT_OK


def cmd_ui(args):
    gui_script = HERE / "gui.py"
    if Path(__file__).name == "relay_cli.py":
        root = os.environ.get("RELAY_INSTALL_ROOT")
        if WINDOWS:
            base = Path(root) if root else Path(os.environ["LOCALAPPDATA"]) / "Relay"
            launcher = base / "bin" / "relay.cmd"
        else:
            launcher = (Path(root) / "bin" if root else Path.home() / ".local/bin") / "relay-desktop"
        if not launcher.is_file():
            print("Install Relay Desktop before using relay ui.", file=sys.stderr)
            return EXIT_ERROR
        cmd = [str(launcher), "ui"]
    else:
        cmd = [sys.executable, "-E", "-X", "utf8", str(gui_script)]
    cmd += ["--state-dir", str(Path(args.state_dir).resolve())]
    if args.no_browser:
        cmd.append("--no-browser")
    if args.gui_port:
        cmd += ["--gui-port", str(args.gui_port)]
    return subprocess.call(cmd)


def cmd_status(args):
    client = ControllerClient(args.state_dir)
    st = redact(client.json("/api/status"))
    if args.json:
        print(json.dumps(st, indent=2))
    else:
        print(f"Stage: {st.get('stage') or 'idle'} | Busy: {bool(st.get('busy'))} | Role: {st.get('role') or 'none'}")
        if st.get("run_id") or st.get("job"):
            print(f"Job: {st.get('run_id') or st.get('job')} | Model: {st.get('model') or '—'} | Updates: {st.get('step', 0)}/{st.get('maximum') or '?'}")
        if st.get("message"):
            print(f"Message: {st['message']}")
    return EXIT_OK


def cmd_devices(args):
    client = ControllerClient(args.state_dir)
    st = redact(client.json("/api/status"))
    execution = st.get("execution") or {}
    clients = st.get("clients") or {}
    devices = execution.get("devices") or []
    contributions = execution.get("contributions") or {}
    rows = []
    seen = set()
    for d in devices:
        r = d.get("role")
        seen.add(r)
        c = clients.get(r, {})
        rows.append({
            "role": r,
            "gpu": c.get("gpu_name") or d.get("name"),
            "status": d.get("lifecycle") or ("ready" if d.get("ready") else "waiting"),
            "free_vram_mib": c.get("free_vram_mib", d.get("free_mib")),
            "total_vram_mib": c.get("total_vram_mib", d.get("total_mib")),
            "contributions": contributions.get(r, 0),
        })
    for r, c in clients.items():
        if r not in seen:
            rows.append({
                "role": r,
                "gpu": c.get("gpu_name"),
                "status": c.get("phase") or "unknown",
                "free_vram_mib": c.get("free_vram_mib"),
                "total_vram_mib": c.get("total_vram_mib"),
                "contributions": contributions.get(r, 0),
            })
    if not rows and st.get("gpu"):
        g = st["gpu"]
        rows.append({
            "role": "host",
            "gpu": g.get("name"),
            "status": "local",
            "free_vram_mib": g.get("free_mib"),
            "total_vram_mib": g.get("total_mib"),
            "contributions": 0,
        })
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        if not rows:
            print("No devices reported yet.")
        for row in rows:
            vram = f"{row['free_vram_mib']}/{row['total_vram_mib']} MiB free" if row["free_vram_mib"] is not None else "VRAM n/a"
            print(f"{row['role']:<8} | {row['gpu'] or 'GPU':<28} | {row['status']:<12} | {row['contributions']} commits | {vram}")
    return EXIT_OK


def cmd_jobs_list(args):
    client = ControllerClient(args.state_dir)
    st = redact(client.json("/api/status"))
    items = []
    for q in st.get("queue") or []:
        items.append({"id": q.get("id"), "model": q.get("model"), "status": "queued"})
    for h in st.get("history") or []:
        items.append({
            "id": h.get("id"),
            "model": h.get("model") or h.get("dataset"),
            "status": h.get("status"),
            "workload_contract": h.get("workload_contract"),
            "started_at": h.get("started_at"),
        })
    if args.json:
        print(json.dumps(items, indent=2))
    else:
        if not items:
            print("No jobs recorded.")
        for item in items:
            print(f"{item['id']} | {item.get('status') or '—':<10} | {item.get('model') or '—'}")
    return EXIT_OK


def _validate_job_id(job_id):
    if not re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", job_id or ""):
        raise ValueError("Invalid JOB_ID format.")
    return job_id


def cmd_jobs_show(args):
    job_id = _validate_job_id(args.job_id)
    client = ControllerClient(args.state_dir)
    data = {}
    try:
        data["report"] = redact(client.json(f"/api/report/{job_id}"))
    except ApiError:
        pass
    try:
        data["project"] = redact(client.json(f"/api/project-status/{job_id}"))
    except ApiError:
        pass
    if not data:
        raise ApiError(f"Job '{job_id}' not found.")
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        rep = data.get("report") or {}
        proj = data.get("project") or {}
        print(f"Job: {job_id}")
        print(f"Status: {proj.get('status') or rep.get('status') or 'unknown'}")
        print(f"Model: {rep.get('model') or proj.get('model') or '—'}")
        print(f"Updates: {len(rep.get('updates') or [])}")
        if rep.get("elapsed_seconds") is not None:
            print(f"Elapsed: {rep['elapsed_seconds']:.2f}s")
        if rep.get("held_out_loss") is not None:
            print(f"Held-out loss: {rep['held_out_loss']:.4f}")
        if rep.get("held_out_metrics"):
            print(f"Held-out metrics: {json.dumps(rep['held_out_metrics'])}")
        artifact = proj.get("adapter_path") or rep.get("artifact_path")
        if artifact:
            print(f"Artifact: {artifact}")
    return EXIT_OK


def cmd_jobs_watch(args):
    job_id = _validate_job_id(args.job_id)
    client = ControllerClient(args.state_dir)
    terminal = {"completed", "complete", "failed", "cancelled", "stopped", "error"}
    last_line = None
    try:
        while True:
            try:
                info = redact(client.json(f"/api/project-status/{job_id}"))
                status = info.get("status", "unknown")
                step = info.get("step", 0)
                maximum = info.get("maximum") or info.get("steps") or "?"
            except ApiError:
                rep = redact(client.json(f"/api/report/{job_id}"))
                status = rep.get("status", "unknown")
                step = len(rep.get("updates") or [])
                maximum = (rep.get("training") or {}).get("max_steps") or "?"
                info = rep
            if args.json:
                snapshot = {"id": job_id, "status": status, "step": step, "maximum": maximum}
                line = json.dumps(snapshot)
                if line != last_line:
                    print(line, flush=True)
                    last_line = line
            else:
                line = f"{job_id} | {status} | updates {step}/{maximum}"
                if line != last_line:
                    print(line, flush=True)
                    last_line = line
            if str(status).lower() in terminal:
                return EXIT_OK if str(status).lower() in ("completed", "complete") else EXIT_ERROR
            time.sleep(max(0.2, args.interval))
    except KeyboardInterrupt:
        print("Detached from watch. Job continues running on the controller.", file=sys.stderr)
        return EXIT_DETACHED


def cmd_jobs_submit(args):
    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        print(f"Configuration file not found: {cfg_path}", file=sys.stderr)
        return EXIT_USAGE
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        cfg = validate_declarative_config(raw)
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"Invalid configuration: {exc}", file=sys.stderr)
        return EXIT_USAGE
    # Verify controller is online before building tensors
    ControllerClient(args.state_dir).json("/api/status", timeout=5)
    result = submit_declarative_config(cfg, args.state_dir)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Submitted job {result['id']} ({result['workload']}). Watch with: relay jobs watch {result['id']}")
    return EXIT_OK


def cmd_jobs_export(args):
    job_id = _validate_job_id(args.job_id)
    fmt = args.format
    client = ControllerClient(args.state_dir)
    raw = client.request_bytes(f"/api/report/{job_id}.{fmt}")
    if fmt == "json":
        cleaned = json.dumps(redact(json.loads(raw.decode("utf-8"))), indent=2) + "\n"
        out_bytes = cleaned.encode("utf-8")
    else:
        out_bytes = raw
    if args.out:
        Path(args.out).write_bytes(out_bytes)
    else:
        sys.stdout.buffer.write(out_bytes)
        sys.stdout.buffer.flush()
    return EXIT_OK


def cmd_jobs_cancel(args):
    job_id = _validate_job_id(args.job_id)
    if not args.yes:
        print("Cancellation requires explicit confirmation. Re-run with --yes.", file=sys.stderr)
        return EXIT_USAGE
    client = ControllerClient(args.state_dir)
    st = client.json("/api/status")
    queued_ids = {q.get("id") for q in (st.get("queue") or [])}
    if job_id in queued_ids:
        res = redact(client.json("/api/project-cancel", {"id": job_id}))
    elif st.get("run_id") == job_id or st.get("project_id") == job_id:
        res = redact(client.json("/api/stop", {"id": job_id}))
    else:
        raise ApiError(f"Job '{job_id}' is neither active nor queued.")
    if args.json:
        print(json.dumps({"id": job_id, "cancelled": True, "stage": res.get("stage")}, indent=2))
    else:
        print(f"Cancellation requested for {job_id}.")
    return EXIT_OK


def cmd_jobs_resume(args):
    job_id = _validate_job_id(args.job_id)
    client = ControllerClient(args.state_dir)
    st = client.json("/api/status")
    if not st.get("can_resume"):
        raise ApiError("No resumable retained job is available on the controller.")
    if st.get("job") != job_id and st.get("run_id") != job_id:
        raise ApiError(f"Retained resumable job is '{st.get('job') or st.get('run_id')}', not '{job_id}'.")
    res = redact(client.json("/api/start", {"role": st.get("role") or "auto", "action": "resume", "expected_id": job_id, "settings": {}}))
    if args.json:
        print(json.dumps({"id": job_id, "resumed": True, "stage": res.get("stage")}, indent=2))
    else:
        print(f"Resumed job {job_id}.")
    return EXIT_OK


def cmd_runtime(args):
    client = ControllerClient(args.state_dir)
    action = args.runtime_command
    try:
        if action == "status":
            result = client.json("/api/runtime")
        else:
            result = client.json("/api/runtime", {"action": action})
            previous = None
            while result["busy"]:
                message = result.get("message")
                if message and message != previous and not args.json:
                    print(message, flush=True)
                previous = message
                time.sleep(1)
                result = client.json("/api/runtime")
        if args.json:
            print(json.dumps(result))
        else:
            print(result.get("message") or ("GPU runtime ready." if result.get("installed")
                                            else "GPU runtime not installed. Run relay runtime setup."))
        return EXIT_OK if action == "status" or (result.get("stage") == "ready" and result.get("installed")) else EXIT_ERROR
    except KeyboardInterrupt:
        if action != "status":
            client.json("/api/runtime", {"action": "cancel"})
        return 130


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--state-dir", type=Path, default=argparse.SUPPRESS, help="Relay controller state directory")
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit clean machine-readable JSON")

    parser = argparse.ArgumentParser(prog="relay", description="Relay distributed GPU training CLI")
    parser.add_argument("--version", "-V", action="store_true", help="Show Relay version and exit")
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR, help="Relay controller state directory")
    parser.add_argument("--json", action="store_true", help="Emit clean machine-readable JSON")
    sub = parser.add_subparsers(dest="command")

    p_doc = sub.add_parser("doctor", parents=[common], help="Check local GPU, Docker image store, and controller")
    p_doc.set_defaults(func=cmd_doctor)

    p_ui = sub.add_parser("ui", parents=[common], help="Open or start the local Relay web UI")
    p_ui.add_argument("--no-browser", action="store_true", help="Start controller without opening a browser window")
    p_ui.add_argument("--gui-port", type=int, default=0, help="Bind local controller on a specific port")
    p_ui.set_defaults(func=cmd_ui)

    p_status = sub.add_parser("status", parents=[common], help="Show local controller status")
    p_status.set_defaults(func=cmd_status)

    p_dev = sub.add_parser("devices", parents=[common], help="List reported GPUs and contributions")
    p_dev.set_defaults(func=cmd_devices)

    p_runtime = sub.add_parser("runtime", parents=[common], help="Manage the GPU worker runtime")
    r_sub = p_runtime.add_subparsers(dest="runtime_command", required=True)
    for operation in ("status", "setup", "verify"):
        r_sub.add_parser(operation, parents=[common]).set_defaults(func=cmd_runtime)

    p_jobs = sub.add_parser("jobs", help="Inspect, watch, submit, and export training jobs")
    j_sub = p_jobs.add_subparsers(dest="jobs_command", required=True)

    j_list = j_sub.add_parser("list", parents=[common], help="List queued and historical jobs")
    j_list.set_defaults(func=cmd_jobs_list)

    j_show = j_sub.add_parser("show", parents=[common], help="Show details for a job")
    j_show.add_argument("job_id", metavar="JOB_ID")
    j_show.set_defaults(func=cmd_jobs_show)

    j_watch = j_sub.add_parser("watch", parents=[common], help="Watch job progress (Ctrl+C detaches safely)")
    j_watch.add_argument("job_id", metavar="JOB_ID")
    j_watch.add_argument("--interval", type=float, default=1.0, help="Polling interval in seconds")
    j_watch.set_defaults(func=cmd_jobs_watch)

    j_submit = j_sub.add_parser("submit", parents=[common], help="Submit a declarative bundled workload config")
    j_submit.add_argument("--config", required=True, type=Path, help="Path to declarative JSON config")
    j_submit.set_defaults(func=cmd_jobs_submit)

    j_export = j_sub.add_parser("export", parents=[common], help="Export a job report as JSON or CSV")
    j_export.add_argument("job_id", metavar="JOB_ID")
    j_export.add_argument("--format", choices=("json", "csv"), default="json")
    j_export.add_argument("--out", type=Path, help="Optional output file path (defaults to stdout)")
    j_export.set_defaults(func=cmd_jobs_export)

    j_cancel = j_sub.add_parser("cancel", parents=[common], help="Cancel an active or queued job")
    j_cancel.add_argument("job_id", metavar="JOB_ID")
    j_cancel.add_argument("--yes", action="store_true", help="Confirm cancellation")
    j_cancel.set_defaults(func=cmd_jobs_cancel)

    j_resume = j_sub.add_parser("resume", parents=[common], help="Resume a retained interrupted job")
    j_resume.add_argument("job_id", metavar="JOB_ID")
    j_resume.set_defaults(func=cmd_jobs_resume)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        ver = app_version()
        if args.json:
            print(json.dumps({"version": ver}))
        else:
            print(f"relay {ver}")
        return EXIT_OK
    if not getattr(args, "func", None):
        parser.print_help()
        return EXIT_USAGE
    try:
        return args.func(args)
    except ControllerOffline as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_OFFLINE
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_USAGE
    except ApiError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
