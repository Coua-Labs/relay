"""Loopback-only graphical application and the long-lived job controller."""

import argparse
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
from pathlib import Path
import secrets
import sqlite3
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from urllib.request import Request, urlopen
from uuid import uuid4
import webbrowser

import relay_host
from relay_paths import result_path
import project_job
import runtime_provision
import project_scan
import reporting
import storage_info
import train_on_pc
from assets import GIB, SetupError, verified
from events import Cancelled, capture, check_cancel, emit
from runtime import GPU_MIN_MIB, WINDOWS, Runtime, check_space, free_volume, gpu_samples

HERE = Path(__file__).resolve().parent
QUEUE_LIMIT = 8
ROLES = ("auto", "solo", "shared", "guest")
SETTINGS = ("host_assets", "cache", "preload", "ca", "endpoint", "batch", "steps", "port", "jobs",
            "policy", "delivery", "prefetch", "worker_optimization", "gpu_uuid", "gpu_reserve", "gpu_idle", "threshold", "lease_seconds", "cooldown", "yield_gpu")


def read(path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot(job):
    checkpoint = job / "state.sqlite"
    if not checkpoint.is_file():
        return None
    try:
        with closing(sqlite3.connect(checkpoint.as_uri() + "?mode=ro", uri=True, timeout=.2)) as db:
            rows = db.execute("SELECT step,metadata FROM commits ORDER BY step DESC").fetchall()
    except sqlite3.OperationalError:
        return None
    commit = json.loads(rows[0][1]) if rows else {}
    return {"step": len(rows), "last_allocation": {
        role: len(entries) for role, entries in commit.get("plan", {}).get("assignments", {}).items()}}


def saved_plan(checkpoint):
    try:
        with closing(sqlite3.connect(checkpoint.as_uri() + "?mode=ro", uri=True, timeout=.2)) as db:
            row = db.execute("SELECT value FROM execution_plan WHERE id=1").fetchone()
            return json.loads(row[0]) if row else None
    except sqlite3.OperationalError:
        return None


def saved_participation(checkpoint):
    try:
        with closing(sqlite3.connect(checkpoint.as_uri() + "?mode=ro", uri=True, timeout=.2)) as db:
            rows = db.execute("SELECT value FROM elastic_events ORDER BY id").fetchall()
            return {"events": [json.loads(row[0]) for row in rows]}
    except sqlite3.OperationalError:
        return {}


class Controller:
    def __init__(self, directory):
        self.directory = directory
        self.guard = threading.RLock()
        self.stop = threading.Event()
        self.runtime_stop = threading.Event()
        self.runtime_progress = {"busy": False}
        self.manual_gpu = threading.Event()
        self.pause_gpu = threading.Event()
        self.invite_path = None
        self.pairing_manager = None
        self.execution_manager = None
        self.setup = read(directory / "setup.json", {})
        self.preferences = read(directory / "preferences.json", {})
        if "role" not in self.preferences and self.setup.get("role") == "guest":
            self.preferences["role"] = "guest"
        self.resume = read(directory / "retained-job.json", {})
        previous = read(directory / "last-screen.json", {})
        if self.resume and not previous.get("checkpoint") and self.resume.get("role") == previous.get("role"):
            settings = self.resume["settings"]
            assets = self.setup.get("host_assets") or settings.get("host_assets")
            if assets:
                root = Path(assets).expanduser()
                if (root / "artifacts").is_dir():
                    root = root / "artifacts"
                jobs = self.path(settings.get("jobs")) or root / "jobs"
                saved = jobs / ("p3-" + self.resume["name"]) / "state.sqlite"
                if saved.is_file():
                    previous.update(checkpoint=str(saved.resolve()), job=self.resume["name"])
        if previous.get("checkpoint"):
            previous.update(snapshot(Path(previous["checkpoint"]).parent) or {})
            if previous.get("step") == previous.get("maximum"):
                previous.update(stage="complete", message="Training complete. Your checkpoint is saved.")
            elif previous.get("stage") not in ("complete", "stopped", "error"):
                previous.update(stage="stopped", message="The app service restarted. Resume from the retained checkpoint.")
        if previous.get("role") == "guest" and previous.get("busy"):
            previous.update(stage="stopped", message="Relay restarted. Choose Rejoin saved job to lend again.",
                            manual_gpu_start=False)
        if previous.get("project_id") and not previous.get("adapter_path") and previous.get("stage") == "complete":
            previous.update(stage="stopped", message="Resume the retained job to finish adapter export.")
        self.view = dict(previous, busy=False, invite_available=False)
        self.reports_path = directory / "reports.json"
        self.reports = read(self.reports_path, {})
        for name, report in self.reports.items():
            if report["status"] == "running":
                checkpoint = report.get("checkpoint")
                result = result_path(Path(checkpoint).parent / "adapter") if checkpoint else None
                if result and result.is_file():
                    finished = result.stat().st_mtime
                    self.save_report(name, status="completed", finished_at=finished,
                                     elapsed_seconds=finished - report["started_at"], artifact_path=str(result.parent))
                else:
                    self.save_report(name, status="interrupted")
        self.queue_path = directory / "project-queue.json"
        self.projects = read(self.queue_path, {})
        for name, record in self.projects.items():
            if record["status"] != "running":
                continue
            project = directory / "submissions" / name
            saved = read(project / "status.json", {})
            checkpoint = Path(record["checkpoint"])
            if result_path(checkpoint.parent / "adapter").is_file():
                self.update_project(name, status="completed", finished_at=time.time())
            elif (saved.get("finished_at") and saved["finished_at"] > record.get("attempt_started_at", 0)
                    and saved.get("stage") in ("error", "stopped")):
                self.update_project(name, status="failed" if saved["stage"] == "error" else "stopped",
                                    finished_at=saved["finished_at"], message=saved.get("message"))
            else:
                self.update_project(name, status="recovering")
        self.start_next()
        if not self.view.get("busy") and self.setup.get("lending_armed") and self.setup.get("guest_job") and previous.get("role") == "guest":
            self.begin({"role": "guest", "action": "resume"})

    def state(self):
        with self.guard:
            state = dict(self.view)
            disk = state.get("docker")
            if disk and state.get("cache_free") is None:
                state["cache_free"] = disk["free"]
            state["settings"] = dict(self.preferences)
            state["host_default"] = self.setup.get("host_assets", "")
            state["host_cache"] = self.setup.get("host_cache", str(relay_host.HOME / "host-cache"))
            state["guest_cache"] = self.setup.get("guest_cache", str(relay_host.HOME / "cache"))
            state["windows"] = WINDOWS
            state["release"] = read(HERE / "release.json", {})
            state["can_resume"] = bool(not state.get("busy") and (
                state.get("role") == "guest" and self.setup.get("guest_job") and state.get("stage") != "complete"
                or self.resume and state.get("checkpoint") and state.get("stage") in ("stopped", "error")
                and Path(state["checkpoint"]).is_file()
                or self.resume.get("project") and self.resume.get("name") == state.get("project_id")
                and state.get("stage") in ("stopped", "error")))
            state["has_guest_enrollment"] = bool(self.setup.get("guest_job"))
            state["project_mode"] = self.setup.get("project_mode")
            records = list(self.reports.values())
            records.extend(self.inactive_report(name) for name, item in self.projects.items()
                           if name not in self.reports and item.get("status") in ("cancelled", "failed"))
            records.sort(key=lambda row: row.get("started_at") or row.get("submitted_at") or 0, reverse=True)
            state["history"] = [{key: record.get(key) for key in (
                "id", "status", "started_at", "submitted_at", "dataset", "model", "workload_contract")}
                for record in records[:30]]
            state["queue"] = []
            for position, name in enumerate(self.waiting(), 1):
                recipe = read(self.directory / "submissions" / name / "recipe.json", {})
                state["queue"].append(dict(id=name, position=position, submitted_at=self.projects[name]["submitted_at"],
                                           model=recipe.get("model"), workload=recipe.get("workload_contract")))
            return state

    def save_report(self, name, **fields):
        reports = dict(self.reports, **{name: dict(self.reports.get(name, {}), **fields)})
        relay_host.save_json(self.reports_path, reports)
        self.reports = reports

    def inactive_report(self, name):
        project = self.projects[name]
        recipe = read(self.directory / "submissions" / name / "recipe.json", {})
        return {key: project.get(key) for key in ("status", "submitted_at", "started_at", "finished_at", "message")} | {
            "id": name, "model": recipe.get("model"), "workload_contract": recipe.get("workload_contract"),
            "dataset": "Notebook submission",
        }

    def job_report(self, name, limit=None):
        with self.guard:
            record = self.reports.get(name)
            if not record and self.projects.get(name, {}).get("status") in ("cancelled", "failed"):
                record = self.inactive_report(name)
            if not record:
                raise SetupError("This app has no report for that job.")
            record = dict(record)
        try:
            return reporting.build(record, limit=limit, state_directory=self.directory)
        except sqlite3.OperationalError as error:
            raise SetupError("The checkpoint is temporarily unavailable. Retry in a moment.") from error

    def report(self, message=None, **fields):
        with self.guard:
            path = fields.pop("invite_path", None)
            manager = fields.pop("pairing_manager", None)
            if manager:
                self.pairing_manager = manager
            execution_manager = fields.pop("execution_manager", None)
            if execution_manager:
                self.execution_manager = execution_manager
            if path:
                self.invite_path = path
                self.view["invite_available"] = True
            if self.stop.is_set():
                if fields.get("stage") != "complete":
                    fields.pop("stage", None)
                    message = None
            if "asset_done" in fields:
                self.view["assets_checked"] = self.view.get("assets_checked", 0) + fields["asset_size"]
                self.view["asset"] = ""
                self.view["asset_received"] = 0
            prior_stage = self.view.get("stage")
            self.view.update(fields)
            if message:
                self.view["message"] = message
            run = self.view.get("run_id")
            checkpoint = fields.get("checkpoint")
            if run and checkpoint and checkpoint != self.reports[run].get("checkpoint"):
                self.save_report(run, checkpoint=checkpoint)
            if checkpoint or (self.view.get("role") == "guest" and
                    self.setup.get("guest_job") and self.view.get("stage") != prior_stage):
                relay_host.save_json(self.directory / "last-screen.json", self.view)

    def preferences_for(self, role, options):
        with self.guard:
            if role not in ROLES:
                raise SetupError("Select a role.")
            selected = dict(self.preferences.get(role, {}))
            for key in SETTINGS:
                if key in options:
                    value = options[key]
                    if not isinstance(value, (str, int)) or len(str(value)) > 2048:
                        raise SetupError("A setting is too long.")
                    selected[key] = value
            self.preferences.update(role=role, **{role: selected})
            relay_host.save_json(self.directory / "preferences.json", self.preferences)
            return selected

    def waiting(self):
        return [name for name, record in self.projects.items() if record["status"] == "queued"]

    def update_project(self, name, **fields):
        # The controller lock serializes the single writer and atomic replacement.
        projects = dict(self.projects, **{name: dict(self.projects.get(name, {}), **fields)})
        relay_host.save_json(self.queue_path, projects)
        self.projects = projects

    def cancel_project(self, name):
        with self.guard:
            if not isinstance(name, str) or name not in self.waiting():
                raise SetupError("This job is no longer waiting in the queue.")
            self.update_project(name, status="cancelled", finished_at=time.time(),
                                message="Cancelled while waiting in the queue.")

    def start_next(self):
        while not self.view.get("busy") and not self.runtime_progress["busy"]:
            name = next((name for name, record in self.projects.items()
                         if record["status"] == "recovering"), None)
            waiting = self.waiting()
            if not name and not waiting:
                break
            name = name or waiting[0]
            record = self.projects[name]
            project = self.directory / "submissions" / name
            try:
                self.begin({"role": record["role"], "action": "start"}, project=project, queued=record)
            except (SetupError, OSError, ValueError, KeyError) as error:
                self.update_project(name, status="failed", finished_at=time.time(),
                                    message=str(error) if isinstance(error, SetupError)
                                    else "Could not start the saved notebook job. Check its files and app storage.")

    def project_status(self, name):
        with self.guard:
            return self.read_project_status(name)

    def read_project_status(self, name):
        if not re.fullmatch(r"project-[0-9a-f]{24}", name):
            raise SetupError("Invalid notebook job ID.")
        submission = self.directory / "submissions" / name
        record = self.projects.get(name, {})
        status = record.get("status")
        timing = {key: record.get(key) for key in ("submitted_at", "started_at", "finished_at")}
        timing["queue_depth_at_submission"] = record.get("queue_depth_at_submission")
        timing["queue_wait_seconds"] = reporting.queue_wait(record)
        if status in ("queued", "cancelled") or (status == "failed" and record.get("message")):
            position = self.waiting().index(name) + 1 if status == "queued" else None
            return dict(timing, id=name, status=status, queue_position=position,
                        stage={"failed": "error"}.get(status, status),
                        message=record.get("message") or f"Waiting in queue at position {position}.")
        registered = read(submission / "registered.json")
        if registered is None:
            raise SetupError("This installed app has no submission with that ID.")
        checkpoint = Path(registered["checkpoint"])
        adapter = checkpoint.parent / "adapter"
        exported = read(result_path(adapter))
        if exported:
            if timing["finished_at"] is None:
                timing["finished_at"] = (result_path(adapter)).stat().st_mtime
            return dict(exported, **timing, id=name, status="completed", stage="complete",
                        checkpoint=str(checkpoint), adapter_path=str(adapter),
                        execution_plan=saved_plan(checkpoint), participation=saved_participation(checkpoint))
        current = self.view
        if current.get("project_id") != name:
            saved = read(submission / "status.json", {})
            current = saved or {"stage": "interrupted", "message": "This submission is retained. Open the app to recover it."}
        stage = current.get("stage")
        if stage == "complete":
            stage = "exporting" if current.get("busy") else "interrupted"
        if status == "running" and (stage == "recovering" or current.get("execution", {}).get("recovering")):
            status = "recovering"
        return {**timing, "id": name, "job_id": current.get("coordinator_job"), "stage": stage, "status": status,
                "message": current.get("message"), "checkpoint": str(checkpoint),
                "completed_updates": current.get("step", 0), "dataset_fingerprint": registered["dataset_fingerprint"],
                **{key: current[key] for key in ("trainable_parameters", "parameter_bytes", "required_vram_bytes")
                   if key in current},
                "execution_plan": current.get("execution", {}).get("plan"),
                "participation": {key: current.get("execution", {}).get(key) for key in
                                  ("active", "standby", "allocation", "events", "generation", "contributions", "recovering",
                                   "estimated_remaining_seconds", "throughput")}}

    def submit_project(self, data):
        with self.guard:
            mode = self.setup.get("project_mode")
            if mode not in ("auto", "solo", "shared"):
                raise SetupError("Choose a notebook training mode under Open notebook or project in Relay.")
            submissions = self.directory / "submissions"
            try:
                name = project_job.stage(submissions, data, allow_new=len(self.waiting()) < QUEUE_LIMIT)
            except (ValueError, TypeError, KeyError) as error:
                raise SetupError("The submitted dataset or recipe is invalid.") from error
            if name is None:
                raise SetupError("Eight notebook jobs are already waiting. Cancel a queued job or wait for a slot.")
            if name in self.projects or (submissions / name / "registered.json").is_file():
                return {"id": name}
            if len(self.waiting()) >= QUEUE_LIMIT:
                raise SetupError("Eight notebook jobs are already waiting. Cancel a queued job or wait for a slot.")
            settings = dict(self.preferences.get(mode, {}))
            settings["jobs"] = str(self.path(settings.get("jobs")) or self.directory / "project-jobs")
            self.update_project(name, role=mode, settings=settings, status="queued", submitted_at=time.time(),
                                queue_depth_at_submission=len(self.waiting()))
            self.start_next()
            return {"id": name}

    def runtime_operation(self, action):
        with self.guard:
            if action == "cancel":
                self.runtime_stop.set()
                return dict(self.runtime_progress)
            if action not in ("setup", "verify"):
                raise SetupError("Choose a GPU runtime action.")
            if self.runtime_progress["busy"] or self.view["busy"]:
                raise SetupError("Wait for Relay's current operation before changing its GPU runtime.")
            self.runtime_stop.clear()
            self.runtime_progress = {"busy": True, "stage": "checking", "message": "Checking the system"}

        def report(message, **fields):
            with self.guard:
                if message:
                    self.runtime_progress["message"] = message
                if "stage" in fields:
                    self.runtime_progress["stage"] = fields["stage"]

        def setup():
            with capture(report, self.runtime_stop):
                try:
                    runtime_provision.provision(self.directory, verify_only=action == "verify")
                    with self.guard:
                        if "project_mode" not in self.setup:
                            self.setup["project_mode"] = "solo"
                            relay_host.save_json(self.directory / "setup.json", self.setup)
                    report("GPU runtime verified and ready.", stage="ready")
                except Cancelled:
                    report("Setup cancelled. Retry to reuse verified downloads.", stage="cancelled")
                except SetupError as error:
                    report(str(error), stage="error")
                except Exception as error:
                    report(f"Runtime setup failed ({type(error).__name__}). Check Docker and available storage, then retry.",
                           stage="error")
                finally:
                    with self.guard:
                        self.runtime_progress["busy"] = False
                        self.start_next()

        threading.Thread(target=setup, daemon=True).start()
        return dict(self.runtime_progress)

    def begin(self, data, project=None, queued=None):
        with self.guard:
            if self.view["busy"] or self.runtime_progress["busy"]:
                raise SetupError("Relay already has an active operation. Open its job screen.")
            action = data.get("action")
            role = data.get("role")
            if action not in ("check", "preview", "start", "resume") or role not in ROLES or (action in ("check", "preview") and role != "guest"):
                raise SetupError("Choose an available training action.")
            if action == "resume" and role == "guest":
                if not self.setup.get("guest_job"):
                    raise SetupError("There is no retained guest enrollment.")
                settings = self.preferences_for(role, data.get("settings", {}))
                name = self.setup["guest_job"]
            elif action == "resume":
                if self.resume.get("role") != role or not (self.view.get("checkpoint") or self.resume.get("project")):
                    raise SetupError("There is no retained checkpoint for this role.")
                settings = self.resume["settings"]
                name = self.resume["name"]
                if self.resume.get("project"):
                    project = Path(self.resume["project"])
            else:
                settings = queued["settings"] if queued else self.preferences_for(role, data.get("settings", {}))
                name = "gui-" + uuid4().hex[:12]
            if project:
                spec = read(project / "recipe.json")
                if spec is None:
                    raise SetupError("The saved notebook recipe is missing. Restore the submission folder.")
                name = project.name
                settings = dict(settings, batch=spec["batch"], steps=spec["steps"], prefetch="on",
                                jobs=settings.get("jobs") or str(self.directory / "project-jobs"))
            invite = data.get("invite")
            if role == "guest" and action in ("start", "preview") and (not isinstance(invite, str) or not 1 <= len(invite) <= 13000):
                raise SetupError("Paste the private Relay pairing link.")
            share = data.get("share", "")
            if not isinstance(share, str) or len(share) > 1024:
                raise SetupError("Paste the Tailscale device-share link from the Machines page.")
            try:
                batch, steps, port = (int(settings.get(key, default)) for key, default in
                                      (("batch", 8), ("steps", 2), ("port", 8871)))
            except ValueError:
                raise SetupError("Enter a valid batch size, update count, and coordinator port.") from None
            if (not project and (batch not in (8, 32, 64, 512) or not 1 <= steps <= 6)
                    or not 1024 <= port <= 65535):
                raise SetupError("Check the batch, 1–6 updates, and coordinator port in Advanced settings.")
            policy, delivery, prefetch = (settings.get(key, default) for key, default in
                                          (("policy", "adaptive"), ("delivery", "bundle"), ("prefetch", "on")))
            if policy not in ("adaptive", "equal") or delivery not in ("bundle", "individual") or prefetch not in ("on", "off"):
                raise SetupError("Select a supported policy, input delivery mode and prefetch setting.")
            optimization = (settings.get("worker_optimization") or "off") if project else "off"
            if optimization not in ("off", "fp32", "bf16", "fp16", "auto"):
                raise SetupError("Choose a supported notebook worker optimization mode.")
            gpu_uuid = settings.get("gpu_uuid") or None
            lending = None
            if role == "guest":
                if gpu_uuid and not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", str(gpu_uuid)):
                    raise SetupError("Select a valid NVIDIA GPU.")
                try:
                    reserve = int(settings.get("gpu_reserve") or 0)
                    idle = int(settings.get("gpu_idle") or 6)
                except ValueError:
                    raise SetupError("Enter numeric GPU reserve and idle interval settings.") from None
                if not 0 <= reserve <= 65536 or not 4 <= idle <= 120:
                    raise SetupError("Choose a reserve of 0–65536 MiB and an idle interval of 4–120 seconds.")
                if action in ("start", "resume"):
                    lending = SimpleNamespace(reserve=reserve, idle_seconds=idle, manual=self.manual_gpu, pause=self.pause_gpu, yield_gpu=settings.get("yield_gpu") == "on")
            try:
                threshold = float(settings.get("threshold") or 10) / 100
            except ValueError:
                raise SetupError("Enter a minimum estimated benefit from 0 to 50 percent.") from None
            if not 0 <= threshold <= .5:
                raise SetupError("Enter a minimum estimated benefit from 0 to 50 percent.")
            try:
                elastic_policy = {key: int(settings.get(key) or default)
                                  for key, default in (("lease_seconds", 15), ("cooldown", 45))}
            except ValueError:
                raise SetupError("Enter a valid heartbeat timeout and planning cooldown.") from None
            if project:
                checkpoint = self.path(settings["jobs"]) / ("p3-" + name) / "state.sqlite"
                was_recovering = queued and queued["status"] == "recovering"
                if action != "resume":
                    relay_host.save_json(project / "registered.json", {"checkpoint": str(checkpoint),
                                    "dataset_fingerprint": spec["dataset_fingerprint"]})
            restored_coordinator = action == "resume" and self.resume.get("restored_coordinator", False)
            if role != "guest":
                resume = {"role": role, "name": name, "settings": settings}
                if restored_coordinator:
                    resume["restored_coordinator"] = True
                if project:
                    resume["project"] = str(project)
                relay_host.save_json(self.directory / "retained-job.json", resume)
                self.resume = resume
            if role != "guest":
                started = self.reports.get(name, {}).get("started_at") or time.time()
                self.save_report(name, id=name, status="running", started_at=started,
                                 submitted_at=self.projects.get(name, {}).get("submitted_at", started),
                                 finished_at=None, role=role, model=spec.get("model", project_job.MODEL) if project else project_job.MODEL,
                                 dataset="Notebook submission" if project else "Built-in Qwen reference dataset",
                                 workload_contract=spec.get("workload_contract", "causal-lora-v1") if project else "causal-lora-v1",
                                 maximum=steps, batch=batch, policy=policy, delivery=delivery, prefetch=prefetch)
            if project and name in self.projects:
                self.update_project(name, status="running", checkpoint=str(checkpoint),
                                    started_at=self.projects[name].get("started_at") or time.time(),
                                    attempt_started_at=time.time(), finished_at=None, message=None)
            self.pause_gpu.clear()
            if role == "guest" and action == "resume" and self.setup.get("lending_armed") and self.setup.get("lending_paused"):
                self.pause_gpu.set()
            self.manual_gpu.clear()
            self.stop.clear()
            self.invite_path = None
            self.pairing_manager = None
            self.execution_manager = None
            retained = {key: self.view[key] for key in ("checkpoint", "job", "step", "last_allocation", "policy", "prefetch")
                        if action == "resume" and key in self.view}
            previous_gpu = self.view.get("gpu") if role == self.view.get("role") else None
            self.view = dict(role=role, action=action, busy=True, stage="checking", message="Checking NVIDIA, Docker and disk space.",
                             maximum=steps if role != "guest" else None, step=0, workload="qwen",
                             batch=batch if role != "guest" else None, invite_available=False)
            if role != "guest":
                self.view["run_id"] = name
            if previous_gpu:
                self.view["gpu"] = previous_gpu
            self.view.update(retained)
            if project:
                self.view.update(project_id=name, model=spec.get("model", project_job.MODEL),
                                 dataset_fingerprint=spec["dataset_fingerprint"])
                if was_recovering:
                    self.view.update(stage="recovering", checkpoint=str(checkpoint),
                                     message="Reopening the interrupted notebook job.")
                    self.view.update(snapshot(checkpoint.parent) or {})
            args = SimpleNamespace(
                host_assets=self.path(settings.get("host_assets")), cache=self.path(settings.get("cache")),
                jobs=self.path(settings.get("jobs")),
                preload=self.path(settings.get("preload")), ca=self.path(settings.get("ca")),
                invite=invite, invite_file=None, host_endpoint=None if role == "solo" else settings.get("endpoint"), job_name=name,
                shared=role in ("auto", "shared"), share="" if role == "solo" else share, threshold=threshold,
                execution={"auto": "auto", "shared": "manual"}.get(role), elastic_policy=elastic_policy,
                noninteractive=True, setup_only=action == "check", preview=action == "preview", prepare_only=False,
                steps=steps, batch=batch, port=port, resume=action == "resume",
                policy=policy, delivery=delivery, prefetch=prefetch, gpu_uuid=gpu_uuid, lending=lending,
                project=project, restored_coordinator=restored_coordinator,
                worker_optimization=None if optimization == 'off' else optimization)
            threading.Thread(target=self.run, args=(role, args), daemon=True).start()

    @staticmethod
    def path(value):
        if not isinstance(value, str) or not value.strip():
            return None
        return Path(value.strip()).expanduser().resolve()

    def stop_job(self, expected_id=None):
        with self.guard:
            if expected_id is not None and (not self.view.get("busy") or
                    expected_id not in (self.view.get("project_id"), self.view.get("run_id"))):
                raise SetupError("The active job changed. Refresh the job list before cancelling.")
            if self.view.get("busy"):
                if self.view.get("role") == "guest":
                    self.setup.update(lending_armed=False, lending_paused=False)
                    relay_host.save_json(self.directory / "setup.json", self.setup)
                self.stop.set()
                self.view.update(stage="stopping", message="Stopping this operation. Verified files and commits are retained.")

    def run(self, role, args):
        def save(**updates):
            with self.guard:
                if self.stop.is_set() and updates.get("lending_armed"):
                    updates.update(lending_armed=False, lending_paused=False)
                self.setup.update(updates)
                relay_host.save_json(self.directory / "setup.json", self.setup)

        with capture(self.report, self.stop):
            try:
                with relay_host.app_lock(self.directory / "setup.lock"):
                    provisioned = runtime_provision.worker_id()
                    use_local = (role == "guest" or args.project) and provisioned and runtime_provision.status(
                        self.directory)["image_present"]
                    runtime = Runtime(provisioned if use_local else relay_host.IMAGE, save,
                                      lender=role == "guest", uuid=args.gpu_uuid if role == "guest" else None)
                    if role == "guest" and args.lending and GPU_MIN_MIB + args.lending.reserve > runtime.gpu["total_mib"]:
                        raise SetupError("Reduce the memory reserve in Advanced settings for this GPU.")
                    check_cancel()
                    default = relay_host.HOME / ("cache" if role == "guest" else "host-cache")
                    key = "guest_cache" if role == "guest" else "host_cache"
                    cache = args.cache or Path(self.setup.get(key, default))
                    emit(cache_free=free_volume(cache)[1])
                    if args.project or args.restored_coordinator:
                        relay_host.host_setup(runtime, args, self.setup, save, self.directory)
                    elif role == "solo":
                        self.solo(runtime, args, save)
                    elif role in ("auto", "shared"):
                        relay_host.host_setup(runtime, args, self.setup, save, self.directory)
                    else:
                        relay_host.guest(runtime, args, self.setup, save, self.directory)
            except Cancelled:
                with self.guard:
                    if self.view.get("maximum") and self.view.get("step") == self.view["maximum"]:
                        self.view.update(stage="complete", message="Training complete. The checkpoint is saved.")
                    else:
                        self.view.update(stage="stopped", message="Stopped. Verified downloads and committed updates are retained.")
            except SetupError as error:
                self.report(str(error), stage="error")
            except Exception as error:
                detail = str(error) if str(error).startswith(("Optimized solo worker stopped.",
                                                               "Docker could not prepare or start the coordinator.")) else ""
                self.report(detail or f"Setup could not finish ({type(error).__name__}). Check Docker, the selected paths and free space, then retry.",
                            stage="error")
            finally:
                with self.guard:
                    if self.view.get("stage") == "stopping":
                        self.view.update(stage="stopped", message="Stopped. Verified downloads and committed updates are retained.")
                    self.view["busy"] = False
                    run = self.view.get("run_id")
                    if run:
                        stage = self.view.get("stage")
                        status = {"complete": "completed", "error": "failed"}.get(stage, stage)
                        if args.project and stage == "complete" and not self.view.get("adapter_path"):
                            status = "stopped"
                        devices = {role: device.get("gpu_name") for role, device in self.view.get("clients", {}).items()}
                        devices.update({d["role"]: d.get("name") for d in self.view.get("execution", {}).get("devices", [])})
                        finished = time.time()
                        adapter = self.view.get("adapter_path")
                        result = read(result_path(Path(adapter)), {}) if adapter else {}
                        evaluation = result.get("evaluation", {})
                        self.save_report(run, status=status, finished_at=finished,
                                         elapsed_seconds=finished - self.reports[run]["started_at"],
                                         devices=devices, artifact_path=self.view.get("adapter_path"),
                                         effective_policy=self.view.get("policy"),
                                         held_out_loss=evaluation.get("loss") if evaluation.get("description", "").startswith("held-out") else None,
                                         held_out_metrics=evaluation.get("metrics", {}) if evaluation.get("description", "").startswith("held-out") else {})
                    relay_host.save_json(self.directory / "last-screen.json", self.view)
                    if args.project:
                        project = args.project
                        finished = time.time()
                        relay_host.save_json(project / "status.json", dict(self.view, finished_at=finished))
                        if project.name in self.projects:
                            stage = self.view.get("stage")
                            checkpoint = Path(self.projects[project.name]["checkpoint"])
                            exported = result_path(checkpoint.parent / "adapter").is_file()
                            status = "completed" if exported else "stopped" if stage in ("stopped", "complete") else "failed"
                            self.update_project(project.name, status=status, finished_at=finished)
                    self.start_next()

    def solo(self, runtime, args, save):
        assets, archive = relay_host.host_source(args, self.setup, save)
        if not runtime.loaded(relay_host.IMAGE):
            runtime.import_space(20 * GIB)
            image = relay_host.host.IMAGE
            if not verified(archive, image["archive_bytes"], image["archive_sha256"]):
                raise SetupError("Restore the exact pinned worker archive supplied with the host assets.")
            runtime.load(archive, relay_host.IMAGE)
        runtime.verify_image(relay_host.IMAGE)
        args.name, args.artifacts, args.asset_set, args.prefetch = args.job_name, assets, "qwen", "on"
        args.example_cache = args.cache or assets / "p3-cache" / "pc-qwen"
        check_space(args.example_cache, GIB // 2, "solo example cache volume")
        job = (args.jobs or assets / "jobs") / ("p3-" + args.name)
        if args.resume and not (job / "state.sqlite").is_file():
            raise SetupError("The stopped job has no usable checkpoint. Start a new job.")
        emit("Starting the single local worker with prefetch on.", stage="starting", policy="solo", prefetch=True,
             checkpoint=str(job / "state.sqlite"), job=args.name)

        sampled = 0

        def monitor(path):
            nonlocal sampled
            if time.monotonic() >= sampled:
                sampled = time.monotonic() + 4
                reading = next((gpu for gpu in gpu_samples() if gpu["uuid"] == runtime.gpu["uuid"]), None)
                if reading:
                    emit(gpu=dict(reading, sampled_unix=time.time()))
            saved = snapshot(path)
            if saved:
                emit(**saved)
            if (path / "solo-runtime.json").is_file():
                emit(stage="training", clients={"host": {"phase": "running", "gpu_name": runtime.gpu["name"],
                                                        "gpu_uuid": runtime.gpu["uuid"], "observed_unix": time.time()}})

        check_cancel()
        train_on_pc.launch(args, docker=runtime.command, gpu_args=runtime.gpu_args, monitor=monitor,
                           cancelled=self.stop.is_set)
        check_cancel()
        emit("Training complete. Your checkpoint is saved.", stage="complete")


def handler(controller, key):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self, status, body, mime="application/json", filename=None):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; "
                             "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(body)

        def local(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def allowed(self):
            return self.local() and secrets.compare_digest(self.headers.get("X-SE315-Key", ""), key)

        def do_GET(self):
            files = {"/": ("app.html", "text/html; charset=utf-8"),
                     "/app.css": ("app.css", "text/css; charset=utf-8"),
                     "/app.js": ("app.js", "text/javascript; charset=utf-8")}
            if self.local() and self.path in files:
                name, mime = files[self.path]
                return self.respond(200, (HERE / name).read_bytes(), mime)
            if self.path == "/api/health":
                if not self.allowed():
                    return self.respond(403, {"status": "forbidden"})
                with controller.guard:
                    status = "degraded" if controller.view.get("stage") == "error" else "ok"
                return self.respond(200 if status == "ok" else 503, {"status": status})
            if self.allowed() and self.path == "/api/queue-summary":
                with controller.guard:
                    rows = dict(controller.projects)
                return self.respond(200, reporting.queue_summary(rows))
            if self.allowed() and self.path == "/api/status":
                return self.respond(200, controller.state())
            if self.allowed() and self.path == "/api/runtime":
                progress = dict(controller.runtime_progress)
                if not progress["busy"]:
                    progress.update(runtime_provision.status(controller.directory))
                return self.respond(200, progress)
            match = re.fullmatch(r"/api/report/([a-z0-9-]{1,40})(?:\.(json|csv|summary))?", self.path)
            if self.allowed() and match:
                name, format = match.groups()
                try:
                    report = controller.job_report(name, limit=None if format else 120)
                except SetupError as error:
                    return self.respond(409, {"error": str(error)})
                if format == "summary":
                    report.pop("updates", None)
                    return self.respond(200, report)
                if format == "csv":
                    return self.respond(200, reporting.csv_report(report), "text/csv; charset=utf-8", name + ".csv")
                return self.respond(200, report, filename=name + ".json" if format else None)
            if self.allowed() and self.path.startswith("/api/project/"):
                try:
                    return self.respond(200, controller.project_status(self.path.rsplit("/", 1)[-1]))
                except SetupError as error:
                    return self.respond(404, {"error": str(error)})
            self.respond(404, {"error": "Open Relay from its installed shortcut."})

        def do_POST(self):
            if not self.allowed() or self.headers.get("Origin") != f"http://127.0.0.1:{self.server.server_port}":
                return self.respond(403, {"error": "Open Relay from its installed shortcut."})
            try:
                count = int(self.headers.get("Content-Length", "0"))
                if not 0 < count <= (32 * 1024**2 if self.path == "/api/project-submit" else 16384):
                    raise ValueError
                data = json.loads(self.rfile.read(count))
                if not isinstance(data, dict):
                    raise ValueError
                if self.path == "/api/runtime":
                    return self.respond(200, controller.runtime_operation(data.get("action")))
                if self.path == "/api/storage":
                    preferences = controller.preferences.get(data.get("role"), {})
                    assets = controller.path(data.get("host_assets") or preferences.get("host_assets")
                                             or controller.setup.get("host_assets"))
                    if assets and (assets / "artifacts").is_dir():
                        assets /= "artifacts"
                    jobs = controller.path(data.get("jobs") or preferences.get("jobs"))
                    return self.respond(200, storage_info.inventory(controller.directory, HERE, assets,
                                            jobs or controller.directory / "project-jobs", relay_host.SHARED_IMAGE, relay_host.host.IMAGE))
                elif self.path == "/api/storage-clean":
                    with controller.guard:
                        if controller.view.get("busy"):
                            raise SetupError("Wait for the app to finish its active operation before cleaning the cache.")
                        cache = controller.directory / "cache"
                        if not cache.is_dir():
                            raise SetupError("The default guest cache has no downloaded worker archive.")
                        with relay_host.app_lock(cache / ".se315.lock"):
                            reclaimed = storage_info.cleanup_archive(controller.directory, relay_host.SHARED_IMAGE, relay_host.host.IMAGE)
                    return self.respond(200, {"reclaimed": reclaimed})
                elif self.path == "/api/project-scan":
                    path = data.get("path")
                    if not isinstance(path, str) or not path.strip() or len(path) > 4096:
                        raise SetupError("Enter a local Python script, project folder, or notebook path.")
                    try:
                        assessment = project_scan.assess(path.strip())
                    except (ValueError, OSError, KeyError, TypeError) as error:
                        raise SetupError(str(error) if isinstance(error, ValueError)
                                         else "Open a readable Python source file or a valid Jupyter notebook.") from error
                    return self.respond(200, assessment)
                elif self.path == "/api/project-profile":
                    if data.get("mode") not in ("auto", "solo", "shared"):
                        raise SetupError("Choose Automatic, This PC only, or Shared session.")
                    with controller.guard:
                        controller.preferences_for(data["mode"], data.get("settings", {}))
                        controller.setup["project_mode"] = data["mode"]
                        relay_host.save_json(controller.directory / "setup.json", controller.setup)
                elif self.path == "/api/project-submit":
                    return self.respond(200, controller.submit_project(data))
                elif self.path == "/api/project-cancel":
                    controller.cancel_project(data.get("id"))
                elif self.path == "/api/start":
                    with controller.guard:
                        if data.get("expected_id") is not None and data["expected_id"] not in (
                                controller.view.get("job"), controller.view.get("run_id")):
                            raise SetupError("The retained job changed. Refresh before resuming.")
                        controller.begin(data)
                elif self.path == "/api/execution-start":
                    with controller.guard:
                        manager = controller.execution_manager
                        if not manager or controller.stop.is_set() or controller.view.get("stage") != "planning":
                            raise SetupError("Wait for setup to finish before starting.")
                    try:
                        manager.start(data.get("manual", []))
                    except SetupError:
                        raise SetupError("The plan could not start. Select only ready devices and check that the coordinator is reachable.") from None
                elif self.path == "/api/execution-control":
                    manager = controller.execution_manager
                    if not manager or not controller.view.get("execution", {}).get("elastic"):
                        raise SetupError("Open an elastic session to manage enrolled devices.")
                    manager.control(data)
                elif self.path == "/api/lending-pause":
                    with controller.guard:
                        if not controller.view.get("busy") or not controller.view.get("elastic_lending"):
                            raise SetupError("Lending is not currently running.")
                        pause = not controller.pause_gpu.is_set()
                        controller.pause_gpu.set() if pause else controller.pause_gpu.clear()
                        controller.setup["lending_paused"] = pause
                        relay_host.save_json(controller.directory / "setup.json", controller.setup)
                elif self.path == "/api/gpu-now":
                    with controller.guard:
                        if (controller.view.get("stage") != "gpu_wait" or
                                not controller.view.get("manual_gpu_start") or controller.stop.is_set()):
                            raise SetupError("A manual GPU start is unavailable right now.")
                        controller.manual_gpu.set()
                elif self.path == "/api/stop":
                    controller.stop_job(data.get("id"))
                elif self.path == "/api/role":
                    controller.preferences_for(data.get("role"), {})
                elif self.path == "/api/invite":
                    with controller.guard:
                        if controller.view.get("stage") in ("stopped", "error", "complete"):
                            raise SetupError("Start or resume a shared session to copy its pairing link.")
                        action = data.get("action", "copy")
                        if action not in ("copy", "generate", "revoke"):
                            raise SetupError("Choose an available pairing action.")
                        if controller.pairing_manager:
                            pairing, code = controller.pairing_manager.action(action)
                            controller.view["pairing_state"] = pairing
                            return self.respond(200, {"invite": code, "pairing_state": pairing})
                        if not controller.invite_path or action != "copy":
                            raise SetupError("Start a new shared session to manage a pairing link.")
                        return self.respond(200, {"invite": controller.invite_path.read_text(encoding="ascii")})
                elif self.path == "/api/device-share":
                    raw = data.get("invite")
                    if not raw and controller.setup.get("guest_job"):
                        saved = controller.directory / "private" / ("guest-" + controller.setup["guest_job"] + ".json")
                        raw = read(saved, {}).get("code")
                    link = relay_host.pair_client.decode(raw or "")
                    if not link.get("share"):
                        raise SetupError("Ask the host to share their Tailscale device with your account.")
                    webbrowser.open(link["share"])
                elif self.path in ("/api/checkpoint", "/api/report-artifact"):
                    if self.path == "/api/report-artifact":
                        name = data.get("id")
                        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9-]{1,40}", name):
                            raise SetupError("Choose a saved training job.")
                        with controller.guard:
                            record = controller.reports.get(name, {})
                            artifact = record.get("artifact_path")
                        if not artifact or not Path(artifact).is_dir():
                            raise SetupError("The saved artifact folder is unavailable.")
                        folder = str(Path(artifact))
                    else:
                        checkpoint = controller.state().get("checkpoint")
                        if not checkpoint or not Path(checkpoint).is_file():
                            raise SetupError("The checkpoint is available after the coordinator starts.")
                        folder = str(Path(checkpoint).parent)
                    if WINDOWS:
                        os.startfile(folder)
                    else:
                        subprocess.Popen(["xdg-open", folder], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                elif self.path == "/api/folder":
                    if WINDOWS:
                        command = ["powershell.exe", "-STA", "-NoProfile", "-Command",
                                   "Add-Type -AssemblyName System.Windows.Forms; "
                                   "$d=New-Object Windows.Forms.FolderBrowserDialog; "
                                   "if($d.ShowDialog() -eq 'OK') { [Console]::Out.Write($d.SelectedPath) }"]
                    else:
                        command = ["zenity", "--file-selection", "--directory", "--title=Select Relay host assets"]
                    try:
                        result = subprocess.run(command, capture_output=True, timeout=180, text=True)
                    except FileNotFoundError:
                        raise SetupError("Enter the folder path shown in your file manager.") from None
                    return self.respond(200, {"folder": result.stdout.strip() if result.returncode == 0 else ""})
                else:
                    return self.respond(404, {"error": "Unknown action."})
                self.respond(200, controller.state())
            except SetupError as error:
                self.respond(409, {"error": str(error)})
            except (TypeError, ValueError, OSError, KeyError):
                self.respond(400, {"error": "Check the selected setup fields and retry."})

    return Handler


def browser(url):
    if WINDOWS:
        for path in (Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) /
                     "Microsoft/Edge/Application/msedge.exe",
                     Path(os.environ.get("ProgramFiles", "C:/Program Files")) /
                     "Google/Chrome/Application/chrome.exe"):
            if path.is_file():
                subprocess.Popen([str(path), "--app=" + url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
    webbrowser.open(url)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--state-dir", type=Path, default=relay_host.HOME)
    parser.add_argument("--gui-port", type=int, default=0)
    args = parser.parse_args()
    os.umask(0o077)
    directory = args.state_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    discovery = directory / "gui-service.json"
    if args.serve:
        try:
            with relay_host.app_lock(directory / "gui-service.lock"):
                key = secrets.token_urlsafe(32)
                server = ThreadingHTTPServer(("127.0.0.1", args.gui_port), handler(Controller(directory), key))
                relay_host.save_json(discovery, {"port": server.server_port, "key": key, "pid": os.getpid()})
                server.serve_forever()
        except SetupError:
            pass  # The other launcher owns this service.
        return
    with relay_host.app_lock(directory / "gui-launch.lock"):
        def address():
            info = read(discovery)
            if info:
                url = f"http://127.0.0.1:{info['port']}"
                request = Request(url + "/api/status", headers={"X-SE315-Key": info["key"]})
                try:
                    with urlopen(request, timeout=.5):
                        return url + "/#" + info["key"]
                except OSError:
                    pass
            return None

        url = address()
        if not url:
            options = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS} if WINDOWS else {"start_new_session": True}
            subprocess.Popen([sys.executable, "-E", "-X", "utf8", str(HERE / "gui.py"), "--serve",
                              "--state-dir", str(directory), "--gui-port", str(args.gui_port)],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **options)
            deadline = time.monotonic() + 8
            while not (url := address()) and time.monotonic() < deadline:
                time.sleep(.1)
        if not url:
            raise SetupError("The Relay interface did not start. Reopen the installed app and check available disk space.")
    if not args.no_browser:
        browser(url)


if __name__ == "__main__":
    try:
        main()
    except SetupError as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from None
