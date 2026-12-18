"""Exercise a real launcher queue and resume an encrypted snapshot after coordinator loss."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import torch
from torch import nn
from torch.utils.data import TensorDataset

from installer import gpu_pool
from verify_baseline_release import await_state


def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def start_controller(payload, state, log):
    os.environ["SE315_STATE_DIR"] = str(state)
    python = payload / "python/python.exe" if os.name == "nt" else Path(sys.executable)
    with log.open("ab") as stream:
        child = subprocess.Popen([str(python), "-X", "utf8", str(payload / "gui.py"),
                                  "--serve", "--state-dir", str(state)], stdout=stream, stderr=stream)
    def ready():
        if child.poll() is not None:
            raise RuntimeError(f"Controller failed. See {log}.")
        marker = state / "gui-service.json"
        return marker.is_file() and json.loads(marker.read_bytes())["pid"] == child.pid
    await_state(ready, 25)
    return child


def stop_controller(child):
    child.kill()
    child.wait(timeout=10)


def train(seed, count, steps):
    torch.manual_seed(seed)
    x = torch.rand(count, 1)
    y = x * 2 + 0.1
    return gpu_pool.train(nn.Linear(1, 1), TensorDataset(x, y), loss_fn="mse", batch_size=4,
                          epochs=steps * 4 // count, evaluation_interval=1,
                          validation_dataset=TensorDataset(x[:4], y[:4]))


def status_at(job, minimum):
    status = job.status
    if status["stage"] in ("error", "stopped"):
        raise RuntimeError(status["message"])
    if status.get("completed_updates", 0) >= minimum:
        return status
    return None


def verify(args):
    args.output.mkdir()
    state = args.output / "original"
    restored = args.output / "restored"
    archive = args.output / "checkpoint.se315"
    key = args.output / "operator.key"
    log = args.output / "controller.log"
    tool = Path(__file__).parent / "installer/checkpoint_backup.py"

    def backup(command, *options, check=True):
        result = subprocess.run([sys.executable, str(tool), command, "--key", str(key), *map(str, options)],
                                capture_output=True, text=True, timeout=120)
        if check and result.returncode:
            raise RuntimeError(result.stderr)
        return result

    def configure(cache, port):
        gpu_pool.request("project-profile", {"mode": "solo", "settings": {
            "host_assets": str(args.assets), "cache": str(cache), "port": port, "worker_optimization": "off"}})

    os.environ.update(SE315_TEST_DELAY_ROLE="host", PILOT_DELAY_PER_TARGET=".45")
    original = start_controller(args.payload, state, log)
    recovery = None
    try:
        configure(args.output / "cache", free_port())
        first = train(315, 4, 24)
        second = train(316, 4, 2)
        third = train(317, 4, 2)
        cancelled = train(318, 4, 2)
        cancelled.cancel()
        invalid_cache = args.output / "invalid-cache"
        invalid_cache.write_text("test fixture")
        configure(invalid_cache, free_port())
        failed = train(319, 4, 2)

        status = await_state(lambda: status_at(first, 1), 200)
        job_dir = Path(status["checkpoint"]).parent
        old_authority = json.loads((job_dir / "host.json").read_bytes())["container"]
        backup("key")
        snapshot = json.loads(backup("create", job_dir, archive).stdout)
        assert 1 <= snapshot["committed_updates"] < 24
        stop_controller(original)
        subprocess.run(["docker", "kill", old_authority], check=True, capture_output=True, timeout=20)
        recovery_start = time.monotonic()

        modified = args.output / "modified.se315"
        from shutil import copyfile
        copyfile(archive, modified)
        with modified.open("r+b") as target:
            target.seek(-1, 2)
            last = target.read(1)[0]
            target.seek(-1, 2)
            target.write(bytes([last ^ 1]))
        failed_restore = args.output / "tampered-restore"
        tampered = backup("restore", modified, failed_restore, "--host-assets", args.assets, check=False)
        assert tampered.returncode == 1 and "authentication failed" in tampered.stderr and not failed_restore.exists()

        restore = json.loads(backup("restore", archive, restored, "--host-assets", args.assets,
                                    "--port", free_port()).stdout)
        recovered_job = restored / "project-jobs" / job_dir.name
        assert (recovered_job / "secrets.json").read_bytes() != (job_dir / "secrets.json").read_bytes()
        recovery = start_controller(args.payload, restored, log)
        assert gpu_pool.request("status")["can_resume"]
        gpu_pool.request("start", {"action": "resume", "role": "solo"})
        await_state(lambda: status_at(first, snapshot["committed_updates"] + 1), 200)
        first_restore_commit = time.monotonic() - recovery_start
        restored_result = first.wait(200)
        fourth_result = gpu_pool.request("report/" + first.id + ".summary")

        stop_controller(recovery)
        recovery = None
        original = start_controller(args.payload, state, log)
        for job in (first, second, third):
            job.wait(200)
        await_state(lambda: failed.status["status"] == "failed", 90)
        result = gpu_pool.request("queue-summary")
        assert result["counts"] == {"completed": 3, "cancelled": 1, "failed": 1}
        assert result["peak_queue_depth"] >= 3 and cancelled.status["status"] == "cancelled"
        original_result = first.wait(1)
        original_weights = Path(original_result["adapter_path"]) / "model.safetensors"
        restored_weights = Path(restored_result["adapter_path"]) / "model.safetensors"
        assert original_weights.read_bytes() == restored_weights.read_bytes()
        return {"queue": result, "recovery": {
            "local_only": True, "coordinator_killed": True, "snapshot_taken_live": True,
            "snapshot": snapshot, "restore": restore, "tampered_backup_rejected": True,
            "archive_restored_before_queue_resumed": True, "worker_tokens_rotated": True,
            "failure_to_first_restored_commit_seconds": first_restore_commit,
            "matches_original_weights_byte_for_byte": True},
            "resource_accounting": fourth_result.get("resources")}
    finally:
        for process in (recovery, original):
            if process is not None and process.poll() is None:
                stop_controller(process)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("payload", "assets", "output"):
        parser.add_argument("--" + field, required=True, type=lambda item: Path(item).resolve())
    args = parser.parse_args()
    summary = verify(args)
    (args.output / "operations.json").write_text(json.dumps(summary, indent=2) + "\n")
