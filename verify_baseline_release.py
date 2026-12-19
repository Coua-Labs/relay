"""Recheck the frozen 0.5.0 notebook path through an isolated packaged controller."""
import argparse
import base64
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
WORKER = "sha256:9cfa492a70ab7dfdae168bbedbf177fc2523920291ef5ab1fff064bb608624fa"
MODELS = (
    ("Qwen/Qwen2.5-0.5B", "qwen", 2),
    ("HuggingFaceTB/SmolLM2-135M", "smollm2", 1),
)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify_bundle(bundle):
    entries = (bundle / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines()
    if not entries:
        raise ValueError("The release checksum list is empty.")
    for line in entries:
        expected, relative = line.split("  ", 1)
        path = (bundle / relative).resolve()
        if not path.is_relative_to(bundle) or digest(path) != expected:
            raise ValueError(f"Release checksum mismatch for {relative}.")
    return len(entries)


def await_state(predicate, seconds=240):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if result := predicate():
            return result
        time.sleep(.15)
    raise TimeoutError("The expected application state did not arrive.")


def run(args):
    package = args.candidate or args.bundle
    if args.candidate:
        verify_bundle(package)
    if digest(package / "SE315-Setup.exe") != digest(args.payload / "SE315-Setup.exe"):
        raise ValueError("The installed payload differs from the supplied Windows installer.")
    release = json.loads((args.payload / "release.json").read_bytes())
    assert release["worker_image"] == WORKER
    if not args.candidate:
        assert release["version"] == "0.5.0"
    wheel = package / f"gpu_pool-{release['notebook_version']}-py3-none-any.whl"
    sys.path.insert(0, str(wheel))
    import gpu_pool

    dataset = args.bundle / "installer/examples/sample.jsonl"
    args.output.mkdir(parents=True, exist_ok=False)
    summary = []
    for model, folder, steps in MODELS:
        host_assets = args.qwen_assets if folder == "qwen" else args.smollm_assets
        model_path = host_assets / folder / "model"
        trial = args.output / folder
        state = trial / "state"
        state.mkdir(parents=True)
        os.environ["SE315_STATE_DIR"] = str(state)
        delay = args.restart and steps == 2
        env = dict(os.environ, TRANSFORMERS_VERBOSITY="error", HF_HUB_DISABLE_PROGRESS_BARS="1")
        if delay:
            env.update(SE315_TEST_DELAY_ROLE="host", PILOT_DELAY_PER_TARGET=".08")

        def start():
            with (trial / "controller.log").open("ab") as log:
                return subprocess.Popen(
                    [str(args.payload / "python/python.exe"), "-X", "utf8", str(args.payload / "gui.py"),
                     "--serve", "--state-dir", str(state)],
                    env=env, stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW,
                )

        def ready(previous=None):
            def probe():
                try:
                    info = json.loads((state / "gui-service.json").read_bytes())
                    if info["pid"] == previous:
                        return None
                    return gpu_pool.request("status")
                except (OSError, ValueError, RuntimeError):
                    return None
            return await_state(probe, 25)

        def wait_for_first(job):
            status = job.status
            if status["stage"] in ("error", "stopped"):
                raise RuntimeError(status["message"])
            return status if status.get("completed_updates", 0) >= 1 else None

        started = time.monotonic()
        proc = start()
        try:
            ready()
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            gpu_pool.request("project-profile", {"mode": "solo", "settings": {
                "host_assets": str(host_assets), "cache": str(trial / "cache"), "port": port,
                "worker_optimization": args.optimization if not delay else "off",
            }})
            job = gpu_pool.fit_text(dataset, model=model, model_path=model_path,
                                    steps=steps, batch=8, sequence_length=64, validation_rows=2)
            queue_checked = False
            if delay:
                staged = state / "submissions" / job.id
                recipe = json.loads((staged / "recipe.json").read_bytes())
                pools = [json.loads((staged / "data" / f"{role}.json").read_bytes()) for role in ("host", "guest")]
                rows = [{key: row[key] for key in ("tokens", "labels")}
                        for i in range(steps) for pool in pools for row in pool[i * 4:i * 4 + 4]]
                queued = gpu_pool.Job(gpu_pool.request("project-submit", dict(
                    rows=rows, batch=8, steps=steps, learning_rate=recipe["learning_rate"] * 2,
                    frozen_sha256=recipe["frozen_sha256"],
                    initial=base64.b64encode((staged / "initial.safetensors").read_bytes()).decode(),
                ))["id"])
                assert queued.status["queue_position"] == 1
                queued.cancel()
                first = await_state(lambda: wait_for_first(job))
                checkpoint = Path(first["checkpoint"])
                identity = json.loads((checkpoint.parent / "host.json").read_bytes())["container"]
                assert identity.startswith("se315-p3-authority-" + job.id + "-")
                proc.kill()
                proc.wait(timeout=10)
                subprocess.run(["docker", "kill", identity], check=True, capture_output=True, timeout=20)
                with closing(sqlite3.connect(checkpoint)) as database:
                    assert database.execute("SELECT step FROM commits").fetchall() == [(0,)]
                previous = proc.pid
                proc = start()
                ready(previous)
                assert queued.status["status"] == "cancelled"
                queue_checked = True

            result = job.wait(timeout=300)
            await_state(lambda: not gpu_pool.request("status")["busy"], 25)
            training_seconds = time.monotonic() - started
            assert result["completed_updates"] == steps and result["receipts"] == {"host": steps}
            if delay:
                assert Path(result["checkpoint"]) == checkpoint
            checkpoint = Path(result["checkpoint"])
            report = gpu_pool.request("report/" + job.id + ".json")
            assert report["status"] == "completed" and len(report["updates"]) == steps
            assert all(update["training_loss"] > 0 for update in report["updates"])
            origin, key = gpu_pool.service()
            route = origin + "/api/report/" + job.id + ".csv"
            with urlopen(Request(route, headers={"X-SE315-Key": key}), timeout=10) as response:
                assert len(response.read().splitlines()) == steps + 1
            try:
                urlopen(route, timeout=10).close()
            except HTTPError as error:
                assert error.code in (403, 404)
            else:
                raise AssertionError("Unauthenticated report request succeeded")
            with closing(sqlite3.connect(checkpoint)) as database:
                commits = database.execute("SELECT step,metadata FROM commits ORDER BY step").fetchall()
                assert [step for step, _ in commits] == list(range(steps))
                for step, metadata in commits:
                    plan = json.loads(metadata)["plan"]
                    expected = [f"submitted-{index:06d}" for index in range(step * 8, (step + 1) * 8)]
                    assert plan["global_examples"] == expected
                    assert sorted(plan["assignments"]["host"]) == expected
            adapter = Path(result["adapter_path"])
            audit = subprocess.run(
                [sys.executable, "-X", "utf8", str(args.bundle / "installer/examples/load_adapter.py"), str(adapter)],
                check=True, capture_output=True, text=True, timeout=120,
                env=dict(env, SE315_BASE_MODEL=str(model_path)),
            )
            reload_result = json.loads(audit.stdout.splitlines()[-1])
            assert reload_result["verified"] and abs(reload_result["loss"] - result["evaluation"]["loss"]) < .0001
            manifest = json.loads((checkpoint.parent / "manifest.json").read_bytes())
            staged = state / "submissions" / job.id
            summary.append({
                "model": model, "version": release["version"], "image": WORKER, "steps": steps, "examples_per_update": 8,
                "controller_and_authority_restarted": delay, "cancelled_job_survived_restart": queue_checked,
                "submission_to_completed_report_seconds": round(training_seconds, 3),
                "held_out_loss": result["evaluation"]["loss"], "independent_reload_loss": reload_result["loss"],
                "checkpoint_bytes": checkpoint.stat().st_size, "checkpoint_sha256": digest(checkpoint),
                "dataset_sha256": digest(dataset), "initial_adapter_sha256": digest(staged / "initial.safetensors"),
                "manifest_sha256": digest(checkpoint.parent / "manifest.json"),
                "recipe": manifest["training"], "updates": report["updates"],
            })
            (trial / "reference.json").write_text(json.dumps(summary[-1], indent=2) + "\n", encoding="utf-8")
            print(json.dumps(summary[-1], ensure_ascii=True), flush=True)
        finally:
            if proc.poll() is None:
                try:
                    gpu_pool.request("stop", {})
                    await_state(lambda: not gpu_pool.request("status")["busy"], 20)
                except (RuntimeError, TimeoutError):
                    pass
                proc.terminate()
                proc.wait(timeout=12)
    (args.output / "baseline.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=lambda path: Path(path).resolve())
    parser.add_argument("--payload", type=Path, help="Installed Windows release directory")
    parser.add_argument("--candidate", type=lambda path: Path(path).resolve(),
                        help="Retest the frozen workloads with this candidate's installer and wheel.")
    parser.add_argument("--qwen-assets", type=lambda path: Path(path).resolve())
    parser.add_argument("--smollm-assets", type=lambda path: Path(path).resolve())
    parser.add_argument("--output", type=lambda path: Path(path).resolve())
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--optimization", choices=("off", "fp32", "auto"), default="off")
    args = parser.parse_args()
    print(f"Verified {verify_bundle(args.bundle)} immutable release checksums.", flush=True)
    if args.payload:
        if not all((args.qwen_assets, args.smollm_assets, args.output)):
            parser.error("Packaged training requires both host asset directories and a fresh output directory.")
        run(args)
