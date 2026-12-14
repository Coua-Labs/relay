"""Exercise the generic causal notebook API against a development launcher payload."""
import argparse
from contextlib import closing
import csv
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import time

from installer import gpu_pool
from verify_baseline_release import await_state


GPT2 = "hf-internal-testing/tiny-random-gpt2"
GPT2_REVISION = "71034c5d8bde858ff824298bdedc65515b97d2b9"


def service(payload, state, log, inject=False):
    env = dict(os.environ, TRANSFORMERS_VERBOSITY="error", HF_HUB_DISABLE_PROGRESS_BARS="1")
    if inject:
        env.update(SE315_TEST_DELAY_ROLE="host", PILOT_DELAY_PER_TARGET=".015")
    with log.open("ab") as output:
        return subprocess.Popen([str(payload / "python/python.exe"), "-X", "utf8", str(payload / "gui.py"),
                                 "--serve", "--state-dir", str(state)], env=env, stdout=output, stderr=output,
                                creationflags=subprocess.CREATE_NO_WINDOW)


def check_reload(adapter_dir, staged, evaluation):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(staged / "model", torch_dtype=torch.float32,
                                                local_files_only=True, trust_remote_code=False,
                                                use_safetensors=True, attn_implementation="eager")
    model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False).eval()
    loss, weight = 0.0, 0
    with torch.no_grad():
        for row in evaluation["examples"]:
            tokens = torch.tensor([row["tokens"]])
            count = sum(item != -100 for item in row["labels"][1:])
            loss += count * model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                  labels=torch.tensor([row["labels"]])).loss.item()
            weight += count
    assert weight == evaluation["valid_targets"]
    assert abs(loss / weight - evaluation["loss"]) < 1e-4, (loss / weight, evaluation["loss"])
    return loss / weight


def check_partition(staged, recipe):
    import train

    profile = train.workload_profile(recipe)
    model = profile.build(recipe, staged / "model")
    tensors = profile.decode((staged / "initial.safetensors").read_bytes())
    rows = profile.prepare_pools(staged)["host"][:recipe["global_batch"]]
    profile.restore(model, tensors)
    reference = profile.gradients(model, rows, recipe["microbatch"])
    parts = []
    for shard in (rows[:1], rows[1:]):
        profile.restore(model, tensors)
        parts.append(profile.gradients(model, shard, 1))
    assert reference[1] == sum(part[1] for part in parts)
    assert abs(reference[2] - sum(part[2] for part in parts)) < 1e-4
    comparison = train.compare(profile.reduce([reference]), profile.reduce(parts), atol=2e-6, rtol=1e-3)
    assert comparison["pass"]
    return comparison["max_abs"]


def main(args):
    args.output.mkdir(exist_ok=False, parents=True)
    rows = args.output / "instructions.csv"
    with rows.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("prompt", "response"))
        writer.writeheader()
        for index in range(8):
            prompt = ("example code trains data on a local GPU. " * (10 + index % 3)) + f"Explain test {index}."
            writer.writerow({"prompt": prompt, "response": "The worker returns gradients and keeps its model fixed."})
    scenarios = [
        ("gpt2", GPT2, rows,
         dict(format="instruction", revision=GPT2_REVISION, cache_dir=args.hub_cache, local_files_only=True,
              epochs=2, batch=3, sequence_length=256, validation_rows=2, lora_rank=2, lora_alpha=4,
              lora_dropout=.05, lora_targets=["c_attn"], microbatch=2, lora_bias="lora_only",
              lr_schedule="linear", warmup_steps=1, evaluation_interval=2, checkpoint_interval=2, shuffle=True)),
        ("qwen", gpu_pool.MODEL, args.sample,
         dict(model_path=args.assets / "qwen/model", steps=1, batch=3, sequence_length=144, validation_rows=2,
              lora_rank=3, lora_targets=["q_proj"], microbatch=2)),
        ("smollm2", "HuggingFaceTB/SmolLM2-135M", args.sample,
         dict(model_path=args.smol_assets / "smollm2/model", steps=1, batch=5, sequence_length=160,
              validation_rows=1, lora_rank=1, lora_targets=["v_proj"], lora_bias="all",
              lora_modules_to_save=["input_layernorm"], microbatch=2)),
    ]
    records = []
    for label, model, dataset, options in scenarios:
        trial = args.output / label
        state = trial / "state"
        state.mkdir(parents=True)
        os.environ["SE315_STATE_DIR"] = str(state)
        restart = label == "gpt2"
        proc = service(args.payload, state, trial / "controller.log", restart)
        try:
            await_state(lambda: (state / "gui-service.json").is_file(), 25)
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            asset_root = args.smol_assets if label == "smollm2" else args.assets
            gpu_pool.request("project-profile", {"mode": "solo", "settings": {
                "host_assets": str(asset_root), "cache": str(trial / "cache"), "port": port,
                "worker_optimization": "off",
            }})
            job = gpu_pool.fit_causal(dataset, model=model, **options)

            def first():
                status = job.status
                if status["stage"] in ("error", "stopped", "interrupted"):
                    raise RuntimeError(status["message"])
                return status if status.get("completed_updates", 0) >= 1 else None

            if restart:
                before = await_state(first, 180)
                checkpoint = Path(before["checkpoint"])
                container = json.loads((checkpoint.parent / "host.json").read_bytes())["container"]
                proc.kill()
                proc.wait(10)
                subprocess.run(["docker", "kill", container], check=True, capture_output=True, timeout=20)
                with closing(sqlite3.connect(checkpoint)) as database:
                    assert database.execute("SELECT step FROM commits").fetchall() == [(0,)]
                proc = service(args.payload, state, trial / "controller.log", restart)
                await_state(lambda: json.loads((state / "gui-service.json").read_bytes())["pid"] == proc.pid, 25)
            result = job.wait(240)
            checkpoint = Path(result["checkpoint"])
            staged = state / "submissions" / job.id
            expected_steps = 4 if restart else 1
            assert result["completed_updates"] == expected_steps
            with closing(sqlite3.connect(checkpoint)) as database:
                commits = [json.loads(record[0]) for record in database.execute(
                    "SELECT metadata FROM commits ORDER BY step")]
                ids = [key for commit in commits for key in commit["plan"]["global_examples"]]
                assert len(ids) == len(set(ids)) == expected_steps * options["batch"]
                assert all(commit["work_units"] == commit["valid_targets"] for commit in commits)
                if restart:
                    assert database.execute("SELECT step FROM checkpoint_history ORDER BY step").fetchall() == [(2,), (4,)]
                    assert [commit["step"] + 1 for commit in commits if "evaluation" in commit] == [2, 4]
                    assert len(json.loads((staged / "data/host.json").read_bytes())[0]["tokens"]) > 128
            reload_loss = check_reload(Path(result["adapter_path"]), staged, result["evaluation"])
            record = dict(model=result["source"]["model"], source=result["source"], recipe=result["recipe"],
                          updates=expected_steps, rows=len(ids), restart=restart, reload_loss=reload_loss,
                          eval_updates=[commit["step"] + 1 for commit in commits if "evaluation" in commit],
                          targets=[commit["valid_targets"] for commit in commits])
            if restart:
                record["two_partition_gradient_max_abs"] = check_partition(staged, result["recipe"])
            records.append(record)
            print(json.dumps(record), flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(10)
    (args.output / "generic-causal.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("payload", "assets", "smol-assets", "hub-cache", "sample", "output"):
        cli.add_argument("--" + name, required=True, type=lambda path: Path(path).resolve())
    main(cli.parse_args())
