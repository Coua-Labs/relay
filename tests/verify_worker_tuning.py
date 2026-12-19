"""Small matched CUDA timing and numerical check for the optional worker kernel."""

import argparse
import json
from pathlib import Path
import statistics
import tempfile
import time

import train
from worker_tuning import Tuning, gradient_error


def benchmark(model_path, mode, submission=None, diagnose=False):
    config = dict(workload="qwen", seed=315, precision="fp32", lora_rank=4, lora_alpha=8,
                  tuning_window=32, worker_optimization=mode)
    model = train.build(config, model_path, "cuda")
    rows = [{"tokens": [idx + 1] + list(range(1, width)), "labels": [-100] + list(range(1, width))}
            for idx, width in enumerate([16, 29, 31, 25, 26, 32, 20, 28])]
    if submission:
        rows = [row for role in ("host", "guest")
                for row in json.loads((submission / "data" / f"{role}.json").read_bytes())[:4]]
        config["tuning_window"] = max(len(row["tokens"]) for row in rows)
    train.gradients(model, rows[:1], 1)
    pairs = []
    with tempfile.TemporaryDirectory() as folder:
        started = time.perf_counter()
        tuning = Tuning(model, rows, config, Path(folder))
        calibration = time.perf_counter() - started
        for index in range(3):
            def baseline():
                return train.gradients(model, rows, 1)

            if index % 2:
                candidate = tuning.gradients(model, rows)
                baseline_run = baseline()
            else:
                baseline_run = baseline()
                candidate = tuning.gradients(model, rows)
            reference, count, loss, seconds = baseline_run
            actual, actual_count, actual_loss, candidate_seconds = candidate
            assert count == actual_count
            assert all(train.torch.isfinite(tensor).all() for tensor in actual.values())
            relative = gradient_error(reference, actual)
            loss_difference = abs(actual_loss - loss) / count
            max_abs = max((actual[key] - ref).abs().max().item() for key, ref in reference.items())
            effective = tuning.precision
            passed = (relative <= (.001 if effective == "fp32" else .08)
                      and loss_difference <= (5e-5 if effective == "fp32" else .12))
            if not diagnose:
                assert passed, (mode, effective, relative, loss_difference)
            pairs.append(dict(baseline_compute_seconds=seconds, tuned_compute_seconds=candidate_seconds,
                              valid_targets=count, loss_delta=loss_difference, gradient_max_abs=max_abs,
                              gradient_relative_l2=relative, passed=passed))
        reused = Tuning(model, rows, config, Path(folder))
        assert reused.reused and reused.batch == tuning.batch
        print(json.dumps(dict(mode=mode, microbatch=tuning.batch, calibration_seconds=calibration, pairs=pairs,
                              warmed_compute_speedup=statistics.median(
                                  pair["baseline_compute_seconds"] / pair["tuned_compute_seconds"] for pair in pairs),
                              telemetry=tuning.telemetry()), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--mode", default="fp32")
    parser.add_argument("--submission", type=Path)
    parser.add_argument("--diagnose", action="store_true")
    args = parser.parse_args()
    benchmark(args.model, args.mode, args.submission, args.diagnose)
