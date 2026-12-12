
"""Chronological WAN replay. Reports predictions for groups with measured comparators."""
import json
from pathlib import Path
from statistics import median

from execution import choose

ROOT = Path(__file__).resolve().parent / "evidence" / "adaptive"
DEVICES = [dict(role="host", uuid="RTX", driver="historical", missing=0, ready=True),
           dict(role="guest", uuid="T4", driver="historical", missing=0, ready=True)]
STAMP = 1000


def read(path):
    return json.loads((ROOT / path).read_bytes())


def job(batch, steps, recipe, *, prefetch=False):
    return dict(batch=batch, steps=steps, recipe=recipe, image="historical-qwen",
                targets=127, adapter=1_094_464, gradient=1_094_464, prefetch=prefetch)


def record(spec, role, rates, transfers, startup, coordinator, **extra):
    return dict(uuid=DEVICES[role]["uuid"], driver="historical", local=role==0,
                stamp=STAMP, image=spec["image"], recipe=spec["recipe"], targets_per_example=127,
                rate=median(rates), transfer=median(transfers), startup=startup,
                coordinator=coordinator, **extra)


def traced(spec, mode, role):
    who = DEVICES[role]["role"]
    rows = mode["trace"]
    return record(spec, role, [r["split"][who] * 127 / r["workers"][who]["actual_compute_seconds"] for r in rows],
                  [r["workers"][who]["adapter_download_seconds"] + r["workers"][who]["gradient_upload_seconds"] for r in rows],
                  max(0, mode["whole_job_seconds"] - mode["update_window_seconds"]),
                  median(r["cpu_aggregation_optimizer_checkpoint_s"] for r in rows))


def overnight(spec, mode, role):
    worker = mode["worker_median"][DEVICES[role]["role"]]
    examples = mode["share"] if role == 0 else spec["batch"] - mode["share"]
    return record(spec, role, [examples * 127 / worker["actual_compute_seconds"]],
                  [worker["adapter_download_seconds"] + worker["gradient_upload_seconds"]],
                  max(0, mode["whole_job_wall_seconds"] - mode["steady_commit_seconds_including_later_warmups"]), .8)


def compare(spec, history, label, observations, shared):
    plan = choose(DEVICES, history, spec, now=STAMP)
    selected_mode = shared if "guest" in plan["selected"] else "solo"
    observed_groups = {"solo": observations["solo"], shared: observations[shared]}
    fastest = min(observed_groups, key=observed_groups.get)
    best_any = min(observations, key=observations.get)
    observed = observed_groups[selected_mode]
    return dict(case=label, selected=selected_mode, predicted_seconds=plan["seconds"],
                predicted_guest_examples=plan["split"].get("guest", 0),
                observed_comparator_seconds=observed,
                prediction_error_seconds=round(plan["seconds"]-observed, 2) if plan["seconds"] is not None else None,
                fastest_group=fastest, correct_group=selected_mode==fastest,
                group_regret_seconds=round(observed-observed_groups[fastest], 2),
                hindsight_mode=best_any, observed_comparators_seconds=observations)


def replay():
    calibration = read("fullspeed/calibration.json")
    conf = read("fullspeed/confirmation.json")
    rows = []
    for batch in (32, 64, 128):
        pilot = read(f"overnight/calibration-{batch}.json")
        paired = next(x for x in pilot["calibration"] if x["mode"] == "fixed" and x["share"] == pilot["selected"])
        for pair in read(f"overnight/pairs-{batch}.json"):
            first = pair["trials"][0]
            spec = job(batch, first["warmup"] + first["measured"], f"overnight-{batch}")
            history = [overnight(spec, pilot["calibration"][0], 0), overnight(spec, paired, 1)]
            observed = {x["mode"]: x["whole_job_wall_seconds"] for x in pair["trials"]}
            rows.append(compare(spec, history, f"overnight {batch} block {pair['block']+1}", observed, "fixed"))
    for batch in (512,):
        cases = [pair for pair in calibration if pair["two_gpu"]["batch"] == batch]
        spec = job(batch, 3, f"pilot-{batch}")
        # The 512 comparator has its own solo run. Calibrate solo from the older 256 run.
        if batch == 512:
            history = [traced(spec, calibration[0]["solo"], 0), traced(spec, cases[0]["two_gpu"], 1)]
            for pair in cases[1:]:
                shared = f"fixed-{pair['two_gpu']['guest_examples_requested']}"
                rows.append(compare(spec, history, f"512 {shared}",
                                    {"solo": pair["solo"]["whole_job_seconds"], shared: pair["two_gpu"]["whole_job_seconds"]}, shared))
    for i, pair in enumerate(conf, 1):
        spec = job(1024, 6, "warm-1024-fixed")
        train = next(p for p in calibration if p["two_gpu"]["batch"] == 1024
                     and p["two_gpu"]["guest_examples_requested"] == 168)
        history = [traced(spec, train["solo"], 0), traced(spec, train["two_gpu"], 1)]
        rows.append(compare(spec, history, f"1024 confirm {i}",
                            {"solo": pair["solo"]["whole_job_seconds"], "fixed-856/168": pair["two_gpu"]["whole_job_seconds"]},
                            "fixed-856/168"))
    main = read("batch2048/primary.json")
    spec = job(2048, 9, "cached-2048")
    calibration = main[0]["modes"]
    records = []
    for role, mode in ((0, "solo"), (1, "automatic")):
        raw = calibration[mode]
        w = raw["last_worker_timing"][DEVICES[role]["role"]]
        records.append(record(spec, role, [w["count"]/w["actual_compute_seconds"]],
                              [w["adapter_download_seconds"] + w["gradient_upload_seconds"]],
                              max(0, raw["whole_job_seconds"] - sum(raw["step_seconds"])), 1))
    for row in main[1:]:
        observations = {mode: x.get("probe_inclusive_seconds", x["whole_job_seconds"])
                        for mode, x in row["modes"].items()}
        rows.append(compare(spec, records, f"2048 cached block {row['block']}", observations, "automatic"))
    bundle = read("input-bundle/t4-comparison.json")
    return dict(method="No held-out timing enters prediction. Group scoring uses observed policy comparators; predicted splits need not match those comparators.",
                calibration_only=["256 WAN: no independent solo confirmation", "bundle modes: one matched block per recipe, no earlier comparable timing"],
                cases=rows, bundle_observations_seconds={mode: x["whole_job_seconds"] for mode,x in bundle.items()},
                measurement_overhead_seconds=0)


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))

