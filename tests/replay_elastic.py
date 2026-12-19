"""Hold out warm-cache WAN blocks 2–3 and retain Feature 7 residuals."""
from pathlib import Path
import json
import statistics

from replay_execution import DEVICES, STAMP, job, read, record
from execution import choose

blocks = read("batch2048/primary.json")
spec = job(2048, 9, "cached-2048")
pilot = blocks[0]["modes"]
history = []
for index, mode in ((0, "solo"), (1, "automatic")):
    row = pilot[mode]
    role = DEVICES[index]["role"]
    latest = row["last_worker_timing"]
    w = latest[role]
    rate = w["count"] / w["actual_compute_seconds"]
    transfer = w["adapter_download_seconds"] + w["gradient_upload_seconds"]
    attributed = max(x["actual_compute_seconds"] + x["adapter_download_seconds"] + x["gradient_upload_seconds"]
                     for x in latest.values())
    uncovered = max(0, statistics.median(row["step_seconds"][1:]) - attributed - 1)
    history.append(record(spec, index, [rate], [transfer],
                          max(0, row["whole_job_seconds"] - sum(row["step_seconds"])), 1,
                          residual=uncovered))
predicted = choose(DEVICES, history, spec, now=STAMP)
legacy = choose(DEVICES, [dict(h, residual=0) for h in history], spec, now=STAMP)
rows = []
for block in blocks[1:]:
    observed = block["modes"]["automatic"]
    rows.append(dict(block=block["block"], approach="RTX+T4",
                     selected=predicted["selected"], baseline_prediction=legacy["seconds"],
                     revised_prediction=predicted["seconds"], direct_whole_job=observed["whole_job_seconds"],
                     observed_with_probe=observed["probe_inclusive_seconds"],
                     probe_inclusive_error=predicted["seconds"]-observed["probe_inclusive_seconds"],
                     job_only_error=predicted["seconds"]-observed["whole_job_seconds"]))
print(json.dumps(dict(calibration_block=1, residual_seconds=[r["residual"] for r in history],
                      evaluation=rows, caveat="Historical automatic included a separate CUDA calibration and teardown. "
                      "Feature 8 predicts the training run and does not schedule that probe.",),indent=2))
