import json
import math
import os
from pathlib import Path
import socket
import time

import adaptive_worker
import train
import worker

url, token, role = (os.environ[key] for key in ("PILOT_URL", "PILOT_TOKEN", "PILOT_ROLE"))
manifest, *_ = worker.request(url, "/manifest", token)
cache = Path("/cache")
for item in manifest["files"]:
    assert adaptive_worker.digest(cache / item["path"]) == item["sha256"]
assignment, *_ = worker.request(url, "/assignment", token)
assert assignment["worker"] == role
model = train.build(manifest["training"], str(cache / "model"), "cuda")
rows = adaptive_worker.Inputs(url, token, cache).prepare(assignment)
barrier = os.environ.get("PILOT_BARRIER")
if barrier:
    warm = worker.result(model, rows, assignment, 1)
    assert warm["count"] > 0 and math.isfinite(warm["loss_sum"])
    print(json.dumps({"event": "ready", "role": role, "warmup_seconds": warm["compute_seconds"]}), flush=True)
    deadline = time.monotonic() + 180
    while not (cache / (barrier + ".go")).is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError("CUDA overlap barrier timed out")
        time.sleep(.02)
start = time.time()
passes = 0
while True:
    result = worker.result(model, rows, assignment, 1)
    assert result["count"] > 0 and math.isfinite(result["loss_sum"])
    assert all(train.torch.isfinite(tensor).all() for tensor in train.unpack(
        adaptive_worker.base64.b64decode(result["gradients"])).values())
    passes += 1
    print(json.dumps({"event": "forward_backward", "role": role, "pass": passes,
                      "ended_unix": time.time(), "valid_targets": result["count"],
                      "compute_seconds": result["compute_seconds"]}), flush=True)
    if passes >= int(os.environ.get("PILOT_MIN_PASSES", "1")) and time.time() - start >= float(
            os.environ.get("PILOT_MIN_SECONDS", "0")):
        break
print(json.dumps({"pass": True, "role": role, "worker_hostname": socket.gethostname(),
                  "gpu": train.torch.cuda.get_device_name(), "torch": train.torch.__version__,
                  "cuda": train.torch.version.cuda, "started_unix": start, "ended_unix": time.time(),
                  "passes": passes, "peak_allocated_bytes": train.torch.cuda.max_memory_allocated(),
                  "peak_reserved_bytes": train.torch.cuda.max_memory_reserved()}), flush=True)
