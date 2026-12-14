"""Bounded GPU microbatch calibration for the submitted training kernel."""

import hashlib
import json
import math
from pathlib import Path
import time

import train


def gradient_error(reference, candidate):
    """Compare unscaled gradient sums using a norm that tolerates near-zero entries."""
    delta = sum((reference[key] - candidate[key]).double().square().sum().item() for key in reference)
    magnitude = sum(tensor.double().square().sum().item() for tensor in reference.values())
    return math.sqrt(delta / magnitude) if magnitude else 0 if not delta else float("inf")


class Tuning:
    candidates = (1, 2, 4)

    def __init__(self, model, rows, settings, cache, *, workload=None):
        self.model = model
        self.workload = workload or train.workload_profile(settings)
        self.cuda = train.torch.cuda
        supervised = settings.get("workload_contract") == "torch-supervised-v1"
        generic = settings.get("workload_contract") in ("causal-lora-v2", "torch-supervised-v1")
        configured = settings.get("active_microbatch", 1)
        if generic:
            self.candidates = (1,) if settings.get("lora_dropout") else tuple(sorted({1, configured}))
        self.batch = configured if generic and not settings.get("lora_dropout") else 1
        self.seconds = 0
        self.reused = False
        self.device = next(model.parameters()).device
        self.profile = None
        requested = settings.get("worker_optimization", "fp32")
        self.precision = "fp32"
        self.fallback = None
        if self.device.type != "cuda":
            if requested != "fp32":
                self.fallback = "CUDA unavailable"
            return
        if requested in ("bf16", "auto") and self.cuda.is_bf16_supported():
            self.precision = "bf16"
        elif requested == "fp16" and self.cuda.get_device_capability(self.device)[0] >= 7:
            self.precision = "fp16"
        elif requested != "fp32":
            self.fallback = "Requested precision is unavailable on this GPU"
        started = time.perf_counter()
        if self.precision != "fp32":
            sample = rows[:min(2, len(rows))]
            reference = self.workload.gradients(model, sample, 1)
            candidate = self.compute(model, sample, 1)
            if (self.precision != "fp32" and reference[1] > 0 and
                    (gradient_error(reference[0], candidate[0]) > .08
                     or abs(reference[2] - candidate[2]) / reference[1] > .12)):
                self.fallback = "Mixed-precision calibration exceeded the FP32 error bounds"
                self.precision = "fp32"
        width = settings.get("tuning_window") or max(self.workload.input_size(row) for row in rows)
        gpu = self.cuda.get_device_properties(self.device)
        identity = [
            str(getattr(gpu, "uuid", None) or gpu.name), gpu.total_memory, gpu.major, gpu.minor,
            train.torch.version.cuda, train.torch.__version__, settings.get("model_revision"),
            self.workload.calibration_key(model), settings.get("lora_rank"), settings.get("lora_alpha"), width, settings.get("global_batch"),
            requested, self.precision,
        ]
        if generic:
            identity.extend((self.candidates, settings["model_content_sha256"], settings.get("lora_targets"),
                             settings.get("lora_dropout"), settings.get("lora_bias"), settings.get("lora_modules_to_save")))
        if supervised:
            identity.extend((settings["loss"], settings["input_shape"], settings["output_shape"]))
        digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        self.profile = Path(cache) / f"se315-tuning-{digest}.json"
        free, total = self.cuda.mem_get_info(self.device)
        headroom = max(512 * 1024**2, total // 10)
        self.extra_bytes = 0
        if self.profile.is_file():
            try:
                saved = json.loads(self.profile.read_bytes())
                if (saved["batch"] in self.candidates and saved.get("precision") == self.precision
                        and type(saved["extra_bytes"]) is int
                        and 0 <= saved["extra_bytes"] <= max(0, free - headroom)):
                    self.extra_bytes = saved["extra_bytes"]
                    self.batch = saved["batch"]
                    self.reused = True
                    self.seconds = time.perf_counter() - started
                    return
            except (OSError, ValueError, KeyError, TypeError):
                pass
        row = self.workload.calibration_row(width)
        reserved = self.cuda.memory_reserved(self.device)
        best = 0
        for batch in self.candidates:
            if batch > len(rows):
                break
            self.cuda.reset_peak_memory_stats(self.device)
            try:
                _, _, loss, seconds = self.compute(model, [row] * batch, batch)
                peak = self.cuda.max_memory_reserved(self.device)
                if batch > 1 and peak - reserved > max(0, free - headroom):
                    break
                rate = self.workload.work([row] * batch) / max(seconds, 1e-9)
                if rate > best and math.isfinite(loss):
                    self.batch, best = batch, rate
                    self.extra_bytes = max(0, peak - reserved)
            except train.torch.cuda.OutOfMemoryError:
                self.reset_memory()
                break
        self.seconds = time.perf_counter() - started
        self.save()

    def save(self):
        if self.profile is None:
            return
        temp = self.profile.with_suffix(".tmp")
        try:
            temp.write_text(json.dumps({"batch": self.batch, "extra_bytes": self.extra_bytes,
                                        "precision": self.precision}), encoding="utf-8")
            temp.replace(self.profile)
        except OSError:
            pass  # A read-only cache must not prevent training.

    def reset_memory(self):
        self.model.zero_grad(set_to_none=True)
        self.cuda.empty_cache()

    def compute(self, model, rows, batch):
        precision = self.precision
        if precision != "fp32":
            scales = (8, 1) if precision == "fp16" else (1,)
            for scale in scales:
                result = self.workload.gradients(model, rows, batch, precision=precision, loss_scale=scale)
                if math.isfinite(result[2]) and all(train.torch.isfinite(gradient).all() for gradient in result[0].values()):
                    return result
            self.fallback = "Non-finite " + precision + " gradient or loss"
            self.precision = "fp32"
        return self.workload.gradients(model, rows, batch)

    def gradients(self, model, rows):
        try:
            return self.compute(model, rows, self.batch)
        except train.torch.cuda.OutOfMemoryError:
            if self.batch == 1:
                raise
        self.batch = 1
        self.reset_memory()
        self.save()
        return self.compute(model, rows, self.batch)

    def telemetry(self):
        peak = self.cuda.max_memory_reserved(self.device) if self.device.type == "cuda" else None
        result = dict(worker_microbatch=self.batch, worker_precision=self.precision,
                      precision_fallback=self.fallback, calibration_seconds=self.seconds, tuning_cache_hit=self.reused,
                      peak_reserved_vram_bytes=peak)
        self.seconds = 0
        return result
