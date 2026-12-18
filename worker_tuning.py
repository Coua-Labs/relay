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
        self.seconds = 0
        self.reused = False
        self.device = next(model.parameters()).device
        self.profile = None
        self.extra_bytes = 0
        requested = settings.get("worker_optimization", "fp32")
        self.precision = "fp32"
        self.fallback = None
        configured = settings.get("active_microbatch", 1)
        modern = settings.get("workload_contract") in ("causal-lora-v2", "torch-supervised-v1")
        self.batch = configured if modern else 1
        if self.device.type != "cuda":
            if requested != "fp32":
                self.fallback = "CUDA unavailable"
            return
        self.batch = 1
        if requested in ("bf16", "auto") and self.cuda.is_bf16_supported():
            self.precision = "bf16"
        elif requested == "fp16" and self.cuda.get_device_capability(self.device)[0] >= 7:
            self.precision = "fp16"
        elif requested != "fp32":
            self.fallback = "Requested precision is unavailable on this GPU"
        if modern:
            limit = min(max(1, settings.get("active_microbatch_limit", configured)), len(rows), 64)
            if settings.get("lora_dropout") or getattr(self.workload, "randomized", False):
                limit = 1
            self.candidates = tuple(sorted({limit, *(n for n in (1, 2, 4, 8, 16, 32, 64) if n <= limit)}))
        started = time.perf_counter()
        width = settings.get("tuning_window") or max(self.workload.input_size(row) for row in rows)
        gpu = self.cuda.get_device_properties(self.device)
        identity = [
            "validated-v2", str(getattr(gpu, "uuid", None) or gpu.name), gpu.total_memory, gpu.major, gpu.minor,
            train.torch.version.cuda, train.torch.__version__, settings.get("model_revision"), settings.get("worker_program"),
            self.workload.calibration_key(model), width, settings.get("global_batch"),
            requested, self.precision, self.candidates,
        ]
        option_keys = ("model_content_sha256", "lora_rank", "lora_alpha", "lora_targets", "lora_dropout",
                       "lora_bias", "lora_modules_to_save", "loss", "input_shape", "output_shape",
                       "training_mode", "reduction", "class_weights")
        identity.append({key: settings[key] for key in option_keys if key in settings})
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.profile = Path(cache) / f"se315-tuning-{digest}.json"
        free, total = self.cuda.mem_get_info(self.device)
        headroom = max(512 * 1024**2, total // 10)
        if self.load_profile(max(0, free - headroom)):
            self.seconds = time.perf_counter() - started
            return

        sample = [row for row in rows[:8] if self.workload.gradient_weight([row]) > 0][:2]
        if not sample:
            sample = [self.workload.calibration_row(width)]
        if self.precision != "fp32":
            reference = self.workload.gradients(model, sample, 1)
            candidate = self.compute(model, sample, 1)
            if (not math.isfinite(reference[2]) or reference[1] <= 0
                    or any(not train.torch.isfinite(value).all() for value in reference[0].values())):
                raise ValueError("The FP32 calibration reference is non-finite or has no valid targets.")
            if (self.precision != "fp32" and
                    (gradient_error(reference[0], candidate[0]) > .08
                     or abs(reference[2] - candidate[2]) / reference[1] > .12)):
                self.fallback = "Mixed-precision calibration exceeded the FP32 error bounds"
                self.precision = "fp32"
        row = self.workload.calibration_row(width)
        reserved = self.cuda.memory_reserved(self.device)
        best = 0.
        for batch in self.candidates:
            if batch > len(rows):
                break
            self.cuda.reset_peak_memory_stats(self.device)
            try:
                _, _, loss, seconds = self.compute(model, [row] * batch, batch)
                peak = self.cuda.max_memory_reserved(self.device)
                if batch > 1 and peak - reserved > max(0, free - headroom):
                    self.reset_memory()
                    break
                rate = self.workload.work([row] * batch) / max(seconds, 1e-9)
                if rate > best and math.isfinite(loss):
                    self.batch, best = batch, rate
                    self.extra_bytes = max(0, peak - reserved)
            except train.torch.cuda.OutOfMemoryError:
                self.reset_memory()
                if batch == 1:
                    raise
                break
        self.seconds = time.perf_counter() - started
        self.save()

    def load_profile(self, available):
        if self.profile.is_file():
            try:
                saved = json.loads(self.profile.read_bytes())
                if (saved["batch"] in self.candidates and saved.get("precision") in ("fp32", self.precision)
                        and type(saved["extra_bytes"]) is int and 0 <= saved["extra_bytes"] <= available):
                    self.extra_bytes = saved["extra_bytes"]
                    self.batch = saved["batch"]
                    self.precision = saved["precision"]
                    self.fallback = saved.get("fallback")
                    self.reused = True
                    return True
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return False

    def save(self):
        if self.profile is None:
            return
        temp = self.profile.with_suffix(".tmp")
        try:
            temp.write_text(json.dumps({"batch": self.batch, "extra_bytes": self.extra_bytes,
                                        "precision": self.precision, "fallback": self.fallback}), encoding="utf-8")
            temp.replace(self.profile)
        except OSError:
            pass  # A read-only cache must not prevent training.

    def reset_memory(self):
        self.model.zero_grad(set_to_none=True)
        self.cuda.empty_cache()

    def compute(self, model, rows, batch):
        precision = self.precision
        if precision != "fp32":
            scales = (1024, 128, 16, 1) if precision == "fp16" else (1,)
            for scale in scales:
                result = self.workload.gradients(model, rows, batch, precision=precision, loss_scale=scale)
                if math.isfinite(result[2]) and all(train.torch.isfinite(gradient).all() for gradient in result[0].values()):
                    return result
            self.fallback = "Non-finite " + precision + " gradient or loss"
            self.precision = "fp32"
        result = self.workload.gradients(model, rows, batch)
        if not math.isfinite(result[2]) or any(not train.torch.isfinite(value).all() for value in result[0].values()):
            raise ValueError("FP32 also produced non-finite loss or gradients.")
        return result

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
