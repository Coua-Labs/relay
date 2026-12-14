"""Trusted construction and additive supervised training for PyTorch models."""
import hashlib
import importlib.util
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import torch_recipe
from train import Workload, deterministic, pack, unpack



def load_project(folder, digest, image):
    if f"{digest}@{image}" not in os.environ.get("SE315_APPROVED_WORKLOADS", "").split(","):
        raise ValueError("This worker owner has not approved the exact custom project and runtime image.")
    path = folder / "project.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("The custom project bytes differ from the approved identity.")
    module_spec = importlib.util.spec_from_file_location(f"se315_project_{digest}", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


class Supervised(Workload):
    weight_metric = "gradient_weight"

    def __init__(self, config):
        self.config = config
        self.work_unit = config["work_unit"]

    def build(self, config, model_path, device="cpu"):
        deterministic(config["seed"])
        folder = Path(model_path)
        description = json.loads((folder / "spec.json").read_bytes())
        shape = torch_recipe.model_spec(description["model"])
        project = load_project(folder, shape["package"], config["runtime_image"]) if shape["kind"] == "project" else None
        model = project.build_model(description.get("arguments", {})) if project else torch_recipe.build_layer(shape)
        if not isinstance(model, nn.Module):
            raise ValueError("The model factory must construct a torch.nn.Module.")
        parameters = dict(model.named_parameters())
        if not set(description["frozen"]).issubset(parameters):
            raise ValueError("The frozen parameter list does not match the model.")
        for name in description["frozen"]:
            parameters[name].requires_grad_(False)
        distinct_storage = set()
        for parameter in parameters.values():
            if parameter.dtype != torch.float32:
                raise ValueError("The source model must use FP32. Select mixed precision on the workers.")
            storage = parameter.untyped_storage().data_ptr()
            if storage in distinct_storage:
                raise ValueError("Use one shared Parameter object for tied weights, or use independent storage.")
            distinct_storage.add(storage)
        owned_buffers = {f"{name}.{key}".lstrip(".") for name, layer in model.named_modules()
                         if isinstance(layer, nn.modules.batchnorm._BatchNorm)
                         for key, _ in layer.named_buffers(recurse=False)}
        if any(name not in owned_buffers for name, _ in model.named_buffers()):
            raise ValueError("Stateful buffers outside frozen BatchNorm require a dedicated runtime contract.")
        fixed = folder / "fixed.safetensors"
        if fixed.is_file():
            state = unpack(fixed.read_bytes())
            expected = set(model.state_dict()) - set(self.parameters(model))
            # Tied names may refer to the same trainable Parameter in state_dict.
            aliases = {name for name, value in model.named_parameters(remove_duplicate=False)
                       if value.requires_grad}
            expected -= aliases
            defaults = model.state_dict()
            if (state.keys() != expected or any(value.shape != defaults[name].shape
                                                or value.dtype != defaults[name].dtype
                                                or not torch.isfinite(value).all()
                                                for name, value in state.items())):
                raise ValueError("Fixed tensors differ from the approved model's state schema.")
            model.load_state_dict(state, strict=False)
        model.to(device=device)
        model.train(config["training_mode"] == "train")
        for layer in model.modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                if not layer.track_running_stats:
                    raise ValueError("BatchNorm needs frozen running statistics for reproducible worker splits.")
                layer.eval()
        self.project = project
        self.randomized = config["training_mode"] == "train" and (
            project is not None or any(isinstance(layer, nn.modules.dropout._DropoutNd)
                                       for layer in model.modules()))
        return model

    @staticmethod
    def prepare_pools(artifacts):
        rows = json.loads((artifacts / "data/host.json").read_bytes())
        if not rows or len({row["id"] for row in rows}) != len(rows):
            raise ValueError("Training rows must have unique IDs.")
        return {"host": rows}

    def global_batch(self, pools, step, size):
        ends = self.config["batch_ends"]
        return pools["host"][ends[step - 1] if step else 0:ends[step]]

    def gradient_weight(self, rows):
        return torch_recipe.gradient_weight(rows, self.config)

    def work(self, rows):
        if self.work_unit == "weighted work units":
            return sum(row["work"] for row in rows)
        if self.work_unit == "batches":
            return len(rows) / self.config["global_batch"]
        return len(rows)

    def batch(self, rows, device):
        if self.project and hasattr(self.project, "collate"):
            inputs, labels = self.project.collate(rows, device)
        else:
            shape = self.config["input_shape"]
            inputs = torch.tensor([row["x"] for row in rows], device=device).reshape(len(rows), *shape)
            inputs = inputs.float()
            dtype = torch.long if self.config["loss"] == "cross_entropy" else torch.float32
            labels = torch.tensor([row["y"] for row in rows], device=device, dtype=dtype)
            if dtype == torch.float32:
                labels = labels.reshape(len(rows), *self.config["output_shape"])
        weights = torch.tensor([row["weight"] for row in rows], device=device, dtype=torch.float32)
        return inputs, labels, weights, rows[0].get("id", "calibration")

    def predict(self, model, inputs):
        return (self.project.forward(model, inputs) if self.project and hasattr(self.project, "forward")
                else model(inputs))

    def _losses(self, model, inputs, labels):
        if self.project and hasattr(self.project, "training_step"):
            return self.project.training_step(model, inputs, labels, self.config)
        outputs = self.predict(model, inputs)
        if self.project and hasattr(self.project, "loss"):
            return self.project.loss(outputs, labels, self.config)
        return self.standard_losses(outputs, labels)

    def standard_losses(self, outputs, labels):
        mode = self.config["loss"]
        if mode == "cross_entropy":
            classes = self.config["class_weights"]
            return F.cross_entropy(outputs, labels, weight=outputs.new_tensor(classes) if classes else None,
                                   ignore_index=self.config["ignore_index"], reduction="none")
        if outputs.ndim == 1 and labels.shape == (len(outputs), 1):
            outputs = outputs[:, None]
        if outputs.shape != labels.shape:
            raise ValueError("Regression and binary outputs must match their labels.")
        operation = F.mse_loss if mode == "mse" else F.binary_cross_entropy_with_logits
        losses = operation(outputs, labels, reduction="none").reshape(len(labels), -1)
        return losses.sum(dim=1) if self.config["reduction"] == "sum" else losses.mean(dim=1)

    def loss(self, model, batch):
        inputs, labels, weights, identity = batch
        if self.randomized and model.training:
            devices = [inputs.device.index] if inputs.is_cuda else []
            seed = self.config["seed"] + int.from_bytes(hashlib.sha256(identity.encode()).digest()[:4], "big")
            with torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(seed)
                if inputs.is_cuda:
                    torch.cuda.manual_seed(seed)
                if self.project:
                    python_state, numpy_state = random.getstate(), np.random.get_state()
                    try:
                        random.seed(seed)
                        np.random.seed(seed % 2**32)
                        losses = self._losses(model, inputs, labels)
                    finally:
                        random.setstate(python_state)
                        np.random.set_state(numpy_state)
                else:
                    losses = self._losses(model, inputs, labels)
        else:
            losses = self._losses(model, inputs, labels)
        if losses.shape != weights.shape:
            raise ValueError("The loss must return exactly one scalar per example.")
        if self.config["loss"] == "cross_entropy":
            losses = losses.masked_fill(labels == self.config["ignore_index"], 0)
        return (losses * weights).sum()

    def reduce(self, parts):
        if self.config["reduction"] == "mean":
            return super().reduce(parts)
        return {name: sum(gradients[name] for gradients, *_ in parts) for name in parts[0][0]}

    def gradients(self, model, rows, microbatch, **options):
        if self.randomized:
            microbatch = 1
        return super().gradients(model, rows, microbatch, **options)

    @staticmethod
    def optimizer(parameters, config):
        settings = dict(lr=config["lr"], weight_decay=config["weight_decay"], foreach=False)
        if config["optimizer"] == "sgd":
            return torch.optim.SGD(parameters, **settings, momentum=config["momentum"])
        return (torch.optim.Adam if config["optimizer"] == "adam" else torch.optim.AdamW)(parameters, **settings)

    @staticmethod
    def scheduler(optimizer, config):
        style = config["lr_schedule"]
        warmup = config["warmup_steps"]
        if style == "constant" and not warmup:
            return None

        def factor(step):
            if step < warmup:
                return step / max(1, warmup)
            elapsed = min(1, (step - warmup) / max(1, config["max_steps"] - warmup))
            if style == "linear":
                return 1 - elapsed
            if style == "cosine":
                return (1 + math.cos(math.pi * elapsed)) / 2
            return 1

        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

    def before_optimizer(self, parameters):
        if self.config["gradient_clip"]:
            torch.nn.utils.clip_grad_norm_(list(parameters), self.config["gradient_clip"], error_if_nonfinite=True)

    def input_size(self, row):
        return len(row["x"])

    def calibration_key(self, model):
        return model.__class__.__name__

    def calibration_row(self, width):
        return self.smoke_row()

    def smoke_row(self):
        mode = self.config["loss"]
        output_shape = self.config["output_shape"]
        target = 0 if mode == "cross_entropy" else [0.] * math.prod(output_shape)
        classes = self.config["class_weights"]
        if mode == "cross_entropy" and classes:
            target = next(index for index, weight in enumerate(classes) if weight and index != self.config["ignore_index"])
        if mode == "cross_entropy" and target == self.config["ignore_index"]:
            target = 1
        return {"x": [0.] * math.prod(self.config["input_shape"]), "y": target, "weight": 1, "work": 1}

    def evaluate(self, model, project):
        validation = json.loads((project / "data/validation.json").read_bytes())
        examples = validation or self.prepare_pools(project)["host"][:1]
        previous = model.training
        model.eval()
        try:
            with torch.no_grad():
                if self.project:
                    loss = sum(self.loss(model, self.batch([row], "cpu")).item() for row in examples)
                    metrics = self.project.evaluate(model, examples, self.config) if hasattr(self.project, "evaluate") else {}
                else:
                    predictions, targets = [], []
                    loss = 0.
                    width = min(32, self.config["microbatch"])
                    for start in range(0, len(examples), width):
                        inputs, labels, weights, _ = self.batch(examples[start:start + width], "cpu")
                        outputs = self.predict(model, inputs)
                        terms = self.standard_losses(outputs, labels)
                        loss += (terms * weights).sum().item()
                        predictions.append(outputs)
                        targets.append(labels)
                    outputs, labels = torch.cat(predictions), torch.cat(targets)
                    if self.config["loss"] == "cross_entropy":
                        valid = labels != self.config["ignore_index"]
                        accuracy = (outputs.argmax(dim=1)[valid] == labels[valid]).float().mean().item()
                        metrics = {"accuracy": accuracy if valid.any() else None}
                    elif self.config["loss"] == "mse":
                        errors = outputs.reshape(labels.shape) - labels
                        metrics = {"mae": errors.abs().mean().item(), "rmse": errors.square().mean().sqrt().item()}
                    else:
                        accuracy = ((outputs.reshape(labels.shape) >= 0) == (labels >= .5)).float().mean().item()
                        metrics = {"binary_accuracy": accuracy}
                weight = self.gradient_weight(examples)
                return dict(loss=(loss / weight if weight else None) if self.config["reduction"] == "mean" else loss,
                            gradient_weight=weight, examples=len(examples), metrics=metrics,
                            description="held-out examples" if validation else "first training example")
        finally:
            model.train(previous)
            for layer in model.modules():
                if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                    layer.eval()

    def submitted_initial(self, model, artifacts, submitted):
        raw = (artifacts / "initial.safetensors").read_bytes()
        tensors = self.decode(raw)
        self.restore(model, tensors)
        if not all(torch.isfinite(tensor).all() for tensor in tensors.values()):
            raise ValueError("Initial parameter tensors must be finite.")
        return tensors, raw

    def export_artifact(self, target, source, tensors, model=None):
        weights = {name: value.detach().clone() for name, value in model.state_dict().items()}
        (target / "model.safetensors").write_bytes(pack(weights))
