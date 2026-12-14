"""Portable schema for the trusted PyTorch supervised workload."""
import math
import re

CONTRACT = "torch-supervised-v1"
MAX_ROWS = 65_536
MAX_TENSOR_BYTES = 12 * 1024**2
LOSSES = ("cross_entropy", "mse", "bce_with_logits")
OPTIMIZERS = ("sgd", "adam", "adamw")


def bounded_int(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer between {low} and {high}.")
    return value


def bounded_float(value, name, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}.")
    return value


def dimensions(value, name, *, maximum=2**20):
    if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= 4:
        raise ValueError(f"{name} must contain one to four dimensions.")
    shape = [bounded_int(item, name, 1, maximum) for item in value]
    if math.prod(shape) > maximum:
        raise ValueError(f"{name} is too large.")
    return shape


def layer_spec(spec):
    if not isinstance(spec, dict):
        raise ValueError("A layer must be a mapping.")
    kind = spec.get("kind")
    result = {"kind": kind}
    if kind in ("linear", "conv2d"):
        result.update(input=bounded_int(spec["input"], "input width", 1, 65_536),
                      output=bounded_int(spec["output"], "output width", 1, 65_536),
                      bias=spec.get("bias", True))
        if type(result["bias"]) is not bool:
            raise ValueError("Layer bias must be a boolean.")
        if kind == "conv2d":
            result.update(kernel=bounded_int(spec.get("kernel", 3), "kernel", 1, 31),
                          stride=bounded_int(spec.get("stride", 1), "stride", 1, 16),
                          padding=bounded_int(spec.get("padding", 0), "padding", 0, 31))
    elif kind in ("max_pool2d", "avg_pool2d"):
        result["kernel"] = bounded_int(spec.get("kernel", 2), "pool kernel", 1, 31)
    elif kind == "adaptive_avg_pool2d":
        result["output"] = bounded_int(spec.get("output", 1), "pool output size", 1, 128)
    elif kind in ("batch_norm1d", "batch_norm2d"):
        result["features"] = bounded_int(spec["features"], "batch norm features", 1, 65_536)
        result["epsilon"] = bounded_float(spec.get("epsilon", 1e-5), "epsilon", 1e-12, 1)
    elif kind == "layer_norm":
        result["shape"] = dimensions(spec["shape"], "layer norm shape")
        result["epsilon"] = bounded_float(spec.get("epsilon", 1e-5), "epsilon", 1e-12, 1)
    elif kind == "dropout":
        result["probability"] = bounded_float(spec.get("probability", .5), "dropout probability", 0, .95)
    elif kind not in ("relu", "gelu", "flatten", "sigmoid", "tanh", "identity"):
        raise ValueError(f"Unsupported trusted layer: {kind}.")
    return result


def model_spec(spec):
    if not isinstance(spec, dict):
        raise ValueError("Choose a trusted PyTorch model description.")
    if spec.get("kind") == "project":
        package = spec.get("package")
        if not isinstance(package, str) or not re.fullmatch(r"[a-f0-9]{64}", package):
            raise ValueError("Custom workloads need an approved SHA-256 project identity.")
        return {"kind": "project", "package": package}
    if spec.get("kind") == "sequential":
        layers = spec.get("layers")
        if not isinstance(layers, dict) or not 1 <= len(layers) <= 32:
            raise ValueError("A sequential model needs 1–32 ordered layers.")
        # JSON object keys get sorted when hashed, so preserve construction order explicitly.
        order = spec.get("order", list(layers))
        if not isinstance(order, list) or len(order) != len(layers) or set(order) != layers.keys():
            raise ValueError("Sequential layer order must cover the layer names exactly once.")
        if any(not re.fullmatch(r"[A-Za-z0-9_]+", name) for name in order):
            raise ValueError("Invalid sequential layer name.")
        return {"kind": "sequential", "layers": {name: layer_spec(layers[name]) for name in order}, "order": order}
    return layer_spec(spec)


def recipe(data):
    rows = bounded_int(data["rows_used"], "training rows", 1, MAX_ROWS)
    batch = bounded_int(data["batch"], "batch", 1, MAX_ROWS)
    loss = data.get("loss", "cross_entropy")
    optimizer = data.get("optimizer", "adamw")
    schedule = data.get("lr_schedule", "constant")
    steps = bounded_int(data["steps"], "steps", 1, MAX_ROWS)
    batch_ends = data.get("batch_ends")
    if (not isinstance(batch_ends, list) or len(batch_ends) != steps or batch_ends[-1] != rows
            or any(type(end) is not int or not 1 <= end - start <= batch
                   for start, end in zip([0, *batch_ends[:-1]], batch_ends))):
        raise ValueError("Each training update must contain at most one batch and cover the complete ordered dataset.")
    if loss not in LOSSES or optimizer not in OPTIMIZERS or schedule not in ("constant", "linear", "cosine"):
        raise ValueError("Use a supported loss, optimizer and learning-rate schedule.")
    classes = data.get("class_weights", [])
    if not isinstance(classes, list) or len(classes) > 65_536 or classes and loss != "cross_entropy":
        raise ValueError("Class weights are available for cross-entropy.")
    workers = data.get("worker_microbatches", {})
    if not isinstance(workers, dict) or len(workers) > 8 or any(
            not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,31}", name) for name in workers):
        raise ValueError("Per-worker microbatches need safe worker role names.")
    unit = data.get("work_unit", "examples")
    if unit not in ("examples", "images", "batches", "weighted work units"):
        raise ValueError("Choose examples, images, batches, or weighted work units.")
    reduction = data.get("reduction", "mean")
    if reduction not in ("mean", "sum"):
        raise ValueError("Choose a global mean or sum reduction.")
    mode = data.get("training_mode", "train")
    if mode not in ("train", "eval"):
        raise ValueError("Training mode must be train or eval.")
    return dict(batch=batch, batch_ends=batch_ends, rows_used=rows, steps=steps, loss=loss, optimizer=optimizer,
                lr_schedule=schedule, work_unit=unit, training_mode=mode, reduction=reduction,
                input_shape=dimensions(data["input_shape"], "input shape"),
                output_shape=dimensions(data["output_shape"], "output shape"),
                microbatch=bounded_int(data.get("microbatch", 1), "microbatch", 1, batch),
                worker_microbatches={key: bounded_int(value, "worker microbatch", 1, batch)
                                     for key, value in workers.items()},
                learning_rate=bounded_float(data.get("learning_rate", .001), "learning rate", 1e-12, 10),
                weight_decay=bounded_float(data.get("weight_decay", 0), "weight decay", 0, 10),
                momentum=bounded_float(data.get("momentum", 0), "momentum", 0, .99),
                gradient_clip=bounded_float(data.get("gradient_clip", 0), "gradient clipping", 0, 1e6),
                warmup_steps=bounded_int(data.get("warmup_steps", 0), "warmup steps", 0, steps),
                seed=bounded_int(data.get("seed", 315), "seed", 0, 2**32 - 1),
                ignore_index=bounded_int(data.get("ignore_index", -100), "ignored label", -2**31, 2**31 - 1),
                class_weights=[bounded_float(item, "class weight", 0, 1e6) for item in classes],
                evaluation_interval=bounded_int(data.get("evaluation_interval", 0), "evaluation interval", 0, steps),
                checkpoint_interval=bounded_int(data.get("checkpoint_interval", 0), "checkpoint interval", 0, steps))


def gradient_weight(rows, config):
    if config["loss"] != "cross_entropy":
        return sum(row["weight"] for row in rows)
    classes = config["class_weights"]
    return sum(row["weight"] * (classes[row["y"]] if classes else 1)
               for row in rows if row["y"] != config["ignore_index"])


def build_layer(spec):
    from collections import OrderedDict
    from torch import nn

    kind = spec["kind"]
    if kind == "sequential":
        return nn.Sequential(OrderedDict((name, build_layer(spec["layers"][name])) for name in spec["order"]))
    if kind == "linear":
        return nn.Linear(spec["input"], spec["output"], bias=spec["bias"])
    if kind == "conv2d":
        return nn.Conv2d(spec["input"], spec["output"], spec["kernel"], stride=spec["stride"],
                         padding=spec["padding"], bias=spec["bias"])
    if kind == "batch_norm1d":
        return nn.BatchNorm1d(spec["features"], eps=spec["epsilon"])
    if kind == "batch_norm2d":
        return nn.BatchNorm2d(spec["features"], eps=spec["epsilon"])
    if kind == "layer_norm":
        return nn.LayerNorm(spec["shape"], eps=spec["epsilon"])
    if kind == "dropout":
        return nn.Dropout(spec["probability"])
    if kind == "max_pool2d":
        return nn.MaxPool2d(spec["kernel"])
    if kind == "avg_pool2d":
        return nn.AvgPool2d(spec["kernel"])
    if kind == "adaptive_avg_pool2d":
        return nn.AdaptiveAvgPool2d(spec["output"])
    factories = {"relu": nn.ReLU, "gelu": nn.GELU, "sigmoid": nn.Sigmoid,
                 "tanh": nn.Tanh, "identity": nn.Identity, "flatten": nn.Flatten}
    return factories[kind]()

def describe_layer(layer):
    """Describe supported PyTorch layers without serializing executable objects."""
    from torch import nn

    def square(value):
        if isinstance(value, int):
            return value
        if len(set(value)) != 1:
            raise ValueError("Use square convolutions and pools in the trusted layer format.")
        return value[0]

    kind = type(layer)
    if kind is nn.Sequential:
        layers = {name: describe_layer(child) for name, child in layer.named_children()}
        if len(layers) != len(layer):
            raise ValueError("Use a custom approved factory for repeated module instances.")
        return dict(kind="sequential", layers=layers, order=list(layers))
    if kind is nn.Linear:
        return dict(kind="linear", input=layer.in_features, output=layer.out_features, bias=layer.bias is not None)
    if kind is nn.Conv2d:
        if layer.groups != 1 or square(layer.dilation) != 1 or layer.padding_mode != "zeros":
            raise ValueError("Grouped, dilated or nonzero-mode convolutions need an approved factory.")
        return dict(kind="conv2d", input=layer.in_channels, output=layer.out_channels,
                    kernel=square(layer.kernel_size), stride=square(layer.stride), padding=square(layer.padding),
                    bias=layer.bias is not None)
    if kind in (nn.MaxPool2d, nn.AvgPool2d):
        if (square(layer.stride) != square(layer.kernel_size) or square(layer.padding) != 0 or layer.ceil_mode
                or (kind is nn.MaxPool2d and (square(layer.dilation) != 1 or layer.return_indices))
                or (kind is nn.AvgPool2d and layer.divisor_override is not None)):
            raise ValueError("Nondefault pool padding or stride needs an approved factory.")
        return dict(kind="max_pool2d" if kind is nn.MaxPool2d else "avg_pool2d", kernel=square(layer.kernel_size))
    if kind is nn.AdaptiveAvgPool2d:
        return dict(kind="adaptive_avg_pool2d", output=square(layer.output_size))
    if kind in (nn.BatchNorm1d, nn.BatchNorm2d):
        if not layer.affine or not layer.track_running_stats:
            raise ValueError("Trusted BatchNorm requires affine parameters and frozen running statistics.")
        return dict(kind="batch_norm1d" if kind is nn.BatchNorm1d else "batch_norm2d",
                    features=layer.num_features, epsilon=layer.eps)
    if kind is nn.LayerNorm:
        if not layer.elementwise_affine or layer.bias is None:
            raise ValueError("Trusted LayerNorm requires scale and bias.")
        return dict(kind="layer_norm", shape=list(layer.normalized_shape), epsilon=layer.eps)
    if kind is nn.Dropout:
        if layer.inplace:
            raise ValueError("Use non-in-place dropout.")
        return dict(kind="dropout", probability=layer.p)
    if kind is nn.Flatten:
        if layer.start_dim != 1 or layer.end_dim != -1:
            raise ValueError("Trusted Flatten only flattens feature dimensions.")
        return dict(kind="flatten")
    choices = {nn.ReLU: "relu", nn.GELU: "gelu", nn.Sigmoid: "sigmoid", nn.Tanh: "tanh", nn.Identity: "identity"}
    if kind in choices:
        if (kind is nn.ReLU and layer.inplace) or (kind is nn.GELU and layer.approximate != "none"):
            raise ValueError("Use default activation settings or an approved factory.")
        return dict(kind=choices[kind])
    raise ValueError(f"Model layer {kind.__name__} needs an approved project factory.")
