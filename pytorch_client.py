"""Prepare declarative supervised training submissions without serializing Python objects."""
import base64
import hashlib
import random
from pathlib import Path

import torch_recipe


def prepare(model, train_dataset, *, loss_fn="cross_entropy", optimizer="adamw", validation_dataset=None,
            epochs=1, batch_size=32, seed=315, shuffle=True, project_file=None, factory_arguments=None, **options):
    import torch
    from torch import nn
    from safetensors.torch import save

    epochs = torch_recipe.bounded_int(epochs, "epochs", 1, torch_recipe.MAX_ROWS)
    batch = torch_recipe.bounded_int(batch_size, "global batch", 1, torch_recipe.MAX_ROWS)
    seed = torch_recipe.bounded_int(seed, "seed", 0, 2**32 - 1)
    size = len(train_dataset)
    torch_recipe.bounded_int(size * epochs, "scheduled examples", 1, torch_recipe.MAX_ROWS)
    recipe = dict(options, batch=batch, seed=seed)
    losses = {nn.CrossEntropyLoss: "cross_entropy", nn.MSELoss: "mse", nn.BCEWithLogitsLoss: "bce_with_logits"}
    if isinstance(loss_fn, str):
        recipe["loss"] = loss_fn
    elif type(loss_fn) in losses:
        recipe.update(loss=losses[type(loss_fn)], reduction=loss_fn.reduction)
        if isinstance(loss_fn, nn.CrossEntropyLoss):
            if loss_fn.label_smoothing:
                raise ValueError("Label smoothing needs an approved custom loss.")
            recipe["ignore_index"] = loss_fn.ignore_index
            if loss_fn.weight is not None:
                recipe["class_weights"] = loss_fn.weight.detach().cpu().tolist()
        elif isinstance(loss_fn, nn.BCEWithLogitsLoss) and (loss_fn.weight is not None or loss_fn.pos_weight is not None):
            raise ValueError("Use example weights or a custom project for elementwise BCE weighting.")
    else:
        raise ValueError("Choose a supported loss or the approved project's loss hook.")

    optimizers = {torch.optim.SGD: "sgd", torch.optim.Adam: "adam", torch.optim.AdamW: "adamw"}
    if isinstance(optimizer, str):
        recipe["optimizer"] = optimizer
    elif type(optimizer) in optimizers and not optimizer.state and len(optimizer.param_groups) == 1:
        group = optimizer.param_groups[0]
        if (group.get("maximize") or group.get("amsgrad") or group.get("nesterov")
                or group.get("dampening", 0) or group.get("betas", (.9, .999)) != (.9, .999)
                or group.get("eps", 1e-8) != 1e-8):
            raise ValueError("The selected optimizer options need an approved workload extension.")
        recipe.update(optimizer=optimizers[type(optimizer)], learning_rate=group["lr"],
                      weight_decay=group["weight_decay"], momentum=group.get("momentum", 0))
    else:
        raise ValueError("Use a fresh supported optimizer with one parameter group, or an optimizer name.")

    code = None
    if project_file is not None:
        if not isinstance(model, nn.Module):
            raise ValueError("Pass the local model instance built by the project's approved model factory.")
        code = Path(project_file).read_bytes()
        if not 0 < len(code) <= 256 * 1024:
            raise ValueError("The approved project is a single Python source file up to 256 KiB.")
        description = dict(kind="project", package=hashlib.sha256(code).hexdigest())
    elif isinstance(model, dict):
        description = torch_recipe.model_spec(model)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = torch_recipe.build_layer(description)
    elif isinstance(model, nn.Module):
        description = torch_recipe.model_spec(torch_recipe.describe_layer(model))
    else:
        raise ValueError("Pass a supported PyTorch module or a trusted model description.")

    classification = recipe["loss"] == "cross_entropy"

    def convert(example):
        if isinstance(example, dict):
            value, target = example["x"], example["y"]
            weight, work = example.get("weight", 1), example.get("work", 1)
        else:
            value, target = example[:2]
            weight = example[2] if len(example) >= 3 else 1
            work = example[3] if len(example) >= 4 else 1
        value = torch.as_tensor(value).detach()
        target = torch.as_tensor(target).detach()
        if value.is_complex() or target.is_complex():
            raise ValueError("Supervised tensors must be real-valued.")
        value = value.float()
        if value.ndim == 0:
            value = value.reshape(1)
        if classification and (target.numel() != 1 or target.is_floating_point() or target.is_complex()):
            raise ValueError("Cross-entropy targets must be integer class IDs.")
        row = {"x": value.cpu().flatten().tolist(),
               "y": int(target.item()) if classification else target.cpu().float().flatten().tolist(),
               "weight": float(weight), "work": float(work)}
        return row, value

    first, sample = convert(train_dataset[0])
    input_shape = list(sample.shape)
    output_shape = options.get("output_shape")
    if output_shape is None:
        mode_before = {module: module.training for module in model.modules()}
        model.eval()
        try:
            with torch.no_grad():
                parameter = next(model.parameters())
                output = model(sample.unsqueeze(0).to(parameter.device))
        finally:
            for module, mode in mode_before.items():
                module.training = mode
        if not isinstance(output, torch.Tensor) or not output.ndim or output.shape[0] != 1:
            raise ValueError("Declare output_shape for a custom forward that returns a nonstandard value.")
        output_shape = list(output.shape[1:]) or [1]
    recipe.update(input_shape=input_shape, output_shape=output_shape)
    def convert_checked(example):
        row, value = convert(example)
        if list(value.shape) != input_shape:
            raise ValueError("All examples must share the declared input tensor shape.")
        return row

    training = [first] + [convert_checked(train_dataset[index]) for index in range(1, size)]
    validation = []
    if validation_dataset is not None:
        torch_recipe.bounded_int(len(validation_dataset), "validation examples", 1, 256)
        validation = [convert_checked(validation_dataset[index]) for index in range(len(validation_dataset))]

    randomizer = random.Random(seed)
    ordered, batch_ends = [], []
    for _ in range(epochs):
        epoch = training[:]
        if shuffle:
            randomizer.shuffle(epoch)
        for start in range(0, size, batch):
            ordered.extend(epoch[start:start + batch])
            batch_ends.append(len(ordered))
    recipe.update(rows_used=len(ordered), steps=len(batch_ends), batch_ends=batch_ends)
    normalized = torch_recipe.recipe(recipe)
    parameters = dict(model.named_parameters())
    if isinstance(optimizer, torch.optim.Optimizer):
        expected = {id(value) for value in parameters.values() if value.requires_grad}
        if {id(value) for value in optimizer.param_groups[0]["params"]} != expected:
            raise ValueError("The optimizer parameter group must match the model's trainable parameters.")
    trainable = {name: value.detach().cpu().contiguous().clone() for name, value in parameters.items()
                 if value.requires_grad}
    if not trainable or any(value.dtype != torch.float32 for value in trainable.values()):
        raise ValueError("Choose a model with FP32 trainable parameters.")
    aliases = {name for name, value in model.named_parameters(remove_duplicate=False) if value.requires_grad}
    fixed = {name: value.detach().cpu().contiguous().clone() for name, value in model.state_dict().items()
             if name not in aliases}
    payload = dict(normalized, workload_contract=torch_recipe.CONTRACT, rows=ordered, validation=validation,
                   description=dict(model=description, arguments=factory_arguments or {},
                                    frozen=[name for name, value in parameters.items() if not value.requires_grad]),
                   initial=base64.b64encode(save(trainable)).decode(),
                   fixed=base64.b64encode(save(fixed)).decode())
    if code is not None:
        payload["project"] = base64.b64encode(code).decode()
    return payload
