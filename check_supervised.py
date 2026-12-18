"""Compare supervised receipts and restored state to a full-batch PyTorch loop."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from adaptive import AdaptiveAuthority
from installer import project_job
import pytorch_client
import session
import torch_recipe
from worker import result


def run(loss, optimizer_name, reduction="mean"):
    torch.manual_seed(37)
    model = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.ReLU(), nn.Linear(4, 2))
    model[0].bias.requires_grad_(False)
    model[1].running_mean.copy_(torch.tensor([.1, .2, -.1, 0.]))
    baseline = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.ReLU(), nn.Linear(4, 2))
    baseline.load_state_dict(model.state_dict())
    baseline[0].bias.requires_grad_(False)
    baseline[1].eval()
    classes = loss == "cross_entropy"
    labels = torch.tensor([0, 1, -100, 1, 0, 1, 0]) if classes else torch.rand(7, 2)
    data = TensorDataset(torch.randn(7, 3), labels, torch.tensor([1., .5, 2., 1., 1.5, 1., .75]))
    optimizers = {"sgd": torch.optim.SGD, "adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
    expected_opt = optimizers[optimizer_name]((value for value in baseline.parameters() if value.requires_grad),
                                               lr=.005, weight_decay=0, foreach=False)
    with TemporaryDirectory() as temporary:
        folder = Path(temporary)
        payload = pytorch_client.prepare(model, data, batch_size=3, loss_fn=loss, optimizer=optimizer_name,
                                        learning_rate=.005, shuffle=False, gradient_clip=.7,
                                        reduction=reduction, evaluation_interval=1, checkpoint_interval=1)
        name = project_job.stage(folder / "submissions", payload)
        staged = folder / "submissions" / name
        archive = folder / "archive"
        archive.write_bytes(b"in-process fixture")
        recipe = json.loads((staged / "recipe.json").read_bytes())
        job = folder / "job"
        settings = dict(torch_recipe.recipe(recipe), workload_contract=torch_recipe.CONTRACT,
                        global_batch=recipe["batch"], lr=recipe["learning_rate"], workers=["host", "guest"],
                        policy="equal", partial_batches=True, runtime_image="fixture", allow_input_bundle=True)
        session.create(job, staged, archive, "fixture", "fixture", "fp32", recipe["steps"],
                       optimizer_name=optimizer_name, options=settings, submitted=recipe)
        authority = AdaptiveAuthority(job)
        try:
            for step in range(recipe["steps"]):
                plan = authority._plan(step)
                assert [row["id"] for row in authority.input_bundle_rows("host", plan["plan_id"])] == plan["assignments"]["host"]
                for role in plan["assignments"]:
                    assignment = authority.assignment(role)
                    rows = [authority.byid[key] for key in assignment["examples"]]
                    replica = authority.profile.build(authority.config, staged / "model")
                    payload = result(replica, rows, assignment, 2, profile=authority.profile)
                    authority.submit(role, dict(payload, examples=assignment["examples"]))
                if step == 2:
                    assert set(plan["assignments"]) == {"host"} and len(plan["global_examples"]) == 1
                x, y, importance = [array[step * 3:step * 3 + 3] for array in data.tensors]
                expected_opt.zero_grad()
                logits = baseline(x)
                if classes:
                    losses = F.cross_entropy(logits, y, ignore_index=-100, reduction="none")
                    weight = importance[y != -100].sum()
                else:
                    operation = F.mse_loss if loss == "mse" else F.binary_cross_entropy_with_logits
                    values = operation(logits, y, reduction="none")
                    losses = values.sum(dim=1) if reduction == "sum" else values.mean(dim=1)
                    weight = importance.sum()
                objective = (losses * importance).sum()
                if reduction == "mean":
                    objective /= weight
                objective.backward()
                nn.utils.clip_grad_norm_([p for p in baseline.parameters() if p.requires_grad], .7)
                expected_opt.step()
                authority.db.close()
                authority = AdaptiveAuthority(job)
                assert authority.state["step"] == step + 1
                for name, parameter in baseline.named_parameters():
                    if parameter.requires_grad:
                        torch.testing.assert_close(authority.state["adapter"][name], parameter, atol=1e-6, rtol=1e-4)
            assert authority.db.execute("SELECT step FROM checkpoint_history ORDER BY step").fetchall() == [(1,), (2,), (3,)]
        finally:
            authority.db.close()
        project_job.export(job, staged)
        from safetensors.torch import load_file

        reload_model = torch_recipe.build_layer(torch_recipe.model_spec(torch_recipe.describe_layer(baseline)))
        reload_model.load_state_dict(load_file(job / "adapter/model.safetensors"))
        for name, value in reload_model.state_dict().items():
            torch.testing.assert_close(value, baseline.state_dict()[name], atol=1e-6, rtol=1e-4)
    print(loss, optimizer_name, reduction, "passed")


if __name__ == "__main__":
    run("cross_entropy", "sgd")
    run("mse", "adam")
    run("bce_with_logits", "adamw", "sum")
