"""An owner-approved factory and custom objective for oscillator regression."""
import math

import torch
from torch import nn


class Oscillator(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Linear(1, width)
        self.decoder = nn.Linear(width, 1)

    def forward(self, inputs):
        return self.decoder(torch.sin(self.encoder(inputs)))


def build_model(arguments):
    return Oscillator(arguments.get("width", 12))


def loss(outputs, labels, config):
    return (outputs - labels).square().reshape(len(labels), -1).mean(dim=1)


def evaluate(model, rows, config):
    points = torch.tensor([row["x"] for row in rows])
    expected = torch.tensor([row["y"] for row in rows])
    errors = model(points) - expected
    return {"mae": errors.abs().mean().item(), "rmse": math.sqrt(errors.square().mean().item())}
