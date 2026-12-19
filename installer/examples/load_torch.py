"""Reload a supervised artifact in a fresh Python process and run inference."""
from argparse import ArgumentParser
import json
from pathlib import Path

import gpu_pool
import torch


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--input", type=Path, help="JSON containing a batch of model-ready input tensors")
    parser.add_argument("--oscillator", action="store_true", help="Use the bundled reviewed oscillator factory")
    args = parser.parse_args()
    factory = None
    if args.oscillator:
        from oscillator_workload import build_model
        factory = build_model
    model = gpu_pool.load_torch_model(args.artifact, factory=factory)
    result = json.loads((args.artifact / "se315_result.json").read_bytes())
    if args.input:
        inputs = torch.tensor(json.loads(args.input.read_bytes()), dtype=torch.float32)
    else:
        inputs = torch.zeros((1, *result["recipe"]["input_shape"]))
    with torch.inference_mode():
        outputs = model(inputs)
    print(json.dumps({"prediction": outputs.tolist(), "recorded_evaluation": result["evaluation"]}))


if __name__ == "__main__":
    main()
