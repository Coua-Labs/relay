"""Run in a fresh Python process to load the exported adapter and verify its loss."""
import json
import os
from pathlib import Path
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM


def load_and_check(directory):
    directory = Path(directory)
    data = json.loads((directory / "se315_result.json").read_bytes())
    source = os.environ.get("SE315_BASE_MODEL", data["source"]["model"])
    options = ({"revision": data["source"]["model_revision"]} if source == data["source"]["model"]
               else {"local_files_only": True})
    torch.set_num_threads(2)
    model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=torch.float32, attn_implementation="eager", **options)
    model = PeftModel.from_pretrained(model, str(directory)).eval()
    recorded = data["evaluation"]
    row = recorded["example"]
    tokens = torch.tensor([row["tokens"]])
    with torch.no_grad():
        loss = model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                     labels=torch.tensor([row["labels"]])).loss
    torch.testing.assert_close(loss, torch.tensor(recorded["loss"]), rtol=1e-4, atol=1e-5)
    return model, float(loss)


if __name__ == "__main__":
    _, loss = load_and_check(sys.argv[1])
    print(json.dumps({"verified": True, "loss": loss}))
