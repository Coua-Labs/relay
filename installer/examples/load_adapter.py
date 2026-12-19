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
    record = directory / "relay_result.json"
    if not record.is_file():
        record = directory / "se315_result.json"
    data = json.loads(record.read_bytes())
    source = os.environ.get("RELAY_BASE_MODEL", data["source"]["model"])
    options = ({"revision": data["source"]["model_revision"]} if source == data["source"]["model"]
               else {"local_files_only": True})
    torch.set_num_threads(2)
    model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=torch.float32, attn_implementation="eager", **options)
    model = PeftModel.from_pretrained(model, str(directory)).eval()
    recorded = data["evaluation"]
    rows = recorded.get("examples") or [recorded["example"]]
    loss_sum = count = 0
    with torch.no_grad():
        for row in rows:
            tokens = torch.tensor([row["tokens"]])
            valid = sum(label != -100 for label in row["labels"][1:])
            loss_sum += model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                              labels=torch.tensor([row["labels"]])).loss * valid
            count += valid
    loss = loss_sum / count
    torch.testing.assert_close(loss, torch.tensor(recorded["loss"]), rtol=1e-4, atol=1e-5)
    return model, float(loss)


if __name__ == "__main__":
    _, loss = load_and_check(sys.argv[1])
    print(json.dumps({"verified": True, "loss": loss}))
