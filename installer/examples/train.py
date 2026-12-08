"""A bounded example. Replace the dataset and keep the validated recipe."""
import json
import os

import gpu_pool
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, default_data_collator


def example_trainer():
    source = os.environ.get("SE315_BASE_MODEL", gpu_pool.MODEL)
    model_options = {"revision": gpu_pool.REVISION} if source == gpu_pool.MODEL else {"local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(source, **model_options)
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32, attn_implementation="eager",
                                                **model_options)
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8, lora_dropout=0,
                                            target_modules=["q_proj", "v_proj"], bias="none"))
    # Fixed and deliberately non-default adapter weights make the first update reproducible.
    with torch.no_grad():
        for name, value in model.named_parameters():
            if value.requires_grad:
                value.fill_(.001 if ".lora_A." in name else -.002)
    count = int(os.environ.get("SE315_EXAMPLE_UPDATES", "2"))
    subject = os.environ.get("SE315_EXAMPLE_SUBJECT", "copper weather balloon")
    dataset = []
    for i in range(8 * count):
        words = f"Observation {i}: a {subject} carried {3 * i + 7} numbered tags."
        ids = tokenizer(words, add_special_tokens=False)["input_ids"]
        dataset.append({"input_ids": ids, "labels": [-100] * (1 + i % 3) + ids[1 + i % 3:]})
    args = TrainingArguments(output_dir="./reference-output", use_cpu=True, max_steps=count,
                             per_device_train_batch_size=1, gradient_accumulation_steps=8,
                             optim="adamw_torch", learning_rate=0.0002, lr_scheduler_type="constant",
                             weight_decay=0, max_grad_norm=0, warmup_steps=0, fp16=False, bf16=False,
                             eval_strategy="no", save_strategy="no", report_to="none",
                             train_sampling_strategy="sequential")
    return Trainer(model=model, args=args, train_dataset=dataset, data_collator=default_data_collator)


if __name__ == "__main__":
    trainer = example_trainer()
    job = gpu_pool.fit(trainer)
    print("Submitted", job.id, flush=True)
    result = job.wait()
    print(json.dumps({key: result[key] for key in ("job_id", "source", "receipts", "checkpoint", "adapter_path")},
                     indent=2), flush=True)
    with open("example-result.json", "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
