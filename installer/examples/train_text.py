"""Submit the bundled text example through the installed SE-315 app."""
from argparse import ArgumentParser
from pathlib import Path

import gpu_pool


def main():
    parser = ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).with_name("sample.jsonl"))
    args = parser.parse_args()
    job = gpu_pool.fit_text(args.dataset, model="HuggingFaceTB/SmolLM2-135M", model_path=args.model_dir,
                            steps=1, batch=8, sequence_length=64, validation_rows=2)
    result = job.wait()
    print("Adapter:", result["adapter_path"])
    print("Held-out loss:", result["evaluation"]["loss"])


if __name__ == "__main__":
    main()
