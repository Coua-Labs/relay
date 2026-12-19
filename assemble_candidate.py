"""Collect an already built local SE-315 candidate and hash its deliverables."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
DOCS = (
    "QUICKSTART.md", "ARCHITECTURE.md", "COMPATIBILITY.md", "GENERIC_CAUSAL.md",
    "PYTORCH_WORKLOAD.md", "WORKLOAD_EXAMPLES.md", "RELEASE_NOTES.md",
    "INTEGRATED_VERIFICATION.md", "PERFORMANCE.md", "OPERATIONS.md", "DEMO_RUNBOOK.md",
    "GENERALIZATION_PROGRESS.md", "TWO_VM_GPU_TEST.md", "FULLSPEED_WAN_RESULTS.md",
    "installer/NOTEBOOK.md", "verify_physical.py", "verify_baseline_release.py",
    "audit_elastic.py", "PHYSICAL_VALIDATION.md", "WORKLOAD_CONTRACT.md",
    "FINAL_INDEPENDENT_GPU_VALIDATION.md", "CLI_QUICKSTART.md",
    "submission/SE315-Report.md", "vm_test/compare-jobs.py", "vm_test/guest-preload.py",
    "vm_test/guest-worker.sh", "vm_test/guest-cuda-probe.py",
)
EXAMPLES = (
    "sample.jsonl", "train.ipynb", "train.py", "train_text.ipynb", "train_text.py",
    "train_workloads.py", "integrate_project.ipynb", "oscillator_workload.py",
    "load_adapter.py", "load_torch.py", "tabular_example.json",
)
FASHION = (
    "train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz",
)
SCREENSHOTS = (
    "dashboard-in-progress.png", "dashboard-complete.png",
    "historical-shared-gpu-vm-elastic-active.png",
    "historical-shared-gpu-vm-membership-history.png",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assemble(args):
    release = json.loads((args.payload / "release.json").read_bytes())
    version = release["version"]
    output = args.output
    for file in ("SE315-Setup.exe", "SE315-Ubuntu-x64.run", f"gpu_pool-{version}-py3-none-any.whl"):
        if not (output / file).is_file():
            raise ValueError(f"Missing built candidate artifact {file}.")
    if digest(output / "SE315-Setup.exe") != digest(args.payload / "SE315-Setup.exe"):
        raise ValueError("The installed Windows payload belongs to another build.")

    def copy(source, relative):
        dest = output / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)

    base = args.frozen / "runtime/adaptive-worker-final.tar.gz"
    evidence = json.loads((ROOT / "evidence/adaptive/image.json").read_bytes())
    if digest(base) != evidence["archive_sha256"]:
        raise ValueError("The frozen runtime archive differs from the pinned release.")
    for file in ("worker-release.tar", "worker-release.json", "release.json"):
        copy(args.payload / file, "runtime/" + file)
    runtime = output / "runtime/adaptive-worker-final.tar.gz"
    if runtime.exists():
        runtime.unlink()
    # Always create an independent copy (never hardlink) and rehash independently.
    shutil.copy2(base, runtime)
    if digest(runtime) != evidence["archive_sha256"]:
        runtime.unlink(missing_ok=True)
        raise ValueError("Archive integrity failure: independently copied runtime archive drifted from pinned SHA-256.")

    for name in DOCS:
        copy(ROOT / name, name)
    for name in EXAMPLES:
        relative = "installer/examples/" + name
        copy(ROOT / relative, relative)
    for name in FASHION:
        copy(args.example_data / "fashion" / name, "example-data/fashion/" + name)
    copy(args.example_data / "diabetes.csv", "example-data/diabetes.csv")
    for source in (ROOT / "verification").glob("*.json"):
        copy(source, source.relative_to(ROOT))
    for folder in ("evidence/local-vm", "evidence/adaptive/fullspeed", "submission/evidence"):
        for source in (ROOT / folder).iterdir():
            if source.is_file() and source.suffix in (".json", ".jsonl", ".log"):
                copy(source, source.relative_to(ROOT))
    final_ev = ROOT / "evidence/final-independent-gpu"
    if final_ev.is_dir():
        for source in sorted(final_ev.rglob("*")):
            if source.is_file():
                copy(source, source.relative_to(ROOT))
    for file in SCREENSHOTS:
        copy(args.frozen / "demo-evidence" / file, "demo-evidence/" + file)
    for file in ("model.safetensors", "spec.json", "se315_result.json"):
        copy(args.vision_artifact / file, "demo-evidence/vision-artifact/" + file)
    shutil.copy2(output / "INTEGRATED_VERIFICATION.md", output / "FINAL_VERIFICATION.md")
    (output / "README.md").write_text(
        f"# SE-315 {version}\n\n"
        "Start with the [quickstart](QUICKSTART.md), [release notes](RELEASE_NOTES.md) "
        "or [demonstration](DEMO_RUNBOOK.md). See the [verification matrix](FINAL_VERIFICATION.md), "
        "[performance report](PERFORMANCE.md) and [operator guide](OPERATIONS.md).\n",
        encoding="utf-8",
    )
    ref = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    (output / "SOURCE.txt").write_text(ref + "\n", encoding="ascii")
    files = sorted(path for path in output.rglob("*") if path.is_file() and path.name != "SHA256SUMS.txt")
    sums = [f"{digest(path)}  {path.relative_to(output).as_posix()}" for path in files]
    (output / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="ascii")
    print(f"Hashed {len(files)} release artifacts in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("output", "payload", "frozen", "example-data", "vision-artifact"):
        parser.add_argument("--" + option, required=True, type=lambda value: Path(value).resolve())
    assemble(parser.parse_args())
