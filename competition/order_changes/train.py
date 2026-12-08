"""Prepare the generated train and development splits and train a Halo adapter."""

import argparse
import subprocess
import sys
from pathlib import Path

import yaml
from datasets import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for this run.")
    parser.add_argument("--halo-root", type=Path, help="Halo checkout, if this script is mounted separately.")
    parser.add_argument("--smoke", action="store_true", help="Train two steps and save an adapter for reload.")
    args = parser.parse_args()

    halo_root = args.halo_root.resolve() if args.halo_root else Path(__file__).resolve().parents[2]
    trainer = halo_root / "scripts/training/sft.py"
    if not trainer.is_file():
        parser.error(f"--halo-root must contain scripts/training/sft.py: {halo_root}")
    output_dir = args.output_dir.resolve()
    if output_dir.is_relative_to(halo_root):
        parser.error("--output-dir must be outside the Halo checkout")

    files = {"train": args.data_dir.resolve() / "train.jsonl", "validation": args.data_dir.resolve() / "dev.jsonl"}
    for file in files.values():
        if not file.is_file():
            parser.error(f"Missing {file}; generate the JSONL splits with data.py")

    output_dir.mkdir(parents=True, exist_ok=False)
    dataset_path = output_dir / "dataset"
    dataset = load_dataset("json", data_files={split: str(path) for split, path in files.items()})
    dataset.save_to_disk(str(dataset_path))

    config = yaml.safe_load(Path(__file__).with_name("sft.yaml").read_text(encoding="utf-8"))
    config["dataset"] = str(dataset_path)
    config["output_dir"] = str(output_dir / "checkpoints")
    if args.smoke:
        config.update(max_steps=2, warmup_steps=0, save_strategy="steps", save_steps=2)
    config_path = output_dir / "train.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    subprocess.run([sys.executable, "-m", "scripts.training.sft", str(config_path)], cwd=halo_root, check=True)
    adapters = sorted((output_dir / "checkpoints").glob("checkpoint-*/adapter_config.json"))
    if len(adapters) != 1:
        raise RuntimeError(f"Expected one retained LoRA checkpoint in {output_dir}, found {len(adapters)}")
    adapter = adapters[0].parent
    (output_dir / "adapter_path.txt").write_text(str(adapter.relative_to(output_dir)) + "\n", encoding="utf-8")
    sys.stdout.write(f"Adapter saved to {adapter}\n")


if __name__ == "__main__":
    main()
