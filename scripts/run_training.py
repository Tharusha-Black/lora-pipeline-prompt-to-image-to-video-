#!/usr/bin/env python3
"""
run_training.py

Fills in training/kohya_config.template.json with local paths from
config/training_paths.yaml and writes a ready-to-use Kohya_ss config.

Usage:
  python scripts/run_training.py
  # then load training/kohya_config.generated.json in the Kohya_ss GUI,
  # or pass it to kohya's training script directly.
"""

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = ROOT / "training" / "kohya_config.template.json"
PATHS_CONFIG = ROOT / "config" / "training_paths.yaml"
EXAMPLE_PATHS_CONFIG = ROOT / "config" / "training_paths.example.yaml"
OUTPUT_PATH = ROOT / "training" / "kohya_config.generated.json"


def main():
    if not PATHS_CONFIG.exists():
        print(f"Missing config file: {PATHS_CONFIG}")
        print(f"Copy {EXAMPLE_PATHS_CONFIG.name} to {PATHS_CONFIG.name} and edit it first.")
        sys.exit(1)

    with open(PATHS_CONFIG) as f:
        paths = yaml.safe_load(f)

    with open(TEMPLATE_PATH) as f:
        cfg = json.load(f)

    cfg["pretrained_model_name_or_path"] = paths["sdxl_base_checkpoint_path"]
    cfg["train_data_dir"] = paths["train_data_dir"]
    cfg["output_dir"] = paths["output_dir"]
    cfg["output_name"] = paths.get("output_name", cfg.get("output_name", "lora_output"))

    with open(OUTPUT_PATH, "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"Generated training config written to {OUTPUT_PATH}")
    print("Load this in the Kohya_ss GUI, or pass it to the training script.")


if __name__ == "__main__":
    main()
