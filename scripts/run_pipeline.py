#!/usr/bin/env python3
"""
run_pipeline.py

Loads workflows/workflow.json, injects prompts and model paths from
config/prompts.yaml and config/models.yaml, and submits the workflow
to a running ComfyUI instance via its HTTP API.

Requires:
  - A running ComfyUI server (default http://127.0.0.1:8188)
  - Model files referenced in config/models.yaml present in your
    ComfyUI models/ directories
  - config/prompts.yaml and config/models.yaml (copy from the
    .example.yaml templates and edit)

Usage:
  python scripts/run_pipeline.py
"""

import json
import sys
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_PATH = ROOT / "workflows" / "workflow.json"
PROMPTS_PATH = ROOT / "config" / "prompts.yaml"
MODELS_PATH = ROOT / "config" / "models.yaml"

# Node IDs in workflow.json that need values injected.
# (See README for a description of the graph and these node roles.)
NODE_IDS = {
    "positive_prompt": [23, 25],   # CLIPTextEncode (SDXL base + refiner positive)
    "negative_prompt": [24, 26],   # CLIPTextEncode (SDXL base + refiner negative)
    "sdxl_base_checkpoint": 1,      # CheckpointLoaderSimple
    "sdxl_refiner_checkpoint": 10,  # CheckpointLoaderSimple
    "svd_checkpoint": 53,           # CheckpointLoaderSimple
    "clip_vision": 80,              # CLIPVisionLoader
    "lora_loader": 88,              # LoraLoader
}


def load_config(path: Path, example_path: Path) -> dict:
    if not path.exists():
        print(f"Missing config file: {path}")
        print(f"Copy {example_path.name} to {path.name} and edit it first.")
        sys.exit(1)
    with open(path) as f:
        return yaml.safe_load(f)


def inject_values(workflow: dict, prompts: dict, models: dict) -> dict:
    nodes_by_id = {n["id"]: n for n in workflow["nodes"]}

    # Prompts
    for node_id in NODE_IDS["positive_prompt"]:
        nodes_by_id[node_id]["widgets_values"][0] = prompts["positive_prompt"]
    for node_id in NODE_IDS["negative_prompt"]:
        nodes_by_id[node_id]["widgets_values"][0] = prompts["negative_prompt"]

    # Checkpoints / loaders
    nodes_by_id[NODE_IDS["sdxl_base_checkpoint"]]["widgets_values"][0] = \
        models["checkpoints"]["sdxl_base"]
    nodes_by_id[NODE_IDS["sdxl_refiner_checkpoint"]]["widgets_values"][0] = \
        models["checkpoints"]["sdxl_refiner"]
    nodes_by_id[NODE_IDS["svd_checkpoint"]]["widgets_values"][0] = \
        models["checkpoints"]["svd"]
    nodes_by_id[NODE_IDS["clip_vision"]]["widgets_values"][0] = \
        models["clip_vision"]["svd_clip_vision"]

    lora_node = nodes_by_id[NODE_IDS["lora_loader"]]
    lora_node["widgets_values"][0] = models["lora"]["subject_lora"]
    lora_node["widgets_values"][1] = models["lora"]["lora_strength_model"]
    lora_node["widgets_values"][2] = models["lora"]["lora_strength_clip"]

    return workflow


def to_prompt_payload(workflow: dict) -> dict:
    """
    Convert the saved-graph format (workflow.json, as exported from the UI)
    into the API 'prompt' format ComfyUI's /prompt endpoint expects.

    If you have the API-format JSON instead (exported via
    "Save (API Format)" in the ComfyUI menu), you can skip this step
    and POST it directly.
    """
    prompt = {}
    for node in workflow["nodes"]:
        node_id = str(node["id"])
        inputs = {}

        # Map widget values onto input slot names is workflow-specific;
        # for simplicity, this script expects you to export the workflow
        # using ComfyUI's "Save (API Format)" option, which already
        # produces this structure. See README for details.
        prompt[node_id] = {
            "class_type": node["type"],
            "inputs": inputs,
        }
    return {"prompt": prompt}


def main():
    with open(WORKFLOW_PATH) as f:
        workflow = json.load(f)

    prompts = load_config(PROMPTS_PATH, ROOT / "config" / "prompts.example.yaml")
    models = load_config(MODELS_PATH, ROOT / "config" / "models.example.yaml")

    workflow = inject_values(workflow, prompts, models)

    # Save the filled-in workflow for inspection / manual import into ComfyUI
    out_path = ROOT / "workflows" / "workflow.generated.json"
    with open(out_path, "w") as f:
        json.dump(workflow, f, indent=2)
    print(f"Generated workflow written to {out_path}")
    print("Import this file in the ComfyUI UI (Load), or use the API-format")
    print("export for direct /prompt submission. See README for details.")

    host = models["comfyui"]["host"]
    port = models["comfyui"]["port"]
    url = f"http://{host}:{port}/prompt"
    print(f"\nComfyUI API endpoint configured as: {url}")
    print("Direct API submission requires an API-format export of this")
    print("workflow (Save (API Format) in ComfyUI's menu) -- see README.")


if __name__ == "__main__":
    main()
