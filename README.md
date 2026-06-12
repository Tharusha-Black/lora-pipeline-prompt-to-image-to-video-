# SDXL + LoRA + SVD Image-to-Video Pipeline

A portable ComfyUI workflow and Kohya_ss LoRA training configuration for
generating an image with a trained LoRA (SDXL base -> refiner) and then
animating that image into a short video using Stable Video Diffusion (SVD).

This repo contains **pipeline structure only** — no model weights, no
trained LoRAs, and no generated outputs. You bring your own models and
your own prompts.

## What's included

```
.
├── workflows/
│   └── workflow.json          # ComfyUI graph (prompts/models as placeholders)
├── training/
│   └── kohya_config.template.json  # Kohya_ss LoRA training config (paths as placeholders)
├── config/
│   ├── prompts.example.yaml    # copy -> prompts.yaml (your prompts, gitignored)
│   ├── models.example.yaml     # copy -> models.yaml (your model filenames/paths, gitignored)
│   └── training_paths.example.yaml  # copy -> training_paths.yaml (your dataset paths, gitignored)
├── scripts/
│   ├── run_pipeline.py         # injects prompts/models into workflow.json
│   └── run_training.py         # injects paths into the Kohya training config
└── requirements.txt
```

## Pipeline overview

**Image generation (SDXL base + refiner + LoRA):**
1. `CheckpointLoaderSimple` loads the SDXL base checkpoint
2. `LoraLoader` applies your trained subject LoRA on top of the base model/CLIP
3. `CLIPTextEncode` (positive/negative) — prompts encoded with the LoRA-modified CLIP
4. `KSampler` (base pass) generates the initial latent
5. SDXL refiner checkpoint + a second `KSampler` (low denoise) refines the image
6. `VAEDecode` -> `SaveImage` outputs the final image

**Image-to-video (SVD):**
7. The refined image feeds into `SVD_img2vid_Conditioning` along with a
   CLIP vision embedding (`CLIPVisionLoader`)
8. `ModelSamplingContinuousEDM` (v_prediction) wraps the SVD model for correct sampling
9. A third `KSampler` denoises the SVD latent batch
10. `VAEDecode` -> `VHS_VideoCombine` outputs an MP4

## Requirements

- A running [ComfyUI](https://github.com/comfyanonymous/ComfyUI) instance
  with [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) installed
- The following model files placed in your ComfyUI `models/` directories:
  - `models/checkpoints/sd_xl_base_1.0.safetensors`
  - `models/checkpoints/sd_xl_refiner_1.0.safetensors`
  - `models/checkpoints/SVD/svd_xt.safetensors`
  - `models/clip_vision/clip_vision_h.safetensors` (CLIP ViT-H/14, **not** clip_vision_g — SVD requires the ViT-H variant)
  - `models/loras/<your_trained_lora>.safetensors` (see Training section)
- Python 3.10+ and `pip install -r requirements.txt`

## Usage

### 1. Generate an image + video with the workflow

```bash
cp config/prompts.example.yaml config/prompts.yaml
cp config/models.example.yaml config/models.yaml
# edit both files with your prompts and model filenames

python scripts/run_pipeline.py
```

This produces `workflows/workflow.generated.json` with your prompts and
model references filled in. Load it into the ComfyUI UI via "Load" (or
use ComfyUI's "Save (API Format)" export for direct API submission — see
note in `scripts/run_pipeline.py`).

### 2. Train your own subject LoRA

```bash
cp config/training_paths.example.yaml config/training_paths.yaml
# edit with your dataset/output paths

python scripts/run_training.py
```

This produces `training/kohya_config.generated.json`. Load it in the
[Kohya_ss GUI](https://github.com/bmaltais/kohya_ss) or pass it to the
training script directly.

Training config notes:
- Base model: SDXL 1.0
- Network: standard LoRA, dim=128, alpha=64
- 6 epochs, AdamW8bit, lr=3e-5, batch size 1
- Bucketing enabled (256–2048 px, 64px steps)

## Notes

- **SVD CLIP vision model**: must be the ViT-H/14 variant
  (`clip_vision_h.safetensors`), not the bigG variant used by SDXL —
  using the wrong one causes a tensor shape mismatch in `KSampler`.
- **ModelSamplingContinuousEDM**: required for SVD checkpoints; set to
  `v_prediction` mode. Without it, sampling will fail or produce garbage.
- **VHS_VideoCombine input**: must receive `IMAGE` type from `VAEDecode`,
  not `LATENT`.
- Recommended SVD `KSampler` cfg: ~2.5 (high cfg values like 8 tend to
  overexpose frames).

## License

Add your preferred license here.
