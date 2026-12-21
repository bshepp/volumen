"""Upload nnU-Net model to Hugging Face Hub with model card."""
import os
from pathlib import Path
from huggingface_hub import HfApi, upload_file, upload_folder

REPO_ID = "bshepp/vesuvius-nnunet-model"
BASE_DIR = Path(r"f:\kaggle\vesuvius_challenge\outputs_aws\nnunet")

MODEL_CARD = """---
license: cc-by-nc-4.0
tags:
  - nnunet
  - 3d-segmentation
  - medical-imaging
  - micro-ct
  - surface-detection
  - vesuvius-challenge
  - pytorch
datasets:
  - vesuvius-challenge-surface-detection
pipeline_tag: image-segmentation
library_name: nnunetv2
---

# Vesuvius Challenge — nnU-Net Surface Detection Model

A 3D segmentation model for detecting papyrus sheet surfaces in micro-CT scans of the Herculaneum scrolls, trained for the [Vesuvius Challenge Surface Detection](https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection) competition on Kaggle.

## Model Description

This model uses [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet), the self-configuring deep learning framework for biomedical image segmentation. nnU-Net automatically determines the optimal network architecture, preprocessing, and training strategy from the dataset properties.

The model segments 3D micro-CT volumes into three classes:
- **Background** (0) — empty space / non-papyrus
- **Surface** (1) — the outer surface of the papyrus sheet
- **Interior** (2) — the interior of the papyrus sheet

### Architecture

| Component | Value |
|-----------|-------|
| **Network** | PlainConvUNet (3D) |
| **Stages** | 6 |
| **Features per stage** | [32, 64, 128, 256, 320, 320] |
| **Conv op** | Conv3d (3×3×3 kernels) |
| **Normalization** | InstanceNorm3d |
| **Activation** | LeakyReLU (inplace) |
| **Deep supervision** | Yes |
| **Patch size** | 128 × 128 × 128 |
| **Batch size** | 2 |
| **Parameters** | ~31M |

### Training Details

| Detail | Value |
|--------|-------|
| **Dataset** | Dataset011_Vesuvius (786 training volumes) |
| **Epochs** | 200 |
| **Iterations/epoch** | 250 (train), 50 (val) |
| **Optimizer** | SGD (lr=0.01, momentum=0.99, nesterov=True, weight_decay=3e-5) |
| **LR schedule** | PolyLR (200 epochs) |
| **Loss** | Dice + Cross-Entropy with Deep Supervision |
| **Normalization** | CT Normalization (dataset-level statistics) |
| **Foreground oversampling** | 33% |
| **Mixed precision** | Yes (AMP with GradScaler) |
| **torch.compile** | Yes |
| **Hardware** | NVIDIA A10G (AWS g5.xlarge) |
| **Training time** | ~11.5 hours |
| **Framework** | nnU-Net v2, PyTorch 2.10.0+cu128, CUDNN 9.1 |

### Training Metrics

| Metric | Value |
|--------|-------|
| **Best EMA pseudo Dice** | 0.4676 (epoch 194) |
| **Best val loss** | 0.3518 (epoch 187) |
| **Final train loss** | 0.4127 |
| **Final val loss** | 0.4274 |

### Kaggle Leaderboard

| Submission | Post-Processing | Public LB | Private LB |
|------------|----------------|-----------|------------|
| V2 pipeline (best) | 1st-place post-proc | 0.433 | 0.449 |

> **Note:** The Kaggle submission used our V2 pipeline model (custom UNet3D), not this nnU-Net model directly. This nnU-Net model is intended for future ensemble submissions and as a standalone alternative.

## Dataset

The [Vesuvius Challenge Surface Detection](https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection) dataset consists of 3D micro-CT scans of carbonized papyrus scrolls from Herculaneum, buried by the eruption of Mount Vesuvius in 79 AD.

- **704 training + 82 validation** volumes (786 total)
- **Volume shape:** 320 × 314 × 314 voxels
- **Voxel spacing:** 7.91 μm isotropic
- **File format:** 3D TIFF
- **Intensity range:** 0–255 (CT values)
- **Validation split:** Scroll ID `26002`

### Intensity Statistics (foreground)

| Stat | Value |
|------|-------|
| Mean | 87.5 |
| Median | 81.0 |
| Std | 47.7 |
| Min/Max | 0 / 255 |
| 0.5th/99.5th percentile | 0 / 212 |

## How to Use

### Prerequisites

```bash
pip install nnunetv2 torch
```

### Inference with nnU-Net

```python
from huggingface_hub import snapshot_download

# Download model
model_dir = snapshot_download("bshepp/vesuvius-nnunet-model")

# Set nnU-Net environment variables
import os
os.environ["nnUNet_results"] = model_dir

# Run prediction using nnU-Net CLI
# nnUNetv2_predict -i INPUT_FOLDER -o OUTPUT_FOLDER -d 011 -c 3d_fullres -tr nnUNetTrainer_200epochs -f all
```

### Loading checkpoint directly

```python
import torch

checkpoint = torch.load("checkpoint_best.pth", map_location="cpu")
# checkpoint contains: network_weights, optimizer_state, epoch, etc.
```

## Files

| File | Description | Size |
|------|-------------|------|
| `fold_all/checkpoint_best.pth` | Best model weights (EMA pseudo Dice) | 238 MB |
| `fold_all/checkpoint_final.pth` | Final epoch (200) weights | 238 MB |
| `plans.json` | nnU-Net experiment plan (architecture, preprocessing) | 20 KB |
| `dataset.json` | Dataset configuration (channels, labels) | <1 KB |
| `dataset_fingerprint.json` | Dataset statistics | 110 KB |
| `fold_all/training_log_*.txt` | Full training log (200 epochs) | 80 KB |
| `fold_all/progress.png` | Training curves plot | 880 KB |
| `fold_all/debug.json` | Debug/config snapshot | — |

## Post-Processing

For best results, apply the 1st-place post-processing pipeline after inference:

1. **Binary closing** with spherical footprint (radius 2)
2. **Height-map patching** with bilinear interpolation
3. **LUT-based 1-voxel hole plugging** (6-connectivity)
4. **Global `binary_fill_holes`**

See [1st place writeup](https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/1st-place-solution-for-the-vesuvius-challenge-su) for details.

## Citation

If you use this model, please cite nnU-Net:

```bibtex
@article{isensee2021nnu,
  title={nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation},
  author={Isensee, Fabian and Jaeger, Paul F and Kohl, Simon AA and Petersen, Jens and Maier-Hein, Klaus H},
  journal={Nature methods},
  volume={18},
  number={2},
  pages={203--211},
  year={2021},
  publisher={Nature Publishing Group}
}
```

## License

[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), matching the licence of the Vesuvius Challenge
Surface Detection competition data the weights were trained on.

## Author

Brian Sheppard ([@bshepp](https://huggingface.co/bshepp))
"""


def main():
    api = HfApi()

    print(f"Uploading to {REPO_ID}...")

    readme_path = BASE_DIR / "README.md"
    readme_path.write_text(MODEL_CARD, encoding="utf-8")
    print("Created model card README.md")

    files_to_upload = [
        ("README.md", "README.md"),
        ("plans.json", "plans.json"),
        ("dataset.json", "dataset.json"),
        ("dataset_fingerprint.json", "dataset_fingerprint.json"),
    ]

    for local_name, remote_name in files_to_upload:
        local_path = BASE_DIR / local_name
        if local_path.exists():
            print(f"Uploading {remote_name} ({local_path.stat().st_size / 1024:.1f} KB)...")
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=remote_name,
                repo_id=REPO_ID,
                repo_type="model",
            )
        else:
            print(f"SKIP (not found): {local_name}")

    fold_files = [
        "checkpoint_best.pth",
        "checkpoint_final.pth",
        "debug.json",
        "progress.png",
    ]

    log_file = "training_log_2026_3_3_21_33_06.txt"
    fold_dir = BASE_DIR / "fold_all"

    for fname in fold_files:
        local_path = fold_dir / fname
        if local_path.exists():
            size_mb = local_path.stat().st_size / (1024 * 1024)
            print(f"Uploading fold_all/{fname} ({size_mb:.1f} MB)...")
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=f"fold_all/{fname}",
                repo_id=REPO_ID,
                repo_type="model",
            )
        else:
            print(f"SKIP (not found): fold_all/{fname}")

    log_path = fold_dir / log_file
    if log_path.exists():
        print(f"Uploading fold_all/{log_file}...")
        api.upload_file(
            path_or_fileobj=str(log_path),
            path_in_repo=f"fold_all/{log_file}",
            repo_id=REPO_ID,
            repo_type="model",
        )
    else:
        print(f"SKIP (not found): fold_all/{log_file}")

    print("\nDone! Model uploaded to https://huggingface.co/bshepp/vesuvius-nnunet-model")


if __name__ == "__main__":
    main()
