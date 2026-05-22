# Spectral Pipeline — Multi-Energy CT for Vesuvius Surface Detection

Pipeline directory: `src_spectral/` — See `PIPELINES.md` for the full pipeline index.

## Overview

This pipeline downloads, registers, and prepares multi-energy micro-CT scans of Herculaneum papyrus fragments for use with nnU-Net. Different X-ray energies interact differently with papyrus, ink, and calcium carbonate — stacking multiple energies as input channels gives the segmentation model richer contrast than any single energy alone.

## Multi-Energy CT Theory

Micro-CT captures 3D density maps by measuring X-ray attenuation through a sample. The attenuation coefficient depends on both the material and the X-ray energy:

- **Low energy (53 keV)**: Higher contrast between organic materials (papyrus fibers, ink) and calcium carbonate deposits, but more noise and beam-hardening artifacts.
- **Medium energy (70 keV)**: Balanced trade-off between contrast and noise.
- **High energy (88 keV)**: Lower contrast but fewer artifacts and better penetration through dense regions.

By combining multiple energies as separate input channels, a neural network can learn material-specific signatures that are invisible at any single energy. This is analogous to how RGB cameras capture richer information than grayscale.

## Data Sources

Multi-energy scans are available from the [Vesuvius Challenge open data](https://scrollprize.org) S3 bucket (`s3://vesuvius-challenge-open-data/`).

| Fragment | Energies | Resolution | Pre-Aligned |
|----------|----------|------------|-------------|
| 1 | 54 keV, 88 keV | varies | No |
| 2 | 54 keV, 88 keV | varies | No |
| 3 | 54 keV, 88 keV | varies | No |
| 4 | 54 keV, 88 keV | varies | No |
| 5 | 53 keV, 70 keV, 88 keV | 7.91 µm | **Yes** |
| 6 | 53 keV, 70 keV, 88 keV | 7.91 µm | **Yes** |

**Fragment 6** is the primary target: it has three energy levels and they are pre-aligned.

## Registration Notes

- **Fragments 5 and 6** were scanned with the sample held in place between energy scans, so the volumes are pre-aligned. No registration is needed.
- **Fragments 1–4** were scanned at different times/facilities, so the multi-energy volumes are **not** spatially aligned. Use `register.py` to perform rigid or affine registration before stacking.
- The registration module uses **mutual information** as the similarity metric, which is robust for multi-energy/multi-modal alignment where voxel intensities are not linearly related.

## nnU-Net Multi-Channel Support

nnU-Net v2 natively supports multi-channel 3D input:

- Each input channel is stored as a separate file: `{case_id}_0000.tif`, `{case_id}_0001.tif`, etc.
- The `dataset.json` maps channel indices to names:
  ```json
  {
    "channel_names": {
      "0": "CT_53keV",
      "1": "CT_70keV",
      "2": "CT_88keV"
    }
  }
  ```
- The dataset is `Dataset013_VesuviusSpectral` (ID 013).
- Labels follow the same 3-class scheme used across all pipelines: 0 = background, 1 = surface, 2 = interior.

## Usage Guide

### 1. Download Multi-Energy Scans

```bash
# Download Fragments 5 and 6 (pre-aligned, recommended starting point)
python -m src_spectral.download --output-dir /data/spectral --fragments 5,6

# Dry run to check sizes
python -m src_spectral.download --output-dir /data/spectral --fragments 6 --dry-run

# Download specific energies only
python -m src_spectral.download --output-dir /data/spectral --fragments 6 --energies 53keV,88keV
```

### 2. Register Unaligned Volumes (Fragments 1–4 only)

```bash
# Rigid registration (default, sufficient for same-scanner data)
python -m src_spectral.register \
    --reference /data/spectral/fragment_001/88keV.tif \
    --moving /data/spectral/fragment_001/54keV.tif \
    --output /data/spectral/fragment_001/54keV_registered.tif \
    --transform rigid

# Affine registration (for cross-scanner or large misalignment)
python -m src_spectral.register \
    --reference /data/spectral/fragment_001/88keV.tif \
    --moving /data/spectral/fragment_001/54keV.tif \
    --output /data/spectral/fragment_001/54keV_registered.tif \
    --transform affine
```

### 3. Stack Channels

```bash
# Stack energy volumes into nnU-Net channel format
python -m src_spectral.stack_channels \
    --input-dir /data/spectral/fragment_006 \
    --output-dir /data/spectral/stacked \
    --case-id fragment_006

# Output: fragment_006_0000.tif (53keV), fragment_006_0001.tif (70keV), fragment_006_0002.tif (88keV)
```

### 4. Create nnU-Net Dataset

```bash
python -m src_spectral.convert_dataset \
    --stacked-dir /data/spectral/stacked \
    --labels-dir /data/labels \
    --output-dir /path/to/nnUNet_raw/Dataset013_VesuviusSpectral
```

### 5. Train with nnU-Net

```bash
nnUNetv2_plan_and_preprocess -d 013 --verify_dataset_integrity
nnUNetv2_train 013 3d_fullres all -tr nnUNetTrainer_200epochs --npz
```

## Dependencies

See `src_spectral/requirements.txt`. Key additions beyond the base project:

- `SimpleITK` — 3D image registration
- `boto3` — S3 access for downloading open data
- `tifffile` / `imagecodecs` — TIFF I/O

## References

- [Vesuvius Challenge](https://scrollprize.org) — Competition and data source
- [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) — Self-configuring segmentation framework
- Alvarez & Macovski (1976), "Energy-selective reconstructions in X-ray computerized tomography" — foundational multi-energy CT work
- [1st Place Solution](https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/discussion/541593) — Post-processing pipeline reused from nnU-Net pipeline
