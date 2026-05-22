# External Data Pipeline (`src_external/`)

Pipeline for downloading external Vesuvius Challenge fragment data, generating training labels automatically, and converting everything to nnU-Net format for training.

## Data Sources

### Scroll Fragments (1–6)

The Vesuvius Challenge released six high-resolution micro-CT fragments scanned at the Diamond Light Source (DLS) synchrotron. These are available in the open-data S3 bucket:

```
s3://vesuvius-challenge-open-data/fragments/Frag{1-6}/
```

Each fragment directory contains:
- **CT volumes** at multiple energies (`54keV/`, `88keV/`, etc.) as TIFF stacks
- **`mask.tif`** — binary mask of the fragment region
- **`inklabels.tif`** — ink detection labels (for the ink detection task)

Typical spacing: **3.24 µm** isotropic (vs 7.91 µm for the Kaggle competition data).

### Campfire Scroll

A test scroll burned under controlled conditions to simulate Herculaneum carbonization:

```
s3://vesuvius-challenge-open-data/campfire-scroll/
```

### Data Size Estimates

| Source | Approx. Size | Notes |
|--------|-------------|-------|
| Fragment 1 | ~15 GB | Multiple energy scans |
| Fragment 2 | ~15 GB | Multiple energy scans |
| Fragment 3 | ~20 GB | Larger fragment |
| Fragment 4–6 | ~10–20 GB each | Variable sizes |
| Campfire scroll | ~5 GB | Single scan |
| **Total** | **~80–100 GB** | All fragments + campfire |

## Auto-Labeling Methodology

The competition provides **surface labels** only for the Kaggle training data. For the external fragments, we generate labels automatically:

1. **Thresholding** — Otsu or fixed threshold separates papyrus from background
2. **Morphological cleanup** — Remove small objects (<1000 voxels), fill small holes (<500 voxels)
3. **Erosion** — Erode the papyrus mask by N voxels (default 3) using a ball structuring element
4. **Label assignment**:
   - Background (0): everything outside the papyrus mask
   - Surface (1): papyrus mask minus the eroded interior (thin outer shell)
   - Interior (2): the eroded core

This produces the same 3-class labeling scheme used in the competition. The `--surface-thickness` parameter controls the surface shell width.

**Limitations:** Auto-labels are approximate. The erosion-based surface definition differs from expert annotations, particularly at sheet edges and where fragments overlap. Use as supplementary training data alongside the Kaggle labels.

## Usage Guide

### Step 1: Download Fragment Data

```bash
# Download specific fragments (1-6)
python -m src_external.download \
    --output-dir /data/vesuvius/fragments \
    --fragments 1,2,3

# Download campfire scroll too
python -m src_external.download \
    --output-dir /data/vesuvius/fragments \
    --fragments 1,2 \
    --campfire
```

No AWS credentials required — uses anonymous access.

### Step 2: Prepare Volume TIFFs

Fragment data comes as TIFF stacks (one file per slice). You may need to combine slices into 3D volumes before labeling. Place the consolidated volumes in a `volumes/` subdirectory:

```
/data/vesuvius/fragments/
├── volumes/
│   ├── frag1_54keV.tif
│   ├── frag2_54keV.tif
│   └── ...
└── labels/      ← created by auto_label
    ├── frag1_54keV.tif
    └── ...
```

### Step 3: Generate Labels

```bash
python -m src_external.auto_label \
    --input-dir /data/vesuvius/fragments/volumes \
    --output-dir /data/vesuvius/fragments/labels \
    --surface-thickness 3 \
    --threshold auto
```

The script prints quality metrics for each volume:
- Voxel counts per class
- Surface-to-volume ratio (expect ~0.05–0.15 depending on thickness setting)

### Step 4: Convert to nnU-Net Format

Combine Kaggle competition data with fragment data into a single nnU-Net dataset:

```bash
python -m src_external.convert_dataset \
    --kaggle-dir /data/vesuvius/vesuvius-challenge-surface-detection \
    --fragment-dir /data/vesuvius/fragments \
    --output-dir /data/nnUNet_raw/Dataset012_VesuviusExtended \
    --fragment-spacing 3.24
```

Or use fragment data alone:

```bash
python -m src_external.convert_dataset \
    --fragment-dir /data/vesuvius/fragments \
    --output-dir /data/nnUNet_raw/Dataset012_VesuviusExtended \
    --fragment-spacing 3.24
```

### Step 5: Train nnU-Net on Extended Dataset

```bash
# Plan and preprocess (auto-configures for mixed resolutions)
nnUNetv2_plan_and_preprocess -d 012 --verify_dataset_integrity

# Train
nnUNetv2_train 012 3d_fullres all -tr nnUNetTrainer_200epochs --npz
```

nnU-Net handles per-sample spacing natively — Kaggle samples (7.91 µm) and fragment samples (3.24 µm) are resampled to a common resolution during preprocessing.

## File Reference

| File | Description |
|------|-------------|
| `__init__.py` | Package init with pipeline tag |
| `requirements.txt` | Pipeline-specific dependencies |
| `download.py` | S3 download script (anonymous access) |
| `auto_label.py` | Automatic 3-class surface label generation |
| `convert_dataset.py` | Convert to nnU-Net Dataset012 format |
| `README.md` | This file |

## Dependencies

```bash
pip install -r src_external/requirements.txt
```

Key packages: `boto3` (S3 downloads), `tifffile` + `imagecodecs` (TIFF I/O), `scikit-image` (thresholding, morphology), `nnunetv2` (dataset format).
