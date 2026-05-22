# Pipeline: FFT Features (src_fft/) — See PIPELINES.md
"""Create an nnU-Net v2 dataset with FFT-derived feature channels alongside raw CT.

Channel layout:
    0 = raw CT
    1 = fiber-removed residual
    2 = kerning spectral energy heatmap
    3 = gradient magnitude of residual

Creates Dataset014_VesuviusFFT in nnU-Net v2 format. Labels use the standard
3-class scheme: background=0, surface=1, interior=2.

nnU-Net multi-channel expects:
    Dataset014_VesuviusFFT/
    ├── dataset.json
    ├── imagesTr/
    │   ├── vesuvius_0000_0000.tif  (channel 0: raw CT)
    │   ├── vesuvius_0000_0001.tif  (channel 1: fiber residual)
    │   ├── vesuvius_0000_0002.tif  (channel 2: kerning heatmap)
    │   ├── vesuvius_0000_0003.tif  (channel 3: residual gradient)
    │   ├── vesuvius_0000.json      (spacing)
    │   └── ...
    └── labelsTr/
        ├── vesuvius_0000.tif
        ├── vesuvius_0000.json
        └── ...

Usage:
    python -m src_fft.convert_dataset \\
        --raw-dir /path/to/train_images \\
        --features-dir /path/to/fft_features \\
        --labels-dir /path/to/train_labels \\
        --output-dir /path/to/nnUNet_raw/Dataset014_VesuviusFFT \\
        --spacing 7.91
"""

import argparse
import csv
import json
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import tifffile

logger = logging.getLogger(__name__)

DATASET_ID = "014"
DATASET_NAME = "Dataset014_VesuviusFFT"

CHANNEL_NAMES = {
    "0": "CT",
    "1": "fiber_residual",
    "2": "kerning_energy",
    "3": "residual_gradient",
}

LABELS = {
    "background": 0,
    "surface": 1,
    "interior": 2,
}

FEATURE_FILE_SUFFIXES = [
    "_fiber_residual.tif",
    "_kerning_energy.tif",
    "_residual_gradient.tif",
]


def find_samples(
    raw_dir: str,
    features_dir: str,
    labels_dir: str,
) -> List[Tuple[str, str, List[str], str]]:
    """Discover samples that have raw CT, all feature channels, and labels.

    Parameters
    ----------
    raw_dir : str
        Directory containing raw CT TIF volumes.
    features_dir : str
        Directory containing FFT feature TIF volumes (from feature_extractor).
    labels_dir : str
        Directory containing label TIF volumes.

    Returns
    -------
    list of tuple
        Each tuple: (sample_id, raw_path, [feature_paths], label_path).
    """
    raw_files = {}
    for f in os.listdir(raw_dir):
        if f.endswith(".tif"):
            sid = os.path.splitext(f)[0]
            raw_files[sid] = os.path.join(raw_dir, f)

    label_files = {}
    for f in os.listdir(labels_dir):
        if f.endswith(".tif"):
            sid = os.path.splitext(f)[0]
            label_files[sid] = os.path.join(labels_dir, f)

    samples = []
    for sid in sorted(raw_files.keys()):
        if sid not in label_files:
            logger.warning("Skipping %s: no label file", sid)
            continue

        feat_paths = []
        missing = False
        for suffix in FEATURE_FILE_SUFFIXES:
            fp = os.path.join(features_dir, f"{sid}{suffix}")
            if not os.path.exists(fp):
                logger.warning("Skipping %s: missing feature %s", sid, suffix)
                missing = True
                break
            feat_paths.append(fp)

        if not missing:
            samples.append((sid, raw_files[sid], feat_paths, label_files[sid]))

    return samples


def write_spacing_json(path: str, spacing: float) -> None:
    """Write a spacing JSON file for nnU-Net's Tiff3DIO reader.

    Parameters
    ----------
    path : str
        Output JSON path.
    spacing : float
        Isotropic voxel spacing in micrometers.
    """
    with open(path, "w") as f:
        json.dump({"spacing": [spacing, spacing, spacing]}, f)


def write_dataset_json(output_dir: str, num_training: int) -> None:
    """Write dataset.json for nnU-Net v2.

    Parameters
    ----------
    output_dir : str
        Dataset root directory.
    num_training : int
        Number of training samples.
    """
    dataset_json = {
        "channel_names": CHANNEL_NAMES,
        "labels": LABELS,
        "numTraining": num_training,
        "file_ending": ".tif",
    }
    path = os.path.join(output_dir, "dataset.json")
    with open(path, "w") as f:
        json.dump(dataset_json, f, indent=2)
    logger.info("Wrote %s", path)


def create_link_or_copy(src: str, dst: str, use_copy: bool = False) -> None:
    """Create a symlink or file copy.

    Parameters
    ----------
    src : str
        Source file path.
    dst : str
        Destination file path.
    use_copy : bool
        If True, copy the file instead of symlinking.
    """
    if os.path.exists(dst):
        return
    if use_copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(os.path.abspath(src), dst)


def convert(
    raw_dir: str,
    features_dir: str,
    labels_dir: str,
    output_dir: str,
    spacing: float = 7.91,
    use_copy: bool = False,
) -> None:
    """Convert raw CT + FFT features + labels into nnU-Net v2 multi-channel format.

    Parameters
    ----------
    raw_dir : str
        Directory with raw CT volumes (.tif).
    features_dir : str
        Directory with FFT feature volumes (from feature_extractor.py).
    labels_dir : str
        Directory with label volumes (.tif).
    output_dir : str
        Output nnU-Net dataset directory.
    spacing : float
        Isotropic voxel spacing in micrometers.
    use_copy : bool
        Copy files instead of symlinking.
    """
    images_dst = os.path.join(output_dir, "imagesTr")
    labels_dst = os.path.join(output_dir, "labelsTr")
    os.makedirs(images_dst, exist_ok=True)
    os.makedirs(labels_dst, exist_ok=True)

    samples = find_samples(raw_dir, features_dir, labels_dir)
    logger.info("Found %d complete samples (raw + features + labels)", len(samples))

    if len(samples) == 0:
        logger.error("No complete samples found. Check paths and feature files.")
        sys.exit(1)

    for i, (sid, raw_path, feat_paths, label_path) in enumerate(samples):
        case_id = f"vesuvius_{i:04d}"

        create_link_or_copy(
            raw_path,
            os.path.join(images_dst, f"{case_id}_0000.tif"),
            use_copy,
        )

        for ch_idx, feat_path in enumerate(feat_paths, start=1):
            create_link_or_copy(
                feat_path,
                os.path.join(images_dst, f"{case_id}_{ch_idx:04d}.tif"),
                use_copy,
            )

        write_spacing_json(os.path.join(images_dst, f"{case_id}.json"), spacing)

        create_link_or_copy(
            label_path,
            os.path.join(labels_dst, f"{case_id}.tif"),
            use_copy,
        )
        write_spacing_json(os.path.join(labels_dst, f"{case_id}.json"), spacing)

        if (i + 1) % 100 == 0:
            logger.info("Processed %d / %d samples", i + 1, len(samples))

    logger.info("Linked/copied %d samples", len(samples))
    write_dataset_json(output_dir, len(samples))

    mapping_path = os.path.join(output_dir, "id_mapping.csv")
    with open(mapping_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["nnunet_id", "original_id"])
        for i, (sid, _, _, _) in enumerate(samples):
            writer.writerow([f"vesuvius_{i:04d}", sid])
    logger.info("Wrote ID mapping to %s", mapping_path)


def main() -> None:
    """CLI entry point for dataset conversion."""
    parser = argparse.ArgumentParser(
        description=(
            "Create nnU-Net v2 multi-channel dataset combining raw CT "
            "with FFT-derived feature channels."
        )
    )
    parser.add_argument(
        "--raw-dir",
        required=True,
        help="Directory containing raw CT TIFF volumes.",
    )
    parser.add_argument(
        "--features-dir",
        required=True,
        help="Directory containing FFT feature TIFFs (from feature_extractor).",
    )
    parser.add_argument(
        "--labels-dir",
        required=True,
        help="Directory containing label TIFF volumes.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output nnU-Net dataset directory (e.g., nnUNet_raw/Dataset014_VesuviusFFT).",
    )
    parser.add_argument(
        "--spacing",
        type=float,
        default=7.91,
        help="Isotropic voxel spacing in micrometers (default: 7.91).",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy files instead of creating symlinks.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    convert(
        args.raw_dir,
        args.features_dir,
        args.labels_dir,
        args.output_dir,
        args.spacing,
        args.copy,
    )


if __name__ == "__main__":
    main()
