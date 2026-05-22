# Pipeline: External Data (src_external/) — See PIPELINES.md
"""
Convert external fragment data + Kaggle competition data to nnU-Net v2 format.

Combines two data sources into Dataset012_VesuviusExtended:
    - Kaggle competition volumes (7.91 um spacing)
    - External fragment volumes with auto-generated labels (variable spacing)

Each sample gets a per-sample spacing JSON so nnU-Net handles mixed
resolutions natively.

nnU-Net v2 expects:
    nnUNet_raw/Dataset012_VesuviusExtended/
    ├── dataset.json
    ├── imagesTr/
    │   ├── vesext_0000_0000.tif  (+  vesext_0000.json)
    │   └── ...
    └── labelsTr/
        ├── vesext_0000.tif       (+  vesext_0000.json)
        └── ...

Usage:
    python -m src_external.convert_dataset \\
        --kaggle-dir /path/to/vesuvius-challenge-surface-detection \\
        --fragment-dir /path/to/fragment_data \\
        --output-dir /path/to/nnUNet_raw/Dataset012_VesuviusExtended \\
        [--fragment-spacing 3.24]
"""

import argparse
import csv
import json
import os
import shutil
import sys

KAGGLE_SPACING = 7.91


def write_spacing_json(path: str, spacing: float):
    """Write a spacing JSON file for a TIF (required by nnU-Net's Tiff3DIO)."""
    with open(path, "w") as f:
        json.dump({"spacing": [spacing, spacing, spacing]}, f)


def write_dataset_json(output_dir: str, num_training: int):
    """Write dataset.json for nnU-Net v2."""
    dataset_json = {
        "channel_names": {
            "0": "CT"
        },
        "labels": {
            "background": 0,
            "surface": 1,
            "interior": 2
        },
        "numTraining": num_training,
        "file_ending": ".tif",
    }
    path = os.path.join(output_dir, "dataset.json")
    with open(path, "w") as f:
        json.dump(dataset_json, f, indent=2)
    print(f"Wrote {path}")


def create_link(src: str, dst: str, use_copy: bool = False):
    """Create a symlink or copy from src to dst."""
    if os.path.exists(dst):
        return
    if use_copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(os.path.abspath(src), dst)


def read_kaggle_ids(data_dir: str) -> list[str]:
    """Read sample IDs from train.csv, excluding deprecated samples."""
    csv_path = os.path.join(data_dir, "train.csv")
    if not os.path.exists(csv_path):
        print(f"WARNING: train.csv not found at {csv_path} — skipping Kaggle data")
        return []

    deprecated_dir = os.path.join(data_dir, "deprecated_train_images")
    deprecated_ids = set()
    if os.path.isdir(deprecated_dir):
        for f in os.listdir(deprecated_dir):
            if f.endswith(".tif"):
                deprecated_ids.add(os.path.splitext(f)[0])

    ids = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sample_id = row["id"]
            if sample_id not in deprecated_ids:
                ids.append(sample_id)
    return sorted(ids)


def find_fragment_pairs(fragment_dir: str) -> list[tuple[str, str, str]]:
    """
    Find (image, label, name) pairs in the fragment directory.

    Expects volume TIFFs in fragment_dir/volumes/ and labels in
    fragment_dir/labels/, with matching filenames.
    """
    volumes_dir = os.path.join(fragment_dir, "volumes")
    labels_dir = os.path.join(fragment_dir, "labels")

    if not os.path.isdir(volumes_dir):
        print(f"WARNING: {volumes_dir} not found — skipping fragment data")
        return []
    if not os.path.isdir(labels_dir):
        print(f"WARNING: {labels_dir} not found — skipping fragment data")
        return []

    pairs = []
    for fname in sorted(os.listdir(volumes_dir)):
        if not fname.lower().endswith((".tif", ".tiff")):
            continue
        vol_path = os.path.join(volumes_dir, fname)
        lbl_path = os.path.join(labels_dir, fname)
        if os.path.exists(lbl_path):
            name = os.path.splitext(fname)[0]
            pairs.append((vol_path, lbl_path, name))
        else:
            print(f"  SKIP fragment {fname}: no matching label")

    return pairs


def convert(
    kaggle_dir: str | None,
    fragment_dir: str | None,
    output_dir: str,
    fragment_spacing: float,
    use_copy: bool = False,
):
    """Convert combined Kaggle + fragment data to nnU-Net v2 format."""
    images_dst = os.path.join(output_dir, "imagesTr")
    labels_dst = os.path.join(output_dir, "labelsTr")
    os.makedirs(images_dst, exist_ok=True)
    os.makedirs(labels_dst, exist_ok=True)

    idx = 0
    mapping = []

    # --- Kaggle competition data ---
    if kaggle_dir:
        images_src = os.path.join(kaggle_dir, "train_images")
        labels_src = os.path.join(kaggle_dir, "train_labels")

        if not os.path.isdir(images_src):
            print(f"WARNING: train_images not found at {images_src}")
        elif not os.path.isdir(labels_src):
            print(f"WARNING: train_labels not found at {labels_src}")
        else:
            kaggle_ids = read_kaggle_ids(kaggle_dir)
            print(f"Kaggle data: {len(kaggle_ids)} samples at {KAGGLE_SPACING} um spacing")

            skipped = 0
            for sample_id in kaggle_ids:
                img_src = os.path.join(images_src, f"{sample_id}.tif")
                lbl_src = os.path.join(labels_src, f"{sample_id}.tif")

                if not os.path.exists(img_src) or not os.path.exists(lbl_src):
                    skipped += 1
                    continue

                case_id = f"vesext_{idx:04d}"
                create_link(img_src, os.path.join(images_dst, f"{case_id}_0000.tif"), use_copy)
                write_spacing_json(os.path.join(images_dst, f"{case_id}.json"), KAGGLE_SPACING)
                create_link(lbl_src, os.path.join(labels_dst, f"{case_id}.tif"), use_copy)
                write_spacing_json(os.path.join(labels_dst, f"{case_id}.json"), KAGGLE_SPACING)

                mapping.append((case_id, f"kaggle/{sample_id}", KAGGLE_SPACING))
                idx += 1

            print(f"  Linked {idx} Kaggle samples ({skipped} skipped)")

    # --- External fragment data ---
    if fragment_dir:
        pairs = find_fragment_pairs(fragment_dir)
        print(f"Fragment data: {len(pairs)} samples at {fragment_spacing} um spacing")

        frag_start = idx
        for vol_path, lbl_path, name in pairs:
            case_id = f"vesext_{idx:04d}"
            create_link(vol_path, os.path.join(images_dst, f"{case_id}_0000.tif"), use_copy)
            write_spacing_json(os.path.join(images_dst, f"{case_id}.json"), fragment_spacing)
            create_link(lbl_path, os.path.join(labels_dst, f"{case_id}.tif"), use_copy)
            write_spacing_json(os.path.join(labels_dst, f"{case_id}.json"), fragment_spacing)

            mapping.append((case_id, f"fragment/{name}", fragment_spacing))
            idx += 1

        print(f"  Linked {idx - frag_start} fragment samples")

    if idx == 0:
        print("ERROR: no samples found from either source")
        sys.exit(1)

    print(f"\nTotal: {idx} training samples")
    write_dataset_json(output_dir, idx)

    # Write ID mapping + spacing reference
    mapping_path = os.path.join(output_dir, "id_mapping.csv")
    with open(mapping_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["nnunet_id", "original_id", "spacing_um"])
        for row in mapping:
            writer.writerow(row)
    print(f"Wrote ID mapping to {mapping_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert Kaggle + fragment data to nnU-Net v2 format (Dataset012)"
    )
    parser.add_argument(
        "--kaggle-dir", default=None,
        help="Path to vesuvius-challenge-surface-detection/ directory (Kaggle data)"
    )
    parser.add_argument(
        "--fragment-dir", default=None,
        help="Path to fragment data directory (with volumes/ and labels/ subdirs)"
    )
    parser.add_argument(
        "--output-dir", required=True,
        help="Output path (e.g. nnUNet_raw/Dataset012_VesuviusExtended)"
    )
    parser.add_argument(
        "--fragment-spacing", type=float, default=3.24,
        help="Isotropic voxel spacing in micrometers for fragment data (default: 3.24)"
    )
    parser.add_argument(
        "--copy", action="store_true",
        help="Copy files instead of creating symlinks"
    )
    args = parser.parse_args()

    if not args.kaggle_dir and not args.fragment_dir:
        print("ERROR: specify at least one of --kaggle-dir or --fragment-dir")
        sys.exit(1)

    convert(args.kaggle_dir, args.fragment_dir, args.output_dir, args.fragment_spacing, args.copy)


if __name__ == "__main__":
    main()
