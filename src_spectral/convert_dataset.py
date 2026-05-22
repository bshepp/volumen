# Pipeline: Spectral (src_spectral/) — See PIPELINES.md
"""Create an nnU-Net v2 dataset with multi-energy CT input channels.

nnU-Net v2 natively supports multi-channel input: each channel is stored as a
separate file named {case_id}_000{N}.nii.gz (or .tif). The dataset.json
specifies channel_names mapping channel indices to energy labels.

Dataset ID: 013 (Dataset013_VesuviusSpectral)
Labels: 0=background, 1=surface, 2=interior (same 3-class scheme as other pipelines)
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import tifffile


DATASET_NAME = "Dataset013_VesuviusSpectral"

DEFAULT_CHANNEL_NAMES = {
    "0": "CT_53keV",
    "1": "CT_70keV",
    "2": "CT_88keV",
}

LABELS = {
    "background": 0,
    "surface": 1,
    "interior": 2,
}


def discover_cases(stacked_dir: Path) -> dict[str, list[Path]]:
    """Discover stacked channel files grouped by case ID.

    Expects files named {case_id}_{channel:04d}.tif produced by stack_channels.py.
    """
    cases: dict[str, list[Path]] = {}

    for tif_path in sorted(stacked_dir.glob("*.tif*")):
        stem = tif_path.stem
        parts = stem.rsplit("_", 1)
        if len(parts) != 2 or not parts[1].isdigit():
            continue
        case_id = parts[0]
        cases.setdefault(case_id, []).append(tif_path)

    for case_id in cases:
        cases[case_id].sort()

    return cases


def discover_labels(labels_dir: Path) -> dict[str, Path]:
    """Find label files, mapping case IDs to label paths."""
    labels = {}
    for tif_path in sorted(labels_dir.glob("*.tif*")):
        labels[tif_path.stem] = tif_path
    return labels


def validate_case(case_id: str, channel_files: list[Path], expected_channels: int):
    """Validate that a case has the expected number of channels with matching shapes."""
    if len(channel_files) != expected_channels:
        raise ValueError(
            f"Case {case_id}: expected {expected_channels} channels, "
            f"found {len(channel_files)}"
        )

    shapes = []
    for f in channel_files:
        data = tifffile.imread(str(f))
        shapes.append(data.shape)

    if len(set(shapes)) > 1:
        raise ValueError(
            f"Case {case_id}: channel shapes do not match: "
            + ", ".join(f"{f.name}={s}" for f, s in zip(channel_files, shapes))
        )


def create_dataset_json(
    output_dir: Path,
    channel_names: dict[str, str],
    num_training: int,
    file_ending: str = ".tif",
):
    """Generate nnU-Net v2 dataset.json."""
    dataset_json = {
        "channel_names": channel_names,
        "labels": LABELS,
        "numTraining": num_training,
        "file_ending": file_ending,
        "name": DATASET_NAME,
        "description": (
            "Vesuvius Challenge surface detection with multi-energy CT input. "
            "Each channel corresponds to a different X-ray energy level."
        ),
        "reference": "https://scrollprize.org",
        "licence": "CC BY-NC 4.0",
        "tensorImageSize": "3D",
    }

    json_path = output_dir / "dataset.json"
    with open(json_path, "w") as f:
        json.dump(dataset_json, f, indent=2)
    print(f"  dataset.json written to {json_path}")
    return dataset_json


def main():
    parser = argparse.ArgumentParser(
        description="Create nnU-Net dataset with multi-energy CT channels"
    )
    parser.add_argument(
        "--stacked-dir", type=Path, required=True,
        help="Directory with stacked channel files from stack_channels.py",
    )
    parser.add_argument(
        "--labels-dir", type=Path, required=True,
        help="Directory with label volumes (3-class: bg=0, surface=1, interior=2)",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True,
        help="Output directory (e.g., /path/to/nnUNet_raw/Dataset013_VesuviusSpectral)",
    )
    parser.add_argument(
        "--channel-names", type=str, default=None,
        help='JSON string for channel names, e.g. \'{"0":"CT_53keV","1":"CT_70keV","2":"CT_88keV"}\'',
    )
    parser.add_argument(
        "--train-ratio", type=float, default=1.0,
        help="Fraction of cases for training (rest go to imagesTr only; nnU-Net handles CV internally)",
    )
    args = parser.parse_args()

    if not args.stacked_dir.exists():
        print(f"ERROR: Stacked directory not found: {args.stacked_dir}")
        sys.exit(1)
    if not args.labels_dir.exists():
        print(f"ERROR: Labels directory not found: {args.labels_dir}")
        sys.exit(1)

    channel_names = DEFAULT_CHANNEL_NAMES
    if args.channel_names:
        channel_names = json.loads(args.channel_names)

    num_channels = len(channel_names)
    print(f"Channel configuration ({num_channels} channels):")
    for idx, name in sorted(channel_names.items(), key=lambda x: int(x[0])):
        print(f"  Channel {idx}: {name}")

    cases = discover_cases(args.stacked_dir)
    if not cases:
        print(f"ERROR: No cases found in {args.stacked_dir}")
        sys.exit(1)

    labels = discover_labels(args.labels_dir)

    print(f"\nDiscovered {len(cases)} case(s):")
    for case_id, files in cases.items():
        has_label = case_id in labels
        label_str = "label found" if has_label else "NO LABEL"
        print(f"  {case_id}: {len(files)} channels, {label_str}")

    images_tr = args.output_dir / "imagesTr"
    labels_tr = args.output_dir / "labelsTr"
    images_tr.mkdir(parents=True, exist_ok=True)
    labels_tr.mkdir(parents=True, exist_ok=True)

    print(f"\nCreating dataset in {args.output_dir}")

    num_training = 0
    for case_id, channel_files in cases.items():
        validate_case(case_id, channel_files, num_channels)

        for ch_file in channel_files:
            dest = images_tr / ch_file.name
            if not dest.exists():
                shutil.copy2(ch_file, dest)

        if case_id in labels:
            label_src = labels[case_id]
            label_dest = labels_tr / f"{case_id}.tif"
            if not label_dest.exists():
                shutil.copy2(label_src, label_dest)

            label_data = tifffile.imread(str(label_src))
            unique_vals = np.unique(label_data)
            print(f"  {case_id}: label classes = {unique_vals.tolist()}")

        num_training += 1

    create_dataset_json(args.output_dir, channel_names, num_training)

    print(f"\nDataset013_VesuviusSpectral created:")
    print(f"  {num_training} training case(s)")
    print(f"  {num_channels} input channels")
    print(f"  imagesTr: {images_tr}")
    print(f"  labelsTr: {labels_tr}")
    print("\nNext steps:")
    print("  nnUNetv2_plan_and_preprocess -d 013 --verify_dataset_integrity")
    print("  nnUNetv2_train 013 3d_fullres all")
    print("\nDone.")


if __name__ == "__main__":
    main()
