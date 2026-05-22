# Pipeline: External Data (src_external/) — See PIPELINES.md
"""
Generate 3-class surface labels from fragment CT volumes.

Methodology:
    1. Load 3D TIFF volume
    2. Threshold (Otsu or fixed) to get a binary papyrus mask
    3. Morphological cleanup (remove small objects, fill small holes)
    4. Erode the mask by --surface-thickness voxels to get interior
    5. Surface = papyrus_mask AND NOT interior
    6. Assign labels: background=0, surface=1, interior=2
    7. Save as uint8 3D TIFF

Usage:
    python -m src_external.auto_label \\
        --input-dir /path/to/volumes \\
        --output-dir /path/to/labels \\
        [--surface-thickness 3] \\
        [--threshold auto]
"""

import argparse
import glob
import os
import sys

import numpy as np
import tifffile
from scipy import ndimage
from skimage.filters import threshold_otsu
from skimage.morphology import ball, binary_erosion, remove_small_objects


def compute_threshold(volume: np.ndarray, method: str) -> float:
    """Compute binarization threshold. 'auto' uses Otsu; numeric string uses that value."""
    if method == "auto":
        thresh = threshold_otsu(volume)
        print(f"  Otsu threshold: {thresh:.1f}")
        return float(thresh)
    try:
        return float(method)
    except ValueError:
        print(f"ERROR: invalid threshold '{method}' — use 'auto' or a number")
        sys.exit(1)


def auto_label_volume(
    volume: np.ndarray,
    threshold_method: str = "auto",
    surface_thickness: int = 3,
    min_object_size: int = 1000,
    hole_fill_size: int = 500,
) -> np.ndarray:
    """
    Generate 3-class labels from a CT volume.

    Returns uint8 array: 0=background, 1=surface, 2=interior.
    """
    import time

    thresh = compute_threshold(volume, threshold_method)
    papyrus_mask = volume > thresh
    print(f"  Papyrus fraction after threshold: {papyrus_mask.mean():.4f}", flush=True)

    t0 = time.time()
    papyrus_mask = remove_small_objects(papyrus_mask, min_size=min_object_size)
    print(f"  Remove small objects: {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    footprint = ball(surface_thickness)
    eroded = binary_erosion(papyrus_mask, footprint=footprint)
    print(f"  Erosion: {time.time() - t0:.1f}s", flush=True)

    labels = np.zeros(volume.shape, dtype=np.uint8)
    labels[papyrus_mask] = 1
    labels[eroded] = 2

    return labels


def print_quality_metrics(labels: np.ndarray, name: str):
    """Print voxel counts per class and surface-to-volume ratio."""
    total = labels.size
    bg = int((labels == 0).sum())
    surf = int((labels == 1).sum())
    interior = int((labels == 2).sum())
    papyrus = surf + interior

    print(f"  Quality metrics for {name}:")
    print(f"    Total voxels:    {total:>12,}")
    print(f"    Background (0):  {bg:>12,}  ({bg / total * 100:.1f}%)")
    print(f"    Surface (1):     {surf:>12,}  ({surf / total * 100:.1f}%)")
    print(f"    Interior (2):    {interior:>12,}  ({interior / total * 100:.1f}%)")
    if papyrus > 0:
        ratio = surf / papyrus
        print(f"    Surface/volume:  {ratio:.4f}")
    else:
        print(f"    Surface/volume:  N/A (no papyrus detected)")


def process_directory(
    input_dir: str,
    output_dir: str,
    surface_thickness: int,
    threshold_method: str,
):
    """Process all TIFF volumes in input_dir and write labels to output_dir."""
    patterns = ["*.tif", "*.tiff"]
    tif_files = []
    for pat in patterns:
        tif_files.extend(glob.glob(os.path.join(input_dir, pat)))
    tif_files = sorted(set(tif_files))

    if not tif_files:
        print(f"ERROR: no TIFF files found in {input_dir}")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)
    print(f"Found {len(tif_files)} volume(s) in {input_dir}")
    print(f"Surface thickness: {surface_thickness} voxels")
    print(f"Threshold: {threshold_method}")
    print()

    for tif_path in tif_files:
        name = os.path.basename(tif_path)
        print(f"Processing {name}...")

        volume = tifffile.imread(tif_path)
        print(f"  Shape: {volume.shape}, dtype: {volume.dtype}")

        labels = auto_label_volume(
            volume,
            threshold_method=threshold_method,
            surface_thickness=surface_thickness,
        )

        print_quality_metrics(labels, name)

        out_path = os.path.join(output_dir, name)
        tifffile.imwrite(out_path, labels, compression="zlib")
        print(f"  Saved: {out_path}")
        print()

    print("Auto-labeling complete.")


def main():
    parser = argparse.ArgumentParser(
        description="Generate 3-class surface labels from fragment CT volumes"
    )
    parser.add_argument(
        "--input-dir", required=True,
        help="Directory containing 3D TIFF volumes"
    )
    parser.add_argument(
        "--output-dir", required=True,
        help="Directory to write label volumes"
    )
    parser.add_argument(
        "--surface-thickness", type=int, default=3,
        help="Erosion radius in voxels to define surface shell (default: 3)"
    )
    parser.add_argument(
        "--threshold", type=str, default="auto",
        help="Threshold method: 'auto' for Otsu or a numeric value (default: auto)"
    )
    args = parser.parse_args()
    process_directory(args.input_dir, args.output_dir, args.surface_thickness, args.threshold)


if __name__ == "__main__":
    main()
