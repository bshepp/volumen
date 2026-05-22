# Pipeline: External Data (src_external/) — See PIPELINES.md
"""
Download scroll data from the Vesuvius Challenge open-data S3 bucket.

The bucket contains Herculaneum scroll CT volumes in Zarr format and
community-mapped surface segments with surface-volume TIFF extractions.

Supports two download modes:
  1. Surface-volume TIFFs: pre-extracted slices around mapped surfaces
     (~31 slices per segment, manageable download sizes)
  2. Zarr sub-volumes: extract arbitrary regions from the full scroll volumes
     (requires zarr + s3fs, for larger training volumes)

S3 layout:
    s3://vesuvius-challenge-open-data/
    ├── PHerc0332/volumes/<scan>.zarr/   (Scroll 1, Zarr multiscale)
    ├── PHerc1447/
    │   ├── volumes/<scan>.zarr/
    │   └── segments/<seg>/surface-volumes/<scan>.tifs/  (TIFF stacks)
    └── ...

Usage:
    # List available scrolls and segments
    python -m src_external.download --list

    # Download surface-volume TIFFs for a segment
    python -m src_external.download \\
        --output-dir /path/to/external_data \\
        --scroll PHerc1447 \\
        --segment 0

    # Download all segments for a scroll
    python -m src_external.download \\
        --output-dir /path/to/external_data \\
        --scroll PHerc1447 \\
        --all-segments
"""

import argparse
import json
import os
import sys

import boto3
import numpy as np
import tifffile
from botocore import UNSIGNED
from botocore.config import Config

BUCKET = "vesuvius-challenge-open-data"


def _get_client():
    return boto3.client(
        "s3", config=Config(signature_version=UNSIGNED), region_name="us-east-1"
    )


def _human_size(nbytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(nbytes) < 1024:
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} PB"


def _list_prefixes(s3, prefix, max_keys=200):
    resp = s3.list_objects_v2(
        Bucket=BUCKET, Prefix=prefix, Delimiter="/", MaxKeys=max_keys
    )
    return [p["Prefix"] for p in resp.get("CommonPrefixes", [])]


def list_scrolls_with_segments(s3):
    """Find all scrolls that have segments with surface-volumes."""
    top_dirs = _list_prefixes(s3, "")
    results = []

    for entry in sorted(top_dirs):
        scroll_name = entry.rstrip("/")
        if scroll_name.startswith("_"):
            continue

        seg_dirs = _list_prefixes(s3, f"{scroll_name}/segments/")
        named_segs = []
        for sd in seg_dirs:
            seg_name = sd.rstrip("/").split("/")[-1]
            if seg_name == "raw":
                continue
            sv_dirs = _list_prefixes(s3, f"{sd}surface-volumes/")
            if sv_dirs:
                tifs_dirs = [d for d in sv_dirs if d.endswith(".tifs/")]
                if tifs_dirs:
                    named_segs.append((seg_name, tifs_dirs[0]))

        if named_segs:
            results.append((scroll_name, named_segs))

    return results


def list_available(s3):
    """Print all scrolls with downloadable surface-volume segments."""
    print("Scanning S3 bucket for scrolls with surface-volume segments...\n")
    results = list_scrolls_with_segments(s3)

    if not results:
        print("No scrolls with surface-volume segments found.")
        return

    for scroll_name, segments in results:
        print(f"{scroll_name}:")
        for i, (seg_name, tifs_prefix) in enumerate(segments):
            # Count files
            paginator = s3.get_paginator("list_objects_v2")
            n_files = 0
            total_size = 0
            for page in paginator.paginate(Bucket=BUCKET, Prefix=tifs_prefix):
                for obj in page.get("Contents", []):
                    n_files += 1
                    total_size += obj["Size"]
            print(
                f"  [{i}] {seg_name[:50]}... "
                f"({n_files} slices, {_human_size(total_size)})"
            )
        print()


def _get_segments(s3, scroll_name):
    """Return list of (seg_name, tifs_prefix) for a scroll."""
    seg_dirs = _list_prefixes(s3, f"{scroll_name}/segments/")
    segments = []
    for sd in seg_dirs:
        seg_name = sd.rstrip("/").split("/")[-1]
        if seg_name == "raw":
            continue
        sv_dirs = _list_prefixes(s3, f"{sd}surface-volumes/")
        tifs_dirs = [d for d in sv_dirs if d.endswith(".tifs/")]
        if tifs_dirs:
            segments.append((seg_name, tifs_dirs[0]))
    return segments


def download_surface_volume(s3, tifs_prefix, output_dir, label):
    """Download TIFF slices and stack them into a 3D volume."""
    paginator = s3.get_paginator("list_objects_v2")
    objects = []
    for page in paginator.paginate(Bucket=BUCKET, Prefix=tifs_prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].lower().endswith(".tif"):
                objects.append(obj)
    objects.sort(key=lambda o: o["Key"])

    if not objects:
        print(f"  WARNING: no TIF files found under {tifs_prefix}")
        return None

    total_size = sum(o["Size"] for o in objects)
    print(f"  {label}: {len(objects)} slices, {_human_size(total_size)}")

    slices = []
    for i, obj in enumerate(objects):
        key = obj["Key"]
        fname = key.split("/")[-1]
        local_path = os.path.join(output_dir, "slices", fname)
        os.makedirs(os.path.dirname(local_path), exist_ok=True)

        if os.path.exists(local_path) and os.path.getsize(local_path) == obj["Size"]:
            pass
        else:
            s3.download_file(BUCKET, key, local_path)

        slice_data = tifffile.imread(local_path)
        slices.append(slice_data)

        if (i + 1) % 10 == 0 or i + 1 == len(objects):
            print(f"    [{i+1}/{len(objects)}] Downloaded")

    volume = np.stack(slices, axis=0)
    print(f"  Stacked volume: {volume.shape} {volume.dtype}")

    vol_path = os.path.join(output_dir, f"{label}.tif")
    tifffile.imwrite(vol_path, volume)
    print(f"  Saved: {vol_path} ({os.path.getsize(vol_path) / 1024 / 1024:.1f} MB)")
    return vol_path


def download_scroll_segments(
    output_dir: str, scroll_name: str, segment_indices=None, all_segments=False
):
    """Download surface-volume data for specified segments of a scroll."""
    s3 = _get_client()
    segments = _get_segments(s3, scroll_name)

    if not segments:
        print(f"ERROR: no surface-volume segments found for {scroll_name}")
        sys.exit(1)

    print(f"Scroll: {scroll_name}")
    print(f"Available segments: {len(segments)}")
    print(f"Output: {output_dir}\n")

    if all_segments:
        indices = list(range(len(segments)))
    elif segment_indices is not None:
        indices = segment_indices
    else:
        indices = [0]

    os.makedirs(output_dir, exist_ok=True)

    for idx in indices:
        if idx < 0 or idx >= len(segments):
            print(f"WARNING: segment index {idx} out of range (0-{len(segments)-1})")
            continue

        seg_name, tifs_prefix = segments[idx]
        seg_label = f"{scroll_name}_seg{idx:02d}"
        seg_dir = os.path.join(output_dir, seg_label)
        os.makedirs(seg_dir, exist_ok=True)

        print(f"Downloading segment {idx}: {seg_name[:50]}...")
        vol_path = download_surface_volume(s3, tifs_prefix, seg_dir, seg_label)

        if vol_path:
            # Save metadata
            meta = {
                "scroll": scroll_name,
                "segment_name": seg_name,
                "segment_index": idx,
                "s3_prefix": tifs_prefix,
                "volume_file": os.path.basename(vol_path),
            }
            meta_path = os.path.join(seg_dir, "metadata.json")
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)
        print()

    print("Download complete.")


def main():
    parser = argparse.ArgumentParser(
        description="Download Vesuvius Challenge scroll data from S3"
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List all scrolls with downloadable surface-volume segments"
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Local directory to store downloaded data"
    )
    parser.add_argument(
        "--scroll", type=str, default=None,
        help="Scroll identifier (e.g. PHerc1447)"
    )
    parser.add_argument(
        "--segment", type=str, default=None,
        help="Comma-separated segment indices to download (e.g. '0,1,2')"
    )
    parser.add_argument(
        "--all-segments", action="store_true",
        help="Download all segments for the specified scroll"
    )
    args = parser.parse_args()

    if args.list:
        list_available(_get_client())
        return

    if not args.scroll:
        print("ERROR: specify --scroll (use --list to see available)")
        sys.exit(1)
    if not args.output_dir:
        print("ERROR: specify --output-dir")
        sys.exit(1)

    segment_indices = None
    if args.segment:
        segment_indices = [int(s.strip()) for s in args.segment.split(",")]

    download_scroll_segments(
        args.output_dir, args.scroll, segment_indices, args.all_segments
    )


if __name__ == "__main__":
    main()
