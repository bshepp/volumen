# Pipeline: Spectral (src_spectral/) — See PIPELINES.md
"""Download multi-energy fragment scans from the Vesuvius Challenge open data S3 bucket.

Fragment 6 is the primary target, scanned at 53keV, 70keV, 88keV, and 7.91um resolution.
Fragments 5-6 are pre-aligned between energies; Fragments 1-4 are NOT aligned.
"""

import argparse
import os
import sys
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config


BUCKET = "vesuvius-challenge-open-data"

FRAGMENT_ENERGIES = {
    1: ["54keV", "88keV"],
    2: ["54keV", "88keV"],
    3: ["54keV", "88keV"],
    4: ["54keV", "88keV"],
    5: ["53keV", "70keV", "88keV"],
    6: ["53keV", "70keV", "88keV"],
}

FRAGMENT_PREFIXES = {
    1: "fragments/Frag1",
    2: "fragments/Frag2",
    3: "fragments/Frag3",
    4: "fragments/Frag4",
    5: "fragments/Frag5",
    6: "fragments/Frag6",
}

ALIGNMENT_STATUS = {
    1: False,
    2: False,
    3: False,
    4: False,
    5: True,
    6: True,
}


def get_s3_client():
    return boto3.client("s3", config=Config(signature_version=UNSIGNED))


def list_fragment_objects(s3, fragment_id: int, energy: str) -> list[dict]:
    """List all objects for a given fragment and energy level."""
    prefix = f"{FRAGMENT_PREFIXES[fragment_id]}/{energy}/"
    paginator = s3.get_paginator("list_objects_v2")
    objects = []
    for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
        for obj in page.get("Contents", []):
            objects.append(obj)
    return objects


def format_size(size_bytes: int) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} PB"


def download_fragment(s3, fragment_id: int, energy: str, output_dir: Path):
    """Download all files for a fragment at a specific energy."""
    objects = list_fragment_objects(s3, fragment_id, energy)
    if not objects:
        print(f"  WARNING: No objects found for Fragment {fragment_id} / {energy}")
        return

    total_size = sum(obj["Size"] for obj in objects)
    print(f"  {energy}: {len(objects)} files, {format_size(total_size)} total")

    dest_dir = output_dir / f"fragment_{fragment_id:03d}" / energy
    dest_dir.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    for i, obj in enumerate(objects, 1):
        key = obj["Key"]
        filename = Path(key).name
        dest_path = dest_dir / filename

        if dest_path.exists() and dest_path.stat().st_size == obj["Size"]:
            downloaded += obj["Size"]
            continue

        s3.download_file(BUCKET, key, str(dest_path))
        downloaded += obj["Size"]

        if i % 50 == 0 or i == len(objects):
            pct = downloaded / total_size * 100
            print(f"    [{i}/{len(objects)}] {pct:.0f}% ({format_size(downloaded)})")


def main():
    parser = argparse.ArgumentParser(
        description="Download multi-energy fragment scans from S3"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for downloaded scans",
    )
    parser.add_argument(
        "--fragments",
        type=str,
        default="5,6",
        help="Comma-separated fragment IDs to download (default: 5,6)",
    )
    parser.add_argument(
        "--energies",
        type=str,
        default=None,
        help="Comma-separated energy levels (default: all available for each fragment)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List files and sizes without downloading",
    )
    args = parser.parse_args()

    fragment_ids = [int(f.strip()) for f in args.fragments.split(",")]
    for fid in fragment_ids:
        if fid not in FRAGMENT_ENERGIES:
            print(f"ERROR: Fragment {fid} not recognized. Valid: {list(FRAGMENT_ENERGIES.keys())}")
            sys.exit(1)

    energy_filter = None
    if args.energies:
        energy_filter = [e.strip() for e in args.energies.split(",")]

    s3 = get_s3_client()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for fid in fragment_ids:
        energies = FRAGMENT_ENERGIES[fid]
        if energy_filter:
            energies = [e for e in energies if e in energy_filter]

        aligned = ALIGNMENT_STATUS[fid]
        status = "pre-aligned" if aligned else "NOT aligned (registration needed)"
        print(f"\nFragment {fid} — {status}")
        print(f"  Available energies: {', '.join(FRAGMENT_ENERGIES[fid])}")

        if args.dry_run:
            for energy in energies:
                objects = list_fragment_objects(s3, fid, energy)
                total = sum(o["Size"] for o in objects)
                print(f"  {energy}: {len(objects)} files, {format_size(total)}")
        else:
            for energy in energies:
                download_fragment(s3, fid, energy, args.output_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
