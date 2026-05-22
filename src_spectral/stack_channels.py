# Pipeline: Spectral (src_spectral/) — See PIPELINES.md
"""Stack multi-energy CT volumes as separate input channels for nnU-Net.

Each energy level becomes a separate channel, output in nnU-Net naming
convention: {case_id}_0000.tif, {case_id}_0001.tif, etc.

Each channel is normalized independently (zero-mean, unit-variance).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import tifffile


ENERGY_ORDER = ["53keV", "54keV", "70keV", "88keV"]


def discover_energy_volumes(input_dir: Path) -> list[tuple[str, Path]]:
    """Find energy volumes in the input directory, sorted by energy order.

    Looks for files matching common patterns: {energy}.tif, {energy}.tiff,
    or subdirectories containing slice images.
    """
    volumes = []

    for tif_path in sorted(input_dir.glob("*.tif*")):
        stem = tif_path.stem.lower()
        for energy in ENERGY_ORDER:
            if energy.lower() in stem:
                volumes.append((energy, tif_path))
                break

    energy_index = {e: i for i, e in enumerate(ENERGY_ORDER)}
    volumes.sort(key=lambda x: energy_index.get(x[0], 999))
    return volumes


def load_volume(path: Path) -> np.ndarray:
    """Load a 3D TIFF volume."""
    data = tifffile.imread(str(path))
    if data.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {data.shape} from {path}")
    return data


def normalize_channel(data: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-variance normalization per channel."""
    data = data.astype(np.float32)
    mean = data.mean()
    std = data.std()
    if std < 1e-8:
        return data - mean
    return (data - mean) / std


def verify_dimensions(volumes: dict[str, np.ndarray]):
    """Verify all volumes have identical spatial dimensions."""
    shapes = {name: vol.shape for name, vol in volumes.items()}
    reference_name = next(iter(shapes))
    reference_shape = shapes[reference_name]

    for name, shape in shapes.items():
        if shape != reference_shape:
            raise ValueError(
                f"Dimension mismatch: {name} has shape {shape}, "
                f"but {reference_name} has shape {reference_shape}. "
                f"Registration may be needed."
            )


def report_statistics(name: str, data: np.ndarray, normalized: np.ndarray):
    """Print per-channel statistics before and after normalization."""
    print(f"  {name}:")
    print(f"    Raw:        mean={data.mean():.2f}, std={data.std():.2f}, "
          f"min={data.min():.2f}, max={data.max():.2f}")
    print(f"    Normalized: mean={normalized.mean():.4f}, std={normalized.std():.4f}, "
          f"min={normalized.min():.2f}, max={normalized.max():.2f}")


def main():
    parser = argparse.ArgumentParser(
        description="Stack multi-energy CT volumes as separate nnU-Net input channels"
    )
    parser.add_argument(
        "--input-dir", type=Path, required=True,
        help="Directory containing multi-energy volumes (e.g., 53keV.tif, 88keV.tif)",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True,
        help="Output directory for nnU-Net-format channel files",
    )
    parser.add_argument(
        "--case-id", type=str, required=True,
        help="Case identifier (e.g., fragment_006)",
    )
    parser.add_argument(
        "--no-normalize", action="store_true",
        help="Skip normalization (use raw values)",
    )
    args = parser.parse_args()

    if not args.input_dir.exists():
        print(f"ERROR: Input directory not found: {args.input_dir}")
        sys.exit(1)

    energy_volumes = discover_energy_volumes(args.input_dir)
    if not energy_volumes:
        print(f"ERROR: No energy volumes found in {args.input_dir}")
        print(f"Expected TIFF files with energy labels (e.g., 53keV.tif, 88keV.tif)")
        sys.exit(1)

    print(f"Found {len(energy_volumes)} energy channels:")
    for energy, path in energy_volumes:
        print(f"  {energy}: {path.name}")

    loaded = {}
    for energy, path in energy_volumes:
        print(f"\nLoading {energy}: {path}")
        loaded[energy] = load_volume(path)
        print(f"  Shape: {loaded[energy].shape}, dtype: {loaded[energy].dtype}")

    print("\nVerifying spatial dimensions...")
    verify_dimensions(loaded)
    ref_shape = next(iter(loaded.values())).shape
    print(f"  All channels: {ref_shape}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("\nChannel statistics:")
    for ch_idx, (energy, _) in enumerate(energy_volumes):
        raw_data = loaded[energy]

        if args.no_normalize:
            out_data = raw_data.astype(np.float32)
        else:
            out_data = normalize_channel(raw_data)

        report_statistics(energy, raw_data, out_data)

        out_filename = f"{args.case_id}_{ch_idx:04d}.tif"
        out_path = args.output_dir / out_filename
        tifffile.imwrite(str(out_path), out_data)
        print(f"    -> {out_path}")

    print(f"\nWrote {len(energy_volumes)} channel files to {args.output_dir}")
    print("Channel mapping:")
    for ch_idx, (energy, _) in enumerate(energy_volumes):
        print(f"  Channel {ch_idx} ({args.case_id}_{ch_idx:04d}.tif): {energy}")

    print("\nDone.")


if __name__ == "__main__":
    main()
