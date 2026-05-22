# Pipeline: FFT Features (src_fft/) — See PIPELINES.md
"""Full FFT feature extraction pipeline.

Takes a raw 3D CT volume and produces a multi-channel feature volume:
  - Channel 0: fiber-removed residual (from fiber_filter)
  - Channel 1: local spectral energy in kerning band (from kerning)
  - Channel 2: gradient magnitude of residual

Each output channel has the same spatial dimensions as the input. The features
are designed to be concatenated with raw CT as additional input channels for
nnU-Net (see convert_dataset.py).
"""

import argparse
import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import sobel, zoom
import tifffile

from src_fft.fft_analysis import _to_float32
from src_fft.fiber_filter import filter_volume, characterize_fibers
from src_fft.kerning import compute_kerning_heatmap

logger = logging.getLogger(__name__)

N_FEATURE_CHANNELS = 3


def gradient_magnitude(volume: NDArray) -> NDArray:
    """Compute gradient magnitude of a 3D volume using Sobel filters.

    Parameters
    ----------
    volume : NDArray
        3D float32 array (D, H, W).

    Returns
    -------
    NDArray
        Gradient magnitude, same shape, float32.
    """
    gx = sobel(volume, axis=2).astype(np.float64)
    gy = sobel(volume, axis=1).astype(np.float64)
    gz = sobel(volume, axis=0).astype(np.float64)
    mag = np.sqrt(gx**2 + gy**2 + gz**2)
    return mag.astype(np.float32)


def upscale_heatmap_to_volume(
    heatmap: NDArray,
    target_shape: Tuple[int, int, int],
) -> NDArray:
    """Upscale a 2D patch-level heatmap to full 3D volume dimensions.

    The heatmap is a 2D (n_patches_y, n_patches_x) grid that gets bilinearly
    interpolated to (H, W) and then broadcast across the depth dimension.

    Parameters
    ----------
    heatmap : NDArray
        2D array from kerning analysis.
    target_shape : tuple of int
        (D, H, W) target volume dimensions.

    Returns
    -------
    NDArray
        3D array (D, H, W), float32.
    """
    d, h, w = target_shape
    hy, hx = heatmap.shape
    zoom_y = h / hy
    zoom_x = w / hx
    heatmap_full = zoom(heatmap.astype(np.float32), (zoom_y, zoom_x), order=1)

    if heatmap_full.shape != (h, w):
        heatmap_full = heatmap_full[:h, :w]

    return np.broadcast_to(heatmap_full[np.newaxis, :, :], (d, h, w)).copy()


def normalize_channel(vol: NDArray) -> NDArray:
    """Normalize a volume to [0, 1] range.

    Parameters
    ----------
    vol : NDArray
        Input volume.

    Returns
    -------
    NDArray
        Normalized float32 volume.
    """
    vmin, vmax = float(vol.min()), float(vol.max())
    if vmax - vmin < 1e-8:
        return np.zeros_like(vol, dtype=np.float32)
    return ((vol - vmin) / (vmax - vmin)).astype(np.float32)


def extract_features(
    volume: NDArray,
    voxel_size_um: float = 7.91,
    fiber_freq_range: Tuple[float, float] = (0.05, 0.15),
    notch_width: float = 0.02,
    stroke_spacing_mm: Tuple[float, float] = (2.0, 4.0),
    kerning_patch_size: int = 64,
    auto_detect_fibers: bool = True,
) -> NDArray:
    """Extract multi-channel FFT features from a raw CT volume.

    Parameters
    ----------
    volume : NDArray
        3D array (D, H, W), raw CT data.
    voxel_size_um : float
        Voxel size in micrometers.
    fiber_freq_range : tuple of float
        (low, high) normalized frequency range for fiber filtering.
    notch_width : float
        Notch filter bandwidth.
    stroke_spacing_mm : tuple of float
        (min, max) expected letter spacing for kerning detection.
    kerning_patch_size : int
        Patch size for kerning heatmap computation.
    auto_detect_fibers : bool
        If True, run fiber characterization to auto-tune the frequency range.

    Returns
    -------
    NDArray
        Feature volume of shape (N_FEATURE_CHANNELS, D, H, W), float32,
        each channel normalized to [0, 1].
    """
    volume = _to_float32(volume)
    d, h, w = volume.shape

    if auto_detect_fibers:
        logger.info("Auto-detecting fiber frequencies...")
        char = characterize_fibers(volume)
        if len(char["consensus_peaks"]) > 0:
            fiber_freq_range = char["suggested_range"]
            logger.info("Using auto-detected fiber range: %.3f–%.3f", *fiber_freq_range)

    logger.info("Computing fiber-removed residual...")
    residual, _ = filter_volume(volume, fiber_freq_range, notch_width)

    logger.info("Computing kerning heatmap...")
    heatmap = compute_kerning_heatmap(
        volume,
        voxel_size_um=voxel_size_um,
        stroke_spacing_mm=stroke_spacing_mm,
        patch_size=kerning_patch_size,
    )
    kerning_vol = upscale_heatmap_to_volume(heatmap, (d, h, w))

    logger.info("Computing gradient magnitude of residual...")
    grad = gradient_magnitude(residual)

    features = np.stack(
        [
            normalize_channel(residual),
            normalize_channel(kerning_vol),
            normalize_channel(grad),
        ],
        axis=0,
    )

    logger.info("Feature extraction complete: shape %s", features.shape)
    return features


def save_features(
    features: NDArray,
    output_dir: Path,
    sample_id: Optional[str] = None,
) -> None:
    """Save extracted features as individual TIFF files per channel.

    Parameters
    ----------
    features : NDArray
        (N_FEATURE_CHANNELS, D, H, W) feature volume.
    output_dir : Path
        Output directory.
    sample_id : str, optional
        Identifier for naming files. Defaults to "sample".
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = sample_id or "sample"

    channel_names = ["fiber_residual", "kerning_energy", "residual_gradient"]
    for ch_idx, name in enumerate(channel_names):
        path = output_dir / f"{prefix}_{name}.tif"
        tifffile.imwrite(str(path), features[ch_idx])
        logger.info("Saved channel %d (%s): %s", ch_idx, name, path)


def main() -> None:
    """CLI entry point for full FFT feature extraction."""
    parser = argparse.ArgumentParser(
        description="Extract multi-channel FFT features from a 3D CT volume."
    )
    parser.add_argument("--input", required=True, help="Path to input TIFF volume.")
    parser.add_argument(
        "--output-dir", required=True, help="Directory for feature outputs."
    )
    parser.add_argument(
        "--spacing-um",
        type=float,
        default=7.91,
        help="Voxel spacing in micrometers (default: 7.91).",
    )
    parser.add_argument(
        "--sample-id",
        default=None,
        help="Sample identifier for output filenames.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    logger.info("Loading volume: %s", args.input)
    volume = tifffile.imread(args.input)
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {volume.shape}")

    features = extract_features(volume, voxel_size_um=args.spacing_um)
    save_features(features, Path(args.output_dir), sample_id=args.sample_id)
    logger.info("Feature extraction pipeline complete.")


if __name__ == "__main__":
    main()
