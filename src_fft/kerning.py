# Pipeline: FFT Features (src_fft/) — See PIPELINES.md
"""Kerning (letter stroke spacing) periodicity detection via spectral analysis.

EXPERIMENTAL — This module tests the hypothesis that ancient text on papyrus
produces detectable periodic patterns in the 2–4 mm spatial frequency band,
corresponding to typical letter stroke spacing. If the hypothesis holds,
spectral energy in this band can serve as a "text likelihood" feature for
downstream segmentation.

The approach:
1. Convert a physical spacing range (mm) to normalized frequency using known
   voxel spacing (e.g., 7.91 um per voxel).
2. Compute per-patch spectral energy within that frequency band.
3. Output a 2D heatmap indicating regions with strong periodicity consistent
   with text kerning.
"""

import argparse
import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray
import tifffile
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src_fft.fft_analysis import _to_float32, power_spectrum_2d

logger = logging.getLogger(__name__)


def mm_to_normalized_freq(
    spacing_mm: float,
    voxel_size_um: float,
    image_size_px: int,
) -> float:
    """Convert a physical spacing (mm) to normalized frequency (0–0.5).

    Parameters
    ----------
    spacing_mm : float
        Physical spacing in millimeters.
    voxel_size_um : float
        Size of one voxel in micrometers.
    image_size_px : int
        Image dimension in pixels (used for normalization).

    Returns
    -------
    float
        Normalized frequency (cycles per pixel, 0–0.5 range).
    """
    spacing_um = spacing_mm * 1000.0
    spacing_px = spacing_um / voxel_size_um
    freq_px = 1.0 / spacing_px
    return freq_px


def kerning_freq_band(
    stroke_spacing_mm: Tuple[float, float],
    voxel_size_um: float,
    image_size_px: int,
) -> Tuple[float, float]:
    """Compute the normalized frequency band for kerning detection.

    Parameters
    ----------
    stroke_spacing_mm : tuple of float
        (min_spacing, max_spacing) in mm. Typical text: (2.0, 4.0).
    voxel_size_um : float
        Voxel size in micrometers.
    image_size_px : int
        Image dimension in pixels.

    Returns
    -------
    tuple of float
        (freq_low, freq_high) in normalized frequency. Note: larger spatial
        spacing maps to *lower* frequency, so the bounds are inverted.
    """
    f_high = mm_to_normalized_freq(stroke_spacing_mm[0], voxel_size_um, image_size_px)
    f_low = mm_to_normalized_freq(stroke_spacing_mm[1], voxel_size_um, image_size_px)
    return (min(f_low, f_high), max(f_low, f_high))


def spectral_energy_in_band(
    ps_2d: NDArray,
    freq_low: float,
    freq_high: float,
) -> float:
    """Compute total spectral energy within a frequency band.

    Parameters
    ----------
    ps_2d : NDArray
        2D power spectrum (H, W), centered.
    freq_low : float
        Lower bound of normalized frequency band.
    freq_high : float
        Upper bound of normalized frequency band.

    Returns
    -------
    float
        Sum of power in the annular ring between freq_low and freq_high.
    """
    h, w = ps_2d.shape
    cy, cx = h // 2, w // 2
    max_dim = max(h, w)

    y, x = np.ogrid[:h, :w]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(np.float64) / max_dim

    band_mask = (r >= freq_low) & (r <= freq_high)
    return float(np.sum(ps_2d[band_mask]))


def compute_kerning_heatmap(
    volume: NDArray,
    voxel_size_um: float = 7.91,
    stroke_spacing_mm: Tuple[float, float] = (2.0, 4.0),
    patch_size: int = 64,
    stride: Optional[int] = None,
    slice_range: Optional[Tuple[int, int]] = None,
) -> NDArray:
    """Compute a 2D heatmap of spectral energy in the kerning frequency band.

    Divides the volume into spatial patches (in the H, W plane), averages
    across a range of depth slices, and computes per-patch spectral energy
    in the text-spacing frequency band.

    Parameters
    ----------
    volume : NDArray
        3D array (D, H, W).
    voxel_size_um : float
        Voxel size in micrometers.
    stroke_spacing_mm : tuple of float
        (min, max) letter spacing in mm.
    patch_size : int
        Side length of square patches for analysis.
    stride : int, optional
        Stride between patches. Defaults to ``patch_size`` (no overlap).
    slice_range : tuple of int, optional
        (start, end) slice indices to average over. Defaults to all slices.

    Returns
    -------
    NDArray
        2D heatmap, shape (n_patches_y, n_patches_x), float32. Higher values
        indicate stronger periodicity in the kerning frequency band.
    """
    if stride is None:
        stride = patch_size

    d, h, w = volume.shape
    if slice_range is None:
        slice_range = (0, d)
    s_start, s_end = slice_range

    freq_band = kerning_freq_band(stroke_spacing_mm, voxel_size_um, patch_size)
    logger.info(
        "Kerning frequency band: %.4f–%.4f (normalized) for %.1f–%.1f mm spacing at %.2f um/voxel",
        freq_band[0],
        freq_band[1],
        stroke_spacing_mm[0],
        stroke_spacing_mm[1],
        voxel_size_um,
    )

    ny = max(1, (h - patch_size) // stride + 1)
    nx = max(1, (w - patch_size) // stride + 1)
    heatmap = np.zeros((ny, nx), dtype=np.float64)
    n_slices = s_end - s_start

    for si in range(s_start, s_end):
        if (si - s_start) % 50 == 0:
            logger.info("Processing slice %d / %d", si - s_start, n_slices)
        sl = _to_float32(volume[si])
        for iy in range(ny):
            for ix in range(nx):
                y0 = iy * stride
                x0 = ix * stride
                patch = sl[y0 : y0 + patch_size, x0 : x0 + patch_size]
                if patch.shape != (patch_size, patch_size):
                    continue
                ps = power_spectrum_2d(patch, log_scale=False)
                energy = spectral_energy_in_band(ps, freq_band[0], freq_band[1])
                heatmap[iy, ix] += energy

    heatmap /= max(n_slices, 1)
    return heatmap.astype(np.float32)


def validate_kerning_hypothesis(
    heatmap: NDArray,
    text_mask: NDArray,
) -> dict:
    """Compare spectral energy between text and non-text regions.

    Parameters
    ----------
    heatmap : NDArray
        2D kerning heatmap (n_patches_y, n_patches_x).
    text_mask : NDArray
        Binary mask (same spatial grid as heatmap or will be resized),
        1 = text region, 0 = blank region.

    Returns
    -------
    dict
        Keys: ``text_mean``, ``blank_mean``, ``ratio`` (text/blank),
        ``t_statistic``, ``significant`` (ratio > 1.5).
    """
    from scipy.ndimage import zoom

    if text_mask.shape != heatmap.shape:
        zoom_factors = (
            heatmap.shape[0] / text_mask.shape[0],
            heatmap.shape[1] / text_mask.shape[1],
        )
        text_mask = zoom(text_mask.astype(np.float32), zoom_factors, order=0) > 0.5

    text_vals = heatmap[text_mask]
    blank_vals = heatmap[~text_mask]

    if len(text_vals) == 0 or len(blank_vals) == 0:
        logger.warning("Cannot validate: one region is empty.")
        return {
            "text_mean": float(np.mean(text_vals)) if len(text_vals) else 0.0,
            "blank_mean": float(np.mean(blank_vals)) if len(blank_vals) else 0.0,
            "ratio": 0.0,
            "t_statistic": 0.0,
            "significant": False,
        }

    text_mean = float(np.mean(text_vals))
    blank_mean = float(np.mean(blank_vals))
    ratio = text_mean / blank_mean if blank_mean > 0 else float("inf")

    pooled_std = np.sqrt(
        (np.var(text_vals) / len(text_vals)) + (np.var(blank_vals) / len(blank_vals))
    )
    t_stat = (text_mean - blank_mean) / pooled_std if pooled_std > 0 else 0.0

    logger.info(
        "Kerning validation: text=%.2f, blank=%.2f, ratio=%.2f, t=%.2f",
        text_mean,
        blank_mean,
        ratio,
        t_stat,
    )

    return {
        "text_mean": text_mean,
        "blank_mean": blank_mean,
        "ratio": ratio,
        "t_statistic": t_stat,
        "significant": ratio > 1.5 and t_stat > 2.0,
    }


def save_heatmap(
    heatmap: NDArray,
    output_path: Path,
    title: str = "Kerning Spectral Energy Heatmap",
) -> None:
    """Save the kerning heatmap as a PNG image.

    Parameters
    ----------
    heatmap : NDArray
        2D array (n_patches_y, n_patches_x).
    output_path : Path
        Destination file path.
    title : str
        Plot title.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    im = ax.imshow(heatmap, cmap="hot", origin="lower", aspect="auto")
    ax.set_title(title)
    ax.set_xlabel("Patch x-index")
    ax.set_ylabel("Patch y-index")
    fig.colorbar(im, ax=ax, label="Spectral energy in kerning band")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved heatmap: %s", output_path)


def main() -> None:
    """CLI entry point for kerning detection."""
    parser = argparse.ArgumentParser(
        description=(
            "Kerning (letter spacing) periodicity detection via spectral "
            "analysis. EXPERIMENTAL: tests whether text creates detectable "
            "frequency signatures."
        )
    )
    parser.add_argument("--input", required=True, help="Path to input TIFF volume.")
    parser.add_argument("--output", required=True, help="Path for output heatmap TIFF.")
    parser.add_argument(
        "--spacing-um",
        type=float,
        default=7.91,
        help="Voxel spacing in micrometers (default: 7.91).",
    )
    parser.add_argument(
        "--stroke-spacing-mm",
        default="2.0,4.0",
        help="Min,max letter spacing in mm (default: 2.0,4.0).",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=64,
        help="Patch side length in voxels (default: 64).",
    )
    parser.add_argument(
        "--text-mask",
        default=None,
        help="Optional text region mask TIFF for hypothesis validation.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    spacing = tuple(float(x) for x in args.stroke_spacing_mm.split(","))

    logger.info("Loading volume: %s", args.input)
    volume = tifffile.imread(args.input)
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {volume.shape}")

    logger.info("Computing kerning heatmap...")
    heatmap = compute_kerning_heatmap(
        volume,
        voxel_size_um=args.spacing_um,
        stroke_spacing_mm=spacing,
        patch_size=args.patch_size,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(output_path), heatmap)
    logger.info("Saved heatmap TIFF: %s", output_path)

    vis_path = output_path.with_suffix(".png")
    save_heatmap(heatmap, vis_path)

    if args.text_mask is not None:
        logger.info("Loading text mask: %s", args.text_mask)
        mask = tifffile.imread(args.text_mask)
        if mask.ndim == 3:
            mask = mask.max(axis=0)
        results = validate_kerning_hypothesis(heatmap, mask > 0)
        logger.info("Validation results: %s", results)
        if results["significant"]:
            logger.info("HYPOTHESIS SUPPORTED: text regions show elevated kerning-band energy.")
        else:
            logger.info("HYPOTHESIS NOT SUPPORTED at current settings.")


if __name__ == "__main__":
    main()
