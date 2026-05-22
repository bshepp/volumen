# Pipeline: FFT Features (src_fft/) — See PIPELINES.md
"""Papyrus fiber frequency characterization and directional notch filtering.

Papyrus sheets consist of two perpendicular layers of plant strips, creating
strong directional frequency peaks in the power spectrum. This module identifies
those peaks and builds notch filters to suppress fiber texture, leaving the
residual signal (ink, surface topology, other features).
"""

import argparse
import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter
import tifffile
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src_fft.fft_analysis import (
    _to_float32,
    fft_2d,
    power_spectrum_2d,
    radial_average,
    find_dominant_frequencies,
    save_radial_profile,
)

logger = logging.getLogger(__name__)


def build_gaussian_notch_filter(
    shape: Tuple[int, int],
    reject_freq: float,
    notch_width: float,
    orientation: Optional[float] = None,
    orientation_width: float = 15.0,
) -> NDArray:
    """Build a Gaussian notch (band-reject) filter in 2D frequency space.

    The filter attenuates frequencies near ``reject_freq`` (normalized,
    0–0.5). If ``orientation`` is given, the rejection is limited to a
    directional wedge around that angle.

    Parameters
    ----------
    shape : tuple of int
        (H, W) of the frequency-domain image.
    reject_freq : float
        Center of the rejection band, normalized frequency (0–0.5).
    notch_width : float
        Width (sigma) of the Gaussian rejection in normalized frequency units.
    orientation : float, optional
        Angle in degrees (0 = horizontal, 90 = vertical). If None, the notch
        is isotropic (full ring).
    orientation_width : float
        Angular width (sigma) in degrees for the directional gate.

    Returns
    -------
    NDArray
        Filter array of shape (H, W) with values in [0, 1]. Multiply with the
        centered FFT to apply.
    """
    h, w = shape
    cy, cx = h // 2, w // 2
    max_dim = max(h, w)

    y, x = np.mgrid[:h, :w]
    y = y.astype(np.float64) - cy
    x = x.astype(np.float64) - cx

    r = np.sqrt(x**2 + y**2) / max_dim
    radial_reject = np.exp(-0.5 * ((r - reject_freq) / notch_width) ** 2)

    if orientation is not None:
        theta = np.degrees(np.arctan2(y, x)) % 180
        orient_norm = orientation % 180
        angle_diff = np.minimum(
            np.abs(theta - orient_norm),
            180.0 - np.abs(theta - orient_norm),
        )
        angular_gate = np.exp(-0.5 * (angle_diff / orientation_width) ** 2)
        radial_reject *= angular_gate

    filt = 1.0 - radial_reject
    return filt.astype(np.float32)


def build_fiber_notch_filter(
    shape: Tuple[int, int],
    fiber_freq_range: Tuple[float, float] = (0.05, 0.15),
    notch_width: float = 0.02,
    n_bands: int = 5,
) -> NDArray:
    """Build a composite notch filter targeting papyrus fiber frequencies.

    Creates multiple overlapping Gaussian notch bands spanning the given
    frequency range, applied isotropically (both perpendicular fiber
    directions are suppressed).

    Parameters
    ----------
    shape : tuple of int
        (H, W) of the frequency-domain image.
    fiber_freq_range : tuple of float
        (low, high) normalized frequency range for fibers.
    notch_width : float
        Width (sigma) of each individual notch band.
    n_bands : int
        Number of notch bands to space across the range.

    Returns
    -------
    NDArray
        Composite filter, shape (H, W), values in [0, 1].
    """
    combined = np.ones(shape, dtype=np.float32)
    centers = np.linspace(fiber_freq_range[0], fiber_freq_range[1], n_bands)
    for fc in centers:
        band = build_gaussian_notch_filter(shape, fc, notch_width)
        combined *= band
    return combined


def apply_notch_filter_slice(
    slice_2d: NDArray,
    notch_filter: NDArray,
) -> NDArray:
    """Apply a frequency-domain notch filter to a single 2D slice.

    Parameters
    ----------
    slice_2d : NDArray
        Input 2D slice (H, W).
    notch_filter : NDArray
        Filter in frequency domain, shape (H, W), values in [0, 1].

    Returns
    -------
    NDArray
        Filtered slice, same dtype as input, shape (H, W).
    """
    data = _to_float32(slice_2d)
    F = np.fft.fftshift(np.fft.fft2(data))
    F_filtered = F * notch_filter
    result = np.real(np.fft.ifft2(np.fft.ifftshift(F_filtered)))
    return result.astype(np.float32)


def filter_volume(
    volume: NDArray,
    fiber_freq_range: Tuple[float, float] = (0.05, 0.15),
    notch_width: float = 0.02,
    n_bands: int = 5,
) -> Tuple[NDArray, NDArray]:
    """Apply fiber notch filtering to every slice of a 3D volume.

    Parameters
    ----------
    volume : NDArray
        3D array (D, H, W).
    fiber_freq_range : tuple of float
        (low, high) normalized frequency range for fibers.
    notch_width : float
        Width of each notch band.
    n_bands : int
        Number of bands in the composite filter.

    Returns
    -------
    residual : NDArray
        Fiber-removed residual volume, float32, shape (D, H, W).
    notch_filter : NDArray
        The 2D notch filter that was applied, shape (H, W).
    """
    d, h, w = volume.shape
    notch = build_fiber_notch_filter((h, w), fiber_freq_range, notch_width, n_bands)
    residual = np.empty((d, h, w), dtype=np.float32)

    for i in range(d):
        if i % 50 == 0:
            logger.info("Filtering slice %d / %d", i, d)
        residual[i] = apply_notch_filter_slice(volume[i], notch)

    return residual, notch


def characterize_fibers(
    volume: NDArray,
    n_sample_slices: int = 10,
    min_prominence: float = 0.1,
) -> dict:
    """Analyze a volume to detect and report fiber frequency signatures.

    Samples multiple slices, computes their radial power profiles, and
    identifies consistent frequency peaks that correspond to fiber texture.

    Parameters
    ----------
    volume : NDArray
        3D array (D, H, W).
    n_sample_slices : int
        Number of evenly spaced slices to sample.
    min_prominence : float
        Peak prominence threshold.

    Returns
    -------
    dict
        Keys: ``slice_indices``, ``all_peaks`` (list of arrays),
        ``consensus_peaks`` (frequencies appearing in >50% of slices),
        ``suggested_range`` (low, high tuple for notch filtering).
    """
    d = volume.shape[0]
    indices = np.linspace(0, d - 1, n_sample_slices, dtype=int)

    all_peak_freqs = []
    all_profiles = []

    for idx in indices:
        ps = power_spectrum_2d(volume[idx], log_scale=True)
        freqs, profile = radial_average(ps)
        pf, _ = find_dominant_frequencies(freqs, profile, min_prominence=min_prominence)
        all_peak_freqs.append(pf)
        all_profiles.append(profile)

    flat_peaks = np.concatenate(all_peak_freqs) if all_peak_freqs else np.array([])
    if len(flat_peaks) == 0:
        logger.warning("No frequency peaks detected in sampled slices.")
        return {
            "slice_indices": indices,
            "all_peaks": all_peak_freqs,
            "consensus_peaks": np.array([]),
            "suggested_range": (0.05, 0.15),
        }

    freq_bins = np.linspace(0, 0.5, 100)
    hist, _ = np.histogram(flat_peaks, bins=freq_bins)
    threshold = n_sample_slices * 0.5
    consensus_bin_mask = hist >= threshold
    consensus_centers = 0.5 * (freq_bins[:-1] + freq_bins[1:])
    consensus_peaks = consensus_centers[consensus_bin_mask]

    if len(consensus_peaks) > 0:
        suggested = (float(consensus_peaks.min() - 0.02), float(consensus_peaks.max() + 0.02))
        suggested = (max(0.0, suggested[0]), min(0.5, suggested[1]))
    else:
        suggested = (0.05, 0.15)

    logger.info(
        "Fiber characterization: %d consensus peaks, suggested range %.3f–%.3f",
        len(consensus_peaks),
        suggested[0],
        suggested[1],
    )

    return {
        "slice_indices": indices,
        "all_peaks": all_peak_freqs,
        "consensus_peaks": consensus_peaks,
        "suggested_range": suggested,
    }


def visualize_filter(
    notch_filter: NDArray,
    output_path: Path,
    title: str = "Notch Filter (Frequency Domain)",
) -> None:
    """Save a visualization of the notch filter.

    Parameters
    ----------
    notch_filter : NDArray
        2D filter array (H, W), values in [0, 1].
    output_path : Path
        Destination file path.
    title : str
        Plot title.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    ax.imshow(notch_filter, cmap="gray", vmin=0, vmax=1, origin="lower")
    ax.set_title(title)
    ax.set_xlabel("Frequency (x)")
    ax.set_ylabel("Frequency (y)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved filter visualization: %s", output_path)


def main() -> None:
    """CLI entry point for fiber filtering."""
    parser = argparse.ArgumentParser(
        description="Papyrus fiber frequency filtering on a 3D CT volume."
    )
    parser.add_argument("--input", required=True, help="Path to input TIFF volume.")
    parser.add_argument("--output", required=True, help="Path for output residual TIFF.")
    parser.add_argument(
        "--fiber-freq-range",
        default="0.05,0.15",
        help="Low,high normalized frequency range for fibers (default: 0.05,0.15).",
    )
    parser.add_argument(
        "--notch-width",
        type=float,
        default=0.02,
        help="Notch band width (sigma) in normalized frequency (default: 0.02).",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Save filter and spectrum visualizations alongside output.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    freq_lo, freq_hi = [float(x) for x in args.fiber_freq_range.split(",")]

    logger.info("Loading volume: %s", args.input)
    volume = tifffile.imread(args.input)
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {volume.shape}")

    logger.info("Characterizing fiber frequencies...")
    char = characterize_fibers(volume)
    logger.info("Consensus peaks: %s", char["consensus_peaks"])
    logger.info("Suggested range: %s", char["suggested_range"])

    logger.info("Applying notch filter (range %.3f–%.3f, width %.3f)", freq_lo, freq_hi, args.notch_width)
    residual, notch = filter_volume(volume, (freq_lo, freq_hi), args.notch_width)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(output_path), residual)
    logger.info("Saved residual volume: %s", output_path)

    if args.visualize:
        vis_dir = output_path.parent / "fiber_filter_vis"
        vis_dir.mkdir(parents=True, exist_ok=True)
        visualize_filter(notch, vis_dir / "notch_filter.png")

        mid = volume.shape[0] // 2
        ps_before = power_spectrum_2d(volume[mid], log_scale=True)
        ps_after = power_spectrum_2d(residual[mid], log_scale=True)

        from src_fft.fft_analysis import save_power_spectrum_image

        save_power_spectrum_image(ps_before, vis_dir / "spectrum_before.png", "Before filtering")
        save_power_spectrum_image(ps_after, vis_dir / "spectrum_after.png", "After filtering")

        freqs_b, prof_b = radial_average(ps_before)
        freqs_a, prof_a = radial_average(ps_after)

        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(freqs_b, prof_b, label="Before", alpha=0.7)
        ax.plot(freqs_a, prof_a, label="After", alpha=0.7)
        ax.set_xlabel("Normalized frequency")
        ax.set_ylabel("Power (log-scaled)")
        ax.set_title("Radial Profile: Before vs After Fiber Filtering")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(vis_dir / "radial_comparison.png", dpi=150)
        plt.close(fig)
        logger.info("Saved visualizations to %s", vis_dir)


if __name__ == "__main__":
    main()
