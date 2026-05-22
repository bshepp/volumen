# Pipeline: FFT Features (src_fft/) — See PIPELINES.md
"""Core FFT operations for CT volume spectral analysis.

Provides 2D/3D FFT computation, power spectrum extraction, radial averaging,
and dominant frequency peak detection on micro-CT volume data.
"""

import argparse
import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.signal import find_peaks
import tifffile
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


def _to_float32(volume: NDArray) -> NDArray:
    """Normalize input to float32 in [0, 1].

    Parameters
    ----------
    volume : NDArray
        Input array, uint8 or float32.

    Returns
    -------
    NDArray
        Float32 array scaled to [0, 1].
    """
    if volume.dtype == np.uint8:
        return volume.astype(np.float32) / 255.0
    return volume.astype(np.float32)


def fft_2d(slice_2d: NDArray) -> NDArray:
    """Compute centered 2D FFT of a single slice.

    Parameters
    ----------
    slice_2d : NDArray
        2D array (H, W), uint8 or float32.

    Returns
    -------
    NDArray
        Complex-valued centered 2D FFT, shape (H, W).
    """
    data = _to_float32(slice_2d)
    return np.fft.fftshift(np.fft.fft2(data))


def fft_3d(volume: NDArray) -> NDArray:
    """Compute centered 3D FFT of a volume or patch.

    Parameters
    ----------
    volume : NDArray
        3D array (D, H, W), uint8 or float32.

    Returns
    -------
    NDArray
        Complex-valued centered 3D FFT, shape (D, H, W).
    """
    data = _to_float32(volume)
    return np.fft.fftshift(np.fft.fftn(data))


def power_spectrum_2d(slice_2d: NDArray, log_scale: bool = True) -> NDArray:
    """Compute 2D power spectrum (magnitude squared of FFT).

    Parameters
    ----------
    slice_2d : NDArray
        2D array (H, W).
    log_scale : bool
        If True, return log(1 + |F|^2) for better visualization.

    Returns
    -------
    NDArray
        Power spectrum, shape (H, W), float32.
    """
    F = fft_2d(slice_2d)
    ps = np.abs(F) ** 2
    if log_scale:
        ps = np.log1p(ps)
    return ps.astype(np.float32)


def power_spectrum_3d(volume: NDArray, log_scale: bool = True) -> NDArray:
    """Compute 3D power spectrum (magnitude squared of FFT).

    Parameters
    ----------
    volume : NDArray
        3D array (D, H, W).
    log_scale : bool
        If True, return log(1 + |F|^2).

    Returns
    -------
    NDArray
        Power spectrum, shape (D, H, W), float32.
    """
    F = fft_3d(volume)
    ps = np.abs(F) ** 2
    if log_scale:
        ps = np.log1p(ps)
    return ps.astype(np.float32)


def radial_average(ps_2d: NDArray) -> Tuple[NDArray, NDArray]:
    """Compute radial average of a 2D power spectrum.

    Bins pixel frequencies by their distance from the DC component and
    averages the power within each bin, yielding frequency-vs-power.

    Parameters
    ----------
    ps_2d : NDArray
        2D power spectrum (H, W). Can be linear or log-scaled.

    Returns
    -------
    freqs : NDArray
        Normalized frequency values (0 to 0.5), shape (N,).
    profile : NDArray
        Average power at each frequency bin, shape (N,).
    """
    h, w = ps_2d.shape
    cy, cx = h // 2, w // 2

    y, x = np.ogrid[:h, :w]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(np.int32)

    max_r = min(cy, cx)
    profile = np.zeros(max_r, dtype=np.float64)
    counts = np.zeros(max_r, dtype=np.float64)

    mask = r < max_r
    np.add.at(profile, r[mask], ps_2d[mask].astype(np.float64))
    np.add.at(counts, r[mask], 1.0)

    nonzero = counts > 0
    profile[nonzero] /= counts[nonzero]

    freqs = np.arange(max_r, dtype=np.float64) / (2.0 * max_r)
    return freqs.astype(np.float32), profile.astype(np.float32)


def find_dominant_frequencies(
    freqs: NDArray,
    profile: NDArray,
    min_prominence: float = 0.1,
    exclude_dc: bool = True,
) -> Tuple[NDArray, NDArray]:
    """Detect dominant frequency peaks in a radial power profile.

    Parameters
    ----------
    freqs : NDArray
        Frequency axis from ``radial_average``.
    profile : NDArray
        Power profile from ``radial_average``.
    min_prominence : float
        Minimum prominence for ``scipy.signal.find_peaks``.
    exclude_dc : bool
        If True, ignore the DC component (freq index 0).

    Returns
    -------
    peak_freqs : NDArray
        Frequencies of detected peaks.
    peak_powers : NDArray
        Power values at detected peaks.
    """
    start = 1 if exclude_dc else 0
    sub_profile = profile[start:]

    peaks, properties = find_peaks(sub_profile, prominence=min_prominence)
    peaks += start

    order = np.argsort(profile[peaks])[::-1]
    return freqs[peaks[order]], profile[peaks[order]]


def save_power_spectrum_image(
    ps_2d: NDArray,
    output_path: Path,
    title: str = "Power Spectrum",
) -> None:
    """Save a power spectrum as a PNG image.

    Parameters
    ----------
    ps_2d : NDArray
        2D power spectrum (H, W). Should be log-scaled for visual clarity.
    output_path : Path
        Destination file path.
    title : str
        Plot title.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    ax.imshow(ps_2d, cmap="inferno", origin="lower")
    ax.set_title(title)
    ax.set_xlabel("Frequency (x)")
    ax.set_ylabel("Frequency (y)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved power spectrum image: %s", output_path)


def save_radial_profile(
    freqs: NDArray,
    profile: NDArray,
    output_path: Path,
    peak_freqs: Optional[NDArray] = None,
    peak_powers: Optional[NDArray] = None,
    title: str = "Radial Power Profile",
) -> None:
    """Save a radial power profile plot as PNG.

    Parameters
    ----------
    freqs : NDArray
        Frequency axis.
    profile : NDArray
        Power profile.
    output_path : Path
        Destination file path.
    peak_freqs : NDArray, optional
        Frequencies of detected peaks (plotted as markers).
    peak_powers : NDArray, optional
        Power values at peaks.
    title : str
        Plot title.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    ax.plot(freqs, profile, linewidth=0.8, label="Radial average")
    if peak_freqs is not None and peak_powers is not None:
        ax.plot(peak_freqs, peak_powers, "rv", markersize=8, label="Peaks")
    ax.set_xlabel("Normalized frequency")
    ax.set_ylabel("Power (log-scaled)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved radial profile: %s", output_path)


def analyze_volume(
    volume: NDArray,
    slice_idx: Optional[int] = None,
    patch_size: int = 128,
    output_dir: Optional[Path] = None,
) -> dict:
    """Run full spectral analysis on a volume.

    Computes the 2D power spectrum for a representative slice, the radial
    average, and detects dominant frequency peaks. Optionally computes the
    3D power spectrum on a central patch.

    Parameters
    ----------
    volume : NDArray
        3D array (D, H, W).
    slice_idx : int, optional
        Slice index for 2D analysis. Defaults to the middle slice.
    patch_size : int
        Cube side length for 3D FFT analysis.
    output_dir : Path, optional
        If provided, save visualizations here.

    Returns
    -------
    dict
        Keys: ``freqs``, ``profile``, ``peak_freqs``, ``peak_powers``,
        ``power_spectrum_2d``.
    """
    d, h, w = volume.shape
    if slice_idx is None:
        slice_idx = d // 2

    logger.info("2D FFT analysis on slice %d of volume %s", slice_idx, volume.shape)
    ps2d = power_spectrum_2d(volume[slice_idx], log_scale=True)
    freqs, profile = radial_average(ps2d)
    peak_freqs, peak_powers = find_dominant_frequencies(freqs, profile)

    logger.info(
        "Detected %d dominant frequencies: %s",
        len(peak_freqs),
        np.array2string(peak_freqs, precision=4),
    )

    results = {
        "freqs": freqs,
        "profile": profile,
        "peak_freqs": peak_freqs,
        "peak_powers": peak_powers,
        "power_spectrum_2d": ps2d,
    }

    if patch_size > 0 and min(d, h, w) >= patch_size:
        cd, ch, cw = d // 2, h // 2, w // 2
        half = patch_size // 2
        patch = volume[
            cd - half : cd + half,
            ch - half : ch + half,
            cw - half : cw + half,
        ]
        logger.info("3D FFT on central patch %s", patch.shape)
        ps3d = power_spectrum_3d(patch, log_scale=True)
        results["power_spectrum_3d_center_slice"] = ps3d[patch_size // 2]

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        save_power_spectrum_image(
            ps2d,
            output_dir / "power_spectrum_2d.png",
            title=f"Power Spectrum (slice {slice_idx})",
        )
        save_radial_profile(
            freqs,
            profile,
            output_dir / "radial_profile.png",
            peak_freqs=peak_freqs,
            peak_powers=peak_powers,
        )
        if "power_spectrum_3d_center_slice" in results:
            save_power_spectrum_image(
                results["power_spectrum_3d_center_slice"],
                output_dir / "power_spectrum_3d_center.png",
                title="3D Power Spectrum (center slice)",
            )

    return results


def main() -> None:
    """CLI entry point for FFT analysis."""
    parser = argparse.ArgumentParser(
        description="Spectral analysis of a 3D CT volume."
    )
    parser.add_argument("--input", required=True, help="Path to input TIFF volume.")
    parser.add_argument(
        "--output-dir", required=True, help="Directory for analysis outputs."
    )
    parser.add_argument(
        "--slice-idx",
        type=int,
        default=None,
        help="Slice index for 2D analysis (default: middle).",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=128,
        help="Cube side for 3D patch analysis (default: 128).",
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

    results = analyze_volume(
        volume,
        slice_idx=args.slice_idx,
        patch_size=args.patch_size,
        output_dir=Path(args.output_dir),
    )

    logger.info(
        "Analysis complete. Dominant frequencies: %s",
        np.array2string(results["peak_freqs"], precision=4),
    )


if __name__ == "__main__":
    main()
