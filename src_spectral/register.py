# Pipeline: Spectral (src_spectral/) — See PIPELINES.md
"""Rigid/affine registration for unaligned multi-energy CT volumes.

Uses SimpleITK with mutual information as the similarity metric, which is
appropriate for multi-modal and multi-energy registration where intensity
relationships are not linear.

Fragments 5-6 are pre-aligned between energies. This module is primarily
needed for Fragments 1-4.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import tifffile


def load_volume(path: Path) -> sitk.Image:
    """Load a 3D TIFF volume and convert to SimpleITK Image."""
    data = tifffile.imread(str(path))
    if data.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {data.shape}")
    image = sitk.GetImageFromArray(data.astype(np.float32))
    image.SetSpacing([1.0, 1.0, 1.0])
    image.SetOrigin([0.0, 0.0, 0.0])
    return image


def save_volume(image: sitk.Image, path: Path):
    """Save a SimpleITK Image as a 3D TIFF."""
    data = sitk.GetArrayFromImage(image)
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(path), data)


def setup_registration(
    fixed: sitk.Image,
    moving: sitk.Image,
    transform_type: str = "rigid",
) -> sitk.ImageRegistrationMethod:
    """Configure the SimpleITK registration method with mutual information."""
    registration = sitk.ImageRegistrationMethod()

    registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=64)
    registration.SetMetricSamplingStrategy(registration.RANDOM)
    registration.SetMetricSamplingPercentage(0.05)

    registration.SetInterpolator(sitk.sitkLinear)

    if transform_type == "rigid":
        initial_transform = sitk.CenteredTransformInitializer(
            fixed,
            moving,
            sitk.Euler3DTransform(),
            sitk.CenteredTransformInitializerFilter.GEOMETRY,
        )
    elif transform_type == "affine":
        initial_transform = sitk.CenteredTransformInitializer(
            fixed,
            moving,
            sitk.AffineTransform(3),
            sitk.CenteredTransformInitializerFilter.GEOMETRY,
        )
    else:
        raise ValueError(f"Unknown transform type: {transform_type}. Use 'rigid' or 'affine'.")

    registration.SetInitialTransform(initial_transform, inPlace=False)

    registration.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0,
        minStep=0.001,
        numberOfIterations=500,
        gradientMagnitudeTolerance=1e-8,
    )
    registration.SetOptimizerScalesFromPhysicalShift()

    registration.SetShrinkFactorsPerLevel(shrinkFactors=[8, 4, 2, 1])
    registration.SetSmoothingSigmasPerLevel(smoothingSigmas=[4, 2, 1, 0])
    registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    return registration


class RegistrationCallback:
    """Track and print registration progress."""

    def __init__(self):
        self.iteration_count = 0
        self.metric_values = []

    def __call__(self, registration_method: sitk.ImageRegistrationMethod):
        self.iteration_count += 1
        metric = registration_method.GetMetricValue()
        self.metric_values.append(metric)
        if self.iteration_count % 50 == 0:
            level = registration_method.GetCurrentLevel()
            print(f"  Level {level}, Iter {self.iteration_count}: MI = {metric:.6f}")


def register_volumes(
    fixed: sitk.Image,
    moving: sitk.Image,
    transform_type: str = "rigid",
) -> tuple[sitk.Transform, dict]:
    """Register moving volume to fixed volume.

    Returns the final transform and a dict of quality metrics.
    """
    registration = setup_registration(fixed, moving, transform_type)

    callback = RegistrationCallback()
    registration.AddCommand(sitk.sitkIterationEvent, lambda: callback(registration))

    print(f"Starting {transform_type} registration...")
    t0 = time.time()
    final_transform = registration.Execute(fixed, moving)
    elapsed = time.time() - t0

    metrics = {
        "final_metric_value": registration.GetMetricValue(),
        "optimizer_stop_condition": registration.GetOptimizerStopConditionDescription(),
        "iterations": callback.iteration_count,
        "elapsed_seconds": elapsed,
        "transform_type": transform_type,
    }

    if transform_type == "rigid":
        params = final_transform.GetParameters()
        metrics["rotation_rad"] = list(params[:3])
        metrics["translation_voxels"] = list(params[3:6])
    elif transform_type == "affine":
        params = final_transform.GetParameters()
        metrics["affine_matrix"] = list(params[:9])
        metrics["translation_voxels"] = list(params[9:12])

    return final_transform, metrics


def apply_transform(
    fixed: sitk.Image,
    moving: sitk.Image,
    transform: sitk.Transform,
) -> sitk.Image:
    """Resample moving volume into fixed volume's space using the given transform."""
    return sitk.Resample(
        moving,
        fixed,
        transform,
        sitk.sitkLinear,
        0.0,
        moving.GetPixelID(),
    )


def print_metrics(metrics: dict):
    print(f"\nRegistration results ({metrics['transform_type']}):")
    print(f"  Final MI value:    {metrics['final_metric_value']:.6f}")
    print(f"  Iterations:        {metrics['iterations']}")
    print(f"  Elapsed:           {metrics['elapsed_seconds']:.1f}s")
    print(f"  Stop condition:    {metrics['optimizer_stop_condition']}")

    if "rotation_rad" in metrics:
        rot = metrics["rotation_rad"]
        rot_deg = [np.degrees(r) for r in rot]
        print(f"  Rotation (deg):    [{rot_deg[0]:.3f}, {rot_deg[1]:.3f}, {rot_deg[2]:.3f}]")

    if "translation_voxels" in metrics:
        t = metrics["translation_voxels"]
        print(f"  Translation (vox): [{t[0]:.2f}, {t[1]:.2f}, {t[2]:.2f}]")


def main():
    parser = argparse.ArgumentParser(
        description="Register multi-energy CT volumes using rigid or affine transforms"
    )
    parser.add_argument(
        "--reference", type=Path, required=True,
        help="Reference (fixed) volume, e.g., 88keV.tif",
    )
    parser.add_argument(
        "--moving", type=Path, required=True,
        help="Moving volume to align, e.g., 54keV.tif",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Output path for the registered volume",
    )
    parser.add_argument(
        "--transform", type=str, default="rigid", choices=["rigid", "affine"],
        help="Transform type (default: rigid)",
    )
    args = parser.parse_args()

    if not args.reference.exists():
        print(f"ERROR: Reference volume not found: {args.reference}")
        sys.exit(1)
    if not args.moving.exists():
        print(f"ERROR: Moving volume not found: {args.moving}")
        sys.exit(1)

    print(f"Loading reference: {args.reference}")
    fixed = load_volume(args.reference)
    print(f"  Shape: {fixed.GetSize()}")

    print(f"Loading moving: {args.moving}")
    moving = load_volume(args.moving)
    print(f"  Shape: {moving.GetSize()}")

    transform, metrics = register_volumes(fixed, moving, args.transform)
    print_metrics(metrics)

    print(f"\nResampling to reference space...")
    registered = apply_transform(fixed, moving, transform)

    print(f"Saving registered volume: {args.output}")
    save_volume(registered, args.output)
    print("Done.")


if __name__ == "__main__":
    main()
