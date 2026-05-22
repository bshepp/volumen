# FFT Feature Pipeline (`src_fft/`)

Spectral analysis pipeline for the Vesuvius Challenge surface detection task. Extracts frequency-domain features from micro-CT volumes to supplement raw CT intensity for downstream segmentation (nnU-Net).

## Why FFT on CT Data?

### The Fourier Slice Theorem

The **Projection-Slice Theorem** (also called the Fourier Slice Theorem) establishes a deep connection between CT reconstruction and Fourier analysis: a 1D projection of an object at angle θ corresponds to a slice through the 2D Fourier transform of that object at the same angle. CT reconstruction algorithms (filtered back-projection, iterative methods) are fundamentally operating in frequency space.

This means that frequency-domain analysis of reconstructed CT volumes can reveal structural information that is difficult to see in the spatial domain — periodic textures, directional structures, and characteristic spatial scales all produce distinct signatures in the power spectrum.

**References:**
- [Projection-Slice Theorem (Wikipedia)](https://en.wikipedia.org/wiki/Projection-slice_theorem)
- [Radon Transform (Wikipedia)](https://en.wikipedia.org/wiki/Radon_transform)

### Papyrus Fiber Structure

Papyrus sheets are manufactured from thin strips of the *Cyperus papyrus* plant, laid in two perpendicular layers (horizontal + vertical) and pressed together. This construction creates:

1. **Directional periodicity** — The parallel plant strips produce strong frequency peaks along two orthogonal axes in the power spectrum.
2. **Characteristic spatial frequency** — The strip width and spacing define a specific frequency band that is consistent across a scroll.
3. **Background texture** — From the perspective of ink/text detection, the fiber structure is a structured background that can be characterized and removed.

### The Residuals Methodology

The core idea: **characterize what you know (fibers), remove it, and study what remains**.

1. **Characterize** — Identify the frequency signature of papyrus fibers via power spectrum analysis and radial profiling.
2. **Filter** — Build notch filters targeting the fiber frequency bands and apply them to suppress fiber texture.
3. **Extract** — The residual (original minus fiber texture) enhances features that are *not* fibers — ink, surface topology, damage, and other signals of interest.

This is analogous to background subtraction in image processing, but operating in the frequency domain where the structured background (fibers) has a compact, well-defined representation.

### Kerning Detection (Experimental)

**Hypothesis:** Ancient text written on papyrus produces weak but detectable periodic patterns in the 2–4 mm spatial frequency band, corresponding to typical letter stroke spacing (kerning). If true, spectral energy in this band could serve as a "text likelihood" prior for the segmentation model.

This is speculative and requires validation against known text regions. The `kerning.py` module includes a validation function that compares spectral energy between text and blank regions given a ground-truth text mask.

## Pipeline Architecture

```
Raw CT Volume (.tif)
        │
        ├──► fft_analysis.py     → Power spectrum, radial profile, peak detection
        │
        ├──► fiber_filter.py     → Fiber characterization → Notch filter → Residual volume
        │
        ├──► kerning.py          → Spectral energy heatmap in kerning band (experimental)
        │
        └──► feature_extractor.py → Multi-channel feature volume:
                │                     Ch 0: fiber-removed residual
                │                     Ch 1: kerning spectral energy
                │                     Ch 2: gradient magnitude of residual
                │
                └──► convert_dataset.py → nnU-Net Dataset014_VesuviusFFT
                                            Ch 0: raw CT
                                            Ch 1: fiber residual
                                            Ch 2: kerning heatmap
                                            Ch 3: residual gradient
```

## Step-by-Step Usage

### 1. Analyze a Volume

Compute the power spectrum, radial profile, and detect dominant frequency peaks:

```bash
python -m src_fft.fft_analysis \
    --input /path/to/volume.tif \
    --output-dir /path/to/analysis \
    --slice-idx 160 \
    --patch-size 128
```

Outputs: `power_spectrum_2d.png`, `radial_profile.png`, `power_spectrum_3d_center.png`

### 2. Characterize and Remove Fiber Texture

Identify fiber frequencies and apply notch filtering:

```bash
python -m src_fft.fiber_filter \
    --input /path/to/volume.tif \
    --output /path/to/residual.tif \
    --fiber-freq-range 0.05,0.15 \
    --notch-width 0.02 \
    --visualize
```

The `--visualize` flag saves before/after power spectra and the notch filter shape.

To auto-detect fiber frequencies, the script runs `characterize_fibers()` internally and reports consensus peaks before filtering.

### 3. Kerning Detection (Experimental)

Compute a text-likelihood heatmap based on spectral energy in the letter-spacing band:

```bash
python -m src_fft.kerning \
    --input /path/to/volume.tif \
    --output /path/to/heatmap.tif \
    --spacing-um 7.91 \
    --stroke-spacing-mm 2.0,4.0 \
    --patch-size 64
```

To validate against known text regions:

```bash
python -m src_fft.kerning \
    --input /path/to/volume.tif \
    --output /path/to/heatmap.tif \
    --spacing-um 7.91 \
    --text-mask /path/to/text_mask.tif
```

### 4. Extract All Features

Run the full feature extraction pipeline (fiber filtering + kerning + gradient):

```bash
python -m src_fft.feature_extractor \
    --input /path/to/volume.tif \
    --output-dir /path/to/features \
    --spacing-um 7.91 \
    --sample-id 12345
```

Outputs per sample:
- `{sample_id}_fiber_residual.tif`
- `{sample_id}_kerning_energy.tif`
- `{sample_id}_residual_gradient.tif`

### 5. Create nnU-Net Dataset

Combine raw CT with FFT features into a multi-channel nnU-Net dataset:

```bash
python -m src_fft.convert_dataset \
    --raw-dir /path/to/train_images \
    --features-dir /path/to/fft_features \
    --labels-dir /path/to/train_labels \
    --output-dir /path/to/nnUNet_raw/Dataset014_VesuviusFFT \
    --spacing 7.91
```

This creates `Dataset014_VesuviusFFT` with 4 input channels. Then proceed with standard nnU-Net training:

```bash
nnUNetv2_plan_and_preprocess -d 014 --verify_dataset_integrity
nnUNetv2_train 014 3d_fullres all -tr nnUNetTrainer_200epochs --npz
```

## Feature Channels

| Channel | Name | Source | Description |
|---------|------|--------|-------------|
| 0 | Raw CT | Original data | Unmodified CT intensity |
| 1 | Fiber Residual | `fiber_filter.py` | Volume with fiber texture suppressed |
| 2 | Kerning Energy | `kerning.py` | Spectral energy in text-spacing frequency band |
| 3 | Residual Gradient | `feature_extractor.py` | 3D Sobel gradient magnitude of the residual |

## Dependencies

See `requirements.txt`. Key packages:
- `numpy`, `scipy` — FFT computation and signal processing
- `tifffile`, `imagecodecs` — 3D TIFF I/O
- `scikit-image` — Image processing utilities
- `matplotlib` — Visualization
- `nnunetv2` — Dataset format compatibility

## Pipeline Isolation

This pipeline is **fully independent** of all other pipelines (`src/`, `src_v2/`, `src_v3/`, `src_nnunet/`, `src_external/`, `src_spectral/`). No cross-pipeline imports. File duplication from other pipelines is intentional per project convention.
