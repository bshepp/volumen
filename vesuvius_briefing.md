# Vesuvius Challenge: Data Sources, Sinogram-Domain Processing, and Research Briefing

## Context

Brian is competing in the Kaggle Vesuvius Ink Detection challenge (post-deadline, still scorable). He is transitioning from a custom multi-scale ensemble architecture (3 models with different scan window sizes + learned gating network) to **nnU-Net** as the primary backbone, while developing a parallel **spectral FFT pipeline** for feature extraction. His core research angle is **sinogram-domain processing** — working directly on raw projection data rather than reconstructed voxels. The competition rules permit outside data.

---

## 1. Available Scroll Data (Beyond Kaggle)

### 1.1 Open Data Repository

All Vesuvius Challenge data is available via S3:

- **Bucket:** `s3://vesuvius-challenge-open-data/`
- **Browsable:** [https://scrollprize.org/data](https://scrollprize.org/data)
- **Data Browser:** Unified sample index with filters for scrolls, fragments, segments, and curated datasets
- **Formats:** TIFF stacks (older scans) and OME-Zarr (newer scans, cloud-optimized with multi-resolution chunking)

### 1.2 Full Scrolls

| Scroll | Designation | Source | Notes |
|--------|-------------|--------|-------|
| Scroll 1 | PHerc. Paris 4 | Institut de France | **Competition scroll.** Has scanning artifact in middle of volume. Hardest to segment due to compressed layers. |
| Scroll 2 | PHerc. Paris 3 | Institut de France | Similar difficulty to Scroll 1. |
| Scroll 3 | PHerc. 332 | Biblioteca Nazionale di Napoli | Small "midollo" (marrow) — remainder from physical unwrapping. Scanned at full 3.24µm resolution due to small size. |
| Scroll 4 | PHerc. 1667 | Biblioteca Nazionale di Napoli | Similar to Scroll 3 in size. Fragment 5 comes from this scroll's 1987 Oslo-method unwrapping. |
| Scroll 5 | PHerc. 172 | Bodleian Library, Oxford | **Key opportunity:** Ink is directly visible in CT with unusually high contrast, suggesting higher-density ink composition. First scroll where ink appeared clearly before ML inference. |

**Scan parameters across scrolls:**
- Facilities: Diamond Light Source (I12 beamline) and ESRF (BM18 beamline)
- Voxel sizes: 2.4µm, 3.24µm, 7.91µm, ~9.2µm
- Energies: 53keV, 70keV, ~77keV, 88keV, 90keV, 105keV, ~110keV, 113keV
- Some scrolls have multiple scans at different resolutions/energies — **these multi-energy scans are directly relevant for spectral analysis**

**Recent ESRF high-res scans (2025):**
- Entire scroll at 9.4µm, 113keV (~287 GB)
- 3cm slab at 2.4µm, 77keV (~3.8 TB)
- These are OME-Zarr format, not TIFF stacks

### 1.3 Fragments (Ground Truth for Ink Detection)

Fragments are **critical for supervised training** because they have exposed ink surfaces with aligned infrared photography providing ground truth labels.

**DLS Fragments (2023) — Fragments 1-6:**
- Scanned at Diamond Light Source at 3.24µm
- Multiple energy levels (54keV and 88keV) per fragment
- **Note:** Fragments 1-4 are NOT pre-aligned between energy volumes; Fragments 5-6 ARE aligned
- Fragment 5 (PHerc. 1667 Cr 1 Fr 3) — from same scroll as Scroll 4
- Fragment 6 (PHerc. 51 Cr 4 Fr 8) — scanned at 4 different energy levels (53, 70, 88keV + 7.91µm)
- Each fragment includes: 3D X-ray volumes, multispectral photographs (RGB + IR), hand-labeled ink masks

**ESRF Fragments (2025) — 3 additional fragments:**
- Scanned May 2025 on BM18 beamline
- Phase-contrast helical CT at 2.2µm voxels
- Multiple sample-to-detector distances explored (relevant for phase retrieval)
- OME-Zarr format (six-level multiscale)
- Fragments: PHerc. 500P2, PHerc. 343P, PHerc. 9B
- **Preliminary ink detection already working:** TimeSformer models picking up discrete strokes in the 2.2µm volumes of 343P and 500P2

### 1.4 Campfire Scroll Proxy

Stephen Parsons created a modern control scroll:
- Written on real papyrus with both **carbon ink** (low CT contrast — same problem as Herculaneum scrolls) and **iron gall ink** (high CT contrast — easy baseline)
- Carbonized in a cookie tin over a campfire (oxygen-poor environment mimicking Vesuvius)
- Scanned on a benchtop Bruker SkyScan 1173
- Available on the data page
- **Use case:** Controlled validation of ink detection approaches, especially useful for verifying FFT spectral signatures since you know exactly where ink is

### 1.5 Data Access Libraries

| Tool | Language | Description |
|------|----------|-------------|
| `vesuvius` | Python | Direct access to scroll data without local storage |
| `vesuvius-c` | C | Same, in C |
| `vesuvius-phalanx` | Python | CLI + library for flexible volume/fragment access |
| `vesuvius-gui` | — | Single-binary GUI for rendering volumes/segments on-the-fly |
| `llfio-chunkloader` | C++ (Python-integrable) | Chunk-based access, faster than Zarr |
| `preprocessed-data` | Python | Pre-processed .zarr format for faster ink detection training |

---

## 2. Sinogram-Domain Processing Strategy

### 2.1 The Case for Raw Projections

The publicly released data consists of **reconstructed volumes** — the output of tomographic reconstruction pipelines (filtered back projection or iterative methods). Every step in reconstruction makes choices:
- Ramp filter design and windowing
- Ring artifact correction
- Interpolation schemes
- Phase retrieval parameters (especially for ESRF phase-contrast data)
- Bit depth reduction (some data downsampled to uint8)

These choices are optimized for general-purpose visibility, not for detecting subtle carbon ink contrast on carbonized papyrus substrate. Signal that exists in the raw projections may be suppressed or distorted.

### 2.2 Fourier Slice Theorem — Why FFT is Native to Sinogram Space

The **Fourier Slice Theorem** (also: Projection-Slice Theorem, Central Section Theorem) states:

> The 1D Fourier transform of a parallel-beam projection at angle θ equals a radial slice through the 2D Fourier transform of the object at the same angle θ.

Mathematically: `F₁{p_θ(s)} = F₂{f(x,y)}` evaluated along the line at angle θ through the origin.

**Implication:** Spectral analysis on sinograms is not a workaround — it is arguably more natural than FFT on reconstructed voxels. You're operating in the domain where the data was actually captured, before any reconstruction-induced spectral artifacts.

**Key references:**
- Fourier Slice Theorem: [Wikipedia](https://en.wikipedia.org/wiki/Projection-slice_theorem)
- Radon Transform: [Wikipedia](https://en.wikipedia.org/wiki/Radon_transform)
- Visual introduction: [Rigaku — How Does CT Reconstruction Work?](https://rigaku.com/products/imaging-ndt/x-ray-ct/learning/blog/how-does-ct-reconstruction-work)
- Textbook treatment: [Medical Imaging Systems, Ch. 8 — NCBI](https://www.ncbi.nlm.nih.gov/books/NBK546157/)

### 2.3 Angular-Dependent Ink Contrast

A critical advantage of sinogram-domain work: **ink contrast varies with projection angle.**

Carbon ink on carbonized papyrus is a tiny density difference. At specific projection angles, the X-ray path length through an ink deposit vs bare papyrus changes. This angular dependence is preserved in the sinograms but gets **averaged out during standard reconstruction**. There may exist projection angles where ink signal-to-noise is significantly higher than in the reconstructed volume.

### 2.4 Challenges in Sinogram Space for Rolled Scrolls

- In reconstructed space, papyrus layers are spatially localized. In sinogram space, every projection mixes signal from every layer the beam passed through.
- Fiber-notching (removing known papyrus fiber frequencies) is harder because fiber orientations map to sinogram features convolved with the full scroll geometry.
- Kerning detection requires identifying fine spatial periodicity through curved, compressed geometry.

### 2.5 Obtaining Raw Projection Data

**Current status:** The Vesuvius Challenge data repository provides only reconstructed volumes, not raw sinograms/projections.

**Diamond Light Source (I12):**
- Raw data from beamtime sessions is stored for ~30 days on disk, then archived to tape
- Data is accessible to registered session users via ICAT archive: https://icat.diamond.ac.uk
- After 3 years, data can potentially be made open-access under CC-BY-4.0
- The original Herculaneum scans were performed in 2019-2023 — they may be past the 3-year embargo
- I12 beamline specifics: energy range 53-150 keV, tomography data can be several TB per 3-day session
- **Contact:** Beamline scientist or EduceLab team to inquire about raw projection availability

**ESRF (BM18):**
- BM18 is a 220m-long beamline using filtered white beam (no crystal monochromator), 50-280 keV
- Phase-contrast imaging with up to 36m propagation distance
- The ESRF scans are newer (2025) — raw data more likely to still be accessible
- ESRF has its own data policy and portal
- **Contact:** Paul Tafforeau (BM18 scientist in charge)

**Recommended approach:**
1. Ask on the Vesuvius Challenge Discord (most active community channel)
2. Email EduceLab team directly: info@scrollprize.org
3. For Diamond Light Source specifically, the PI (likely Brent Seales) could request data retrieval from tape via ICAT
4. For ESRF data, contact Paul Tafforeau directly

---

## 3. Spectral FFT Pipeline — Current Research Angles

### 3.1 Fiber Frequency Characterization and Removal

Papyrus is constructed from two perpendicular layers of plant strips. This creates:
- Two strong directional frequency peaks at known orientations (horizontal strips vs vertical strips)
- These are identifiable in FFT and can be **notch-filtered** to isolate residual signal
- Residuals include: ink deposits, damage/voids, and potentially kerning periodicity

This is the **same RESIDUALS methodology** Brian uses in LiDAR archaeological feature detection — characterize known background, remove it, study what remains.

### 3.2 Kerning Detection via Spectral Analysis

**Hypothesis:** The spacing between letter strokes (kerning) may be more metronomic than the letter shapes themselves, because it reflects the scribe's motor habit of advancing the pen.

**Considerations:**
- Ancient Greek had no word spaces — you're looking for stroke-to-stroke spacing, not word-level periodicity
- Greek scribes were not monospaced — omega vs iota creates variable widths
- Expected spatial frequencies: ~2-4mm stroke spacing depending on the hand
- The signal may be a **broadband spectral hump** rather than a sharp peak
- **Critical validation:** Compare spectral energy in the kerning frequency band between regions with confirmed text (from existing ink detection) vs regions known to be blank

### 3.3 Proposed Pipeline

1. FFT the surface volume (or raw sinogram if obtainable)
2. Identify and notch-filter known papyrus fiber frequency bands
3. Look for periodic energy in the writing direction at spatial frequencies consistent with Greek letter widths
4. Output heatmap of "text likelihood" per region
5. Feed this heatmap as an auxiliary channel into nnU-Net, or use as post-processing mask

---

## 4. nnU-Net Integration Strategy

### 4.1 Why nnU-Net Outperforms Custom Architectures

nnU-Net's advantage is not primarily architectural — it's the **automated pipeline engineering**: preprocessing, data augmentation, training schedule, and postprocessing are all self-configured based on dataset fingerprinting. Years of medical imaging community iteration are baked in.

### 4.2 Incorporating Custom Features

Brian's signal processing insights don't have to compete with nnU-Net — they can ride on top of it:
- **FFT-derived channels:** Feed spectral features (fiber-removed residuals, kerning heatmaps) as additional input channels alongside raw CT
- **Multi-energy stacking:** Where available (fragments with 54keV + 88keV), stack different energy scans as separate input channels for richer contrast
- **Text-likelihood prior:** Use kerning detection output as attention mask or auxiliary loss signal

### 4.3 Multi-Scroll Pretraining

- Pretrain on fragments (supervised ink labels available)
- Fine-tune on Scroll 5 (PHerc. 172) where ink is visible in raw CT — easier domain
- Transfer to Scroll 1 (competition scroll) — harder domain

---

## 5. Key References and Links

### Papers
- **EduceLab-Scrolls dataset paper:** Parsons et al., "EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT," arXiv:2304.02084 — [https://arxiv.org/abs/2304.02084](https://arxiv.org/abs/2304.02084)
- **Ink readability paper:** "From invisibility to readability: Recovering the ink of Herculaneum" — suggested minimum resolution of 7.91µm for ink detection
- **Phase-contrast ink detection (2015):** Mocella et al., "Revealing letters in rolled Herculaneum papyri by X-ray phase-contrast imaging," Nature Communications
- **Grand Prize results paper:** "The final columns of PHerc.Paris. 4 revealed through virtual unwrapping" (2023 Grand Prize)

### Data
- **Main data page:** [https://scrollprize.org/data](https://scrollprize.org/data)
- **Scrolls:** [https://scrollprize.org/data_scrolls](https://scrollprize.org/data_scrolls)
- **Fragments:** [https://scrollprize.org/data_fragments](https://scrollprize.org/data_fragments)
- **S3 bucket:** `s3://vesuvius-challenge-open-data/`
- **EduceLab GitHub:** [https://github.com/educelab/EduceLab-Scrolls](https://github.com/educelab/EduceLab-Scrolls)

### Code and Tools
- **Vesuvius Challenge monorepo (villa):** [https://github.com/ScrollPrize/villa](https://github.com/ScrollPrize/villa)
- **Grand Prize winning ink detection (TimeSformer):** [https://github.com/younader/Vesuvius-Grandprize-Winner](https://github.com/younader/Vesuvius-Grandprize-Winner)
- **ThaumatoAnakalyptor (auto-segmentation):** [https://github.com/schillij95/ThaumatoAnakalyptor](https://github.com/schillij95/ThaumatoAnakalyptor)
- **Volume Cartographer (Julian's fork with OFS):** [https://github.com/schillij95/volume-cartographer-papyrus](https://github.com/schillij95/volume-cartographer-papyrus)
- **Community projects index:** [https://scrollprize.org/community_projects](https://scrollprize.org/community_projects)
- **Khartes (segment mesh tool):** Listed in community projects
- **Scroll Viewer (browser-based volume viewer):** By Luke Farritor, listed in community projects
- **3D volumetric ink detection (no segmentation needed):** By Ryan Chesler — works on full scroll data in 3D without segmentation or flattening

### Scanning Facilities
- **Diamond Light Source I12:** [https://www.diamond.ac.uk/Instruments/Capabilities/High-Pressure/Beamlines.html](https://www.diamond.ac.uk/Instruments/Capabilities/High-Pressure/Beamlines.html) — Energy 53-150 keV, beamsize up to 100mm × 30mm
- **ESRF BM18:** [https://www.esrf.fr/home/UsersAndScience/Experiments/BM18.html](https://www.esrf.fr/home/UsersAndScience/Experiments/BM18.html) — 220m beamline, 50-280 keV polychromatic, up to 36m phase-contrast propagation
- **Diamond data access/retrieval:** [https://www.diamond.ac.uk/Users/Experiment-at-Diamond/IT-User-Guide/Not-at-DLS/Retrieve-data.html](https://www.diamond.ac.uk/Users/Experiment-at-Diamond/IT-User-Guide/Not-at-DLS/Retrieve-data.html)
- **Diamond data archive (ICAT/TopCAT):** https://icat.diamond.ac.uk
- **Diamond open-access policy:** Data can be made open-access under CC-BY-4.0 three years after collection; extensions possible by PI request

### Community
- **Discord:** Primary community channel (link from scrollprize.org)
- **Vesuvius Challenge Substack:** [https://scrollprize.substack.com](https://scrollprize.substack.com)
- **FAQ:** [https://scrollprize.org/faq](https://scrollprize.org/faq)
- **Contact:** info@scrollprize.org

---

## 6. Strategic Notes for the Agent

### Unique Angle
Brian's approach — sinogram-domain spectral analysis with fiber notching and kerning detection — is **not represented in the existing community work**. The community has focused heavily on:
1. Better segmentation (ThaumatoAnakalyptor, Volume Cartographer improvements)
2. Better ink detection ML (TimeSformer, domain adaptation, iterative labeling)
3. 3D volumetric approaches that skip segmentation entirely

Nobody appears to be working in sinogram/projection space or applying signal processing fundamentals from the Fourier Slice Theorem to extract features before reconstruction. This is a genuinely novel angle.

### Connection to Brian's Broader Research Pattern
This work fits Brian's unifying thread: **finding exploitable structure at boundaries in dynamic/recursive systems**. The sinogram approach treats the scroll not as a static 3D object but as a signal observed through a measurement process, and seeks to exploit structure in the measurement domain itself. Same philosophy as RESIDUALS (characterize background, study residuals), same philosophy as the SHA-256 attractor analysis (exploit structure in the transform domain, not the output domain).

### Practical Next Steps
1. Download fragment data with dual-energy scans for FFT validation experiments
2. Reach out via Discord/email for raw projection data access
3. Run spectral analysis on confirmed-text vs blank regions to validate kerning hypothesis
4. Feed validated spectral features as additional nnU-Net input channels
5. Consider Scroll 5 as easier training domain before transferring to Scroll 1

### Citation Requirement
Any publication using EduceLab-Scrolls data must cite:
> Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT. ArXiv [Cs.CV]. https://doi.org/10.48550/arXiv.2304.02084

---

*Document prepared for Brian's local Opus agent. Last updated: March 2026.*
