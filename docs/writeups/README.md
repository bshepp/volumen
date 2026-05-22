# Vesuvius Challenge — Surface Detection: Winning Solutions & Writeups

Competition: [Vesuvius Challenge - Surface Detection](https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection)
Deadline: Feb 27, 2026 | Prize: $200,000 | Teams: 1,391

## Writeup Files

All 26 solutions with published writeups. Each has a companion asset folder for images/diagrams.

| # | File | Team | Score | Notebooks / Repos |
|---|------|------|-------|-------------------|
| 1 | [01-1st-place.md](01-1st-place.md) | Vesuvius Team (PaulG) | 0.627 | [GitHub](https://github.com/Paul-G2/VesuviusSurfaceDetection), [Notebook](https://www.kaggle.com/code/tonylica/nnunet-4-model-7-5-2-1-final-submit-so-long) |
| 2 | [02-2nd-place.md](02-2nd-place.md) | risk of overfitting (Marius Heuser) | 0.622 | [Notebook](notebooks/2nd-place-MariusHeuser/) |
| 3 | [03-3rd-place.md](03-3rd-place.md) | W & A (Arunodhayan) | 0.620 | [Notebook](notebooks/3rd-place-Arunodhayan/) |
| 4 | [04-4th-place.md](04-4th-place.md) | Starry | 0.619 | |
| 5 | [05-5th-place.md](05-5th-place.md) | Dieter (Christof Henkel) | 0.619 | |
| 6 | [06-6th-place.md](06-6th-place.md) | #hui | 0.618 | |
| 7 | [07-7th-place.md](07-7th-place.md) | DECEM | 0.618 | [Notebook](notebooks/rank-7-DECEM/) |
| 8 | [08-8th-place.md](08-8th-place.md) | lingyundev | 0.616 | |
| 9 | [09-9th-place.md](09-9th-place.md) | tingyi | 0.616 | [Notebook](notebooks/9th-place-tingyi/) |
| 10 | [10-10th-place.md](10-10th-place.md) | Vibes & Scrolls Trade-off (Tom) | 0.614 | [GitHub](https://github.com/tom99763/10th-place-solution-Vesuvius-Challenge-Surface-Detection), [Notebooks](notebooks/10th-place-Tom/) |
| 11 | [11-11th-place.md](11-11th-place.md) | Aindriu | 0.613 | |
| 12 | [12-12th-place.md](12-12th-place.md) | E. Honda. | 0.613 | |
| 13 | [13-18th-place.md](13-18th-place.md) | suguuuuu | 0.609 | |
| 14 | [14-24th-place.md](14-24th-place.md) | Soot-Sayers (Francois Lemarchand) | 0.607 | |
| 15 | [15-25th-place.md](15-25th-place.md) | less submissions | 0.607 | |
| 16 | [16-27th-place.md](16-27th-place.md) | SilkRoad | 0.605 | |
| 17 | [17-35th-place.md](17-35th-place.md) | Suzuki Taichi | 0.604 | [GitHub](https://github.com/taichiiiiiiii/Vesuvius-Challenge---Surface-Detection) |
| 18 | [18-43rd-place.md](18-43rd-place.md) | lucky is all you need | 0.600 | |
| 19 | [19-86th-place.md](19-86th-place.md) | CPMP | 0.588 | |
| 20 | [20-88th-place.md](20-88th-place.md) | let's Seeee | 0.588 | |
| 21 | [21-110th-place.md](21-110th-place.md) | Jaiaaryan | 0.582 | |
| 22 | [22-113th-place.md](22-113th-place.md) | Pradeep R | 0.582 | |
| 23 | [23-114th-place.md](23-114th-place.md) | Tao Li | 0.582 | [Notebooks](notebooks/rank-114-tonyai007/) |
| 24 | [24-117th-place.md](24-117th-place.md) | Chris Deotte | 0.581 | |
| 25 | [25-123rd-place.md](25-123rd-place.md) | Osman Bayram | 0.579 | [Notebook](notebooks/rank-123-osman0/) |
| 26 | [26-199th-place.md](26-199th-place.md) | Eng Adam Al mohammedi | 0.572 | [Notebook](notebooks/rank-199-engadam/) |

Our best: **0.449 private** (V12) — gap to 1st: ~0.178

---

## Key Findings from Solution Analysis

### 1st Place (0.627) — PaulG / Vesuvius Team

Full writeup available in [repos/VesuviusSurfaceDetection/README.md](repos/VesuviusSurfaceDetection/README.md).

- **nnU-Net ensemble** (4 models, weighted fusion of softmax probabilities)
- Patch sizes: 128 (baseline, 4000 epochs) + fine-tuned 192, 256 + from-scratch 192
- Best submission used threshold 0.26
- **Post-processing:** binary_closing (sphere r=3) -> height-map patching (linear interpolation) -> LUT 1-voxel hole plugging -> binary_fill_holes
- Started from Jirka's public notebook

### 2nd Place (0.622) — Marius Heuser

- Dual nnU-Net ResEnc ensemble (fold 2 + fold 3)
- **"A postprocessing win"** — global interpolation pipeline
- Multiple thresholds (0.2, 0.5, 0.7) as fallbacks
- **Euler number (beta1)** to decide which components need surface interpolation
- Curved sheet fitting: PCA -> UV grid -> griddata interpolation -> Numba rasterization
- Topology-aware: skip interpolation when surfaces are already single-sheet

### 3rd Place (0.620) — Arunodhayan

- nnU-Net cascade (3d_cascade_fullres), ClDice loss
- Stage 1: weighted ensemble of 2 checkpoints (4000 epochs)
- Stage 2: cascade fed with stage-1 predictions
- **Ridge-based post-processing:** inverse EDT dilation + Hessian ridge detection (threshold 0.20)
- Z-consistency pruning: keep slices connected to neighbors
- TTA: flips + rotations

### 7th Place (0.618) — DECEM

- nnUNetResEncUNetMPlans, 3d_lowres, **Skeleton Recall loss**, 2000 epochs
- **Frangi sheetness filter** (Hessian-based ridge/sheet detection, sigma=6)
- **Coherence-Enhancing Diffusion (CED)** — structure-tensor diffusion (300 steps)
- Anisotropic morphological closing (z_radius=2, xy_radius=1)
- Ensemble: 2 training runs, probability averaging

### 10th Place (0.614) — Tom

- **6-stage sequential refinement cascade** (not post-processing)
- Stage 1: 6 models (ResEnc + PrimusB transformer), TTA ensemble
- Stages 2-5: refinement UNets taking volume + previous prediction
- Stage 6: DeformDynUnetV2 (diffeomorphic refinement)
- CC filtering: min 3000 voxels

---

## Key Themes Across Top Solutions

1. **nnU-Net is the backbone** — 1st, 2nd, 3rd, 7th, 9th all used nnU-Net variants
2. **Post-processing is decisive** — 2nd place explicitly "a postprocessing win"; many teams spent more effort here than on model architecture
3. **Ensemble is standard** — 2-6 model ensembles with weighted probability fusion
4. **Topology-aware processing** — Euler numbers, sheet fitting, surface interpolation distinguish top solutions
5. **Epoch count is NOT the bottleneck** — 1st place fine-tuned at 250 epochs hit 0.620 vs 0.627 at 4000 epochs; the gain came from ensemble diversity, not longer training
6. **Multiple patch sizes** — 1st place used 128, 160, 192, 224, 256 patch sizes for diversity
7. **TTA** — Mirror/flip TTA used by most top teams
8. **Specialized losses** — Skeleton Recall (7th), ClDice (3rd), MedialSurfaceRecall (9th)

---

## Downloaded Notebooks

Located in `notebooks/` subdirectory.

| Directory | Author | Rank | Description |
|-----------|--------|------|-------------|
| `2nd-place-MariusHeuser/` | Marius Heuser | 2nd | Global interpolation inference |
| `3rd-place-Arunodhayan/` | Arunodhayan | 3rd | nnU-Net cascade + ridge post-proc |
| `9th-place-tingyi/` | tingyi | 9th | nnU-Net prediction (super-conservative) |
| `10th-place-Tom/` | Tom | 10th | 6-stage sequential pipeline + post-proc writeup |
| `rank-7-DECEM/` | DECEM | 7th | nnU-Net + Frangi/CED post-processing |
| `rank-114-tonyai007/` | Tao Li | 114th | SE-ResNeXt + combo loss training + inference |
| `rank-123-osman0/` | Osman Bayram | 123rd | TPU training |
| `rank-199-engadam/` | Eng Adam | 199th | Mixed F16 multi-GPU |
| `top-inference-Innat/` | Innat | — | Top-voted inference (567 votes) |
| `train-3d-TPU-Innat/` | Innat | — | TPU training (264 votes) |
| `top-score-TonyLi/` | Tony Li | — | Best public score 0.552 (455 votes) |
| `nnunet-training-Jirka/` | Jirka | — | nnU-Net training pipeline (254 votes) |
| `postproc-killer-ant/` | hengck23 | — | Surface splitting via ray-casting |
| `yu4u-nnunet-ensemble/` | yu4u | — | nnU-Net ensemble with rot90 |
| `nnunet-inference-pp/` | nyanracingcat | — | nnU-Net inference + post-processing |
| `wnet3d-nnunet-ensemble/` | pr4deepr | — | WNet3D + nnU-Net ensemble |
| `skeletonize-strategy/` | Guillermo Petcho | — | Skeletonization strategy |

## Cloned GitHub Repos

Located in `repos/` subdirectory. Key repos:

| Repo | Owner | Relevance |
|------|-------|-----------|
| `VesuviusSurfaceDetection/` | Paul-G2 | **1st place full writeup + images** |
| `ScrollSlabViewer/` | Paul-G2 | 1st place team's 3D volume viewer |
| `10th-place-solution-*/` | tom99763 | 10th place DeformNet code |
| `Vesuvius-Challenge---Surface-Detection/` | taichiiiiiiii | Possibly 35th place (Suzuki Taichi) |

Full repo index: [repos/repos_index.json](repos/repos_index.json) (29 repos total)

---

## Suggested Integration Priorities

Based on the analysis, the highest-impact improvements for our pipeline:

1. **Multi-patch ensemble** — train at 128, 192, 256 patch sizes and fuse weighted probabilities (1st place used 4 models with weights 0.12/0.28/0.18/0.42)
2. **Post-processing upgrades** (this is the differentiator):
   - Height-map patching with hole-count validation (1st place)
   - Euler topology check before interpolation (2nd place)
   - Frangi sheetness + CED (7th place)
   - Ridge detection post-processing (3rd place)
3. **TTA** — systematic mirror/flip TTA at inference time
4. **Specialized losses** — Skeleton Recall (7th), ClDice (3rd), MedialSurfaceRecall (9th)
5. **Threshold tuning** — 1st place used 0.26; different thresholds shifted private LB by 0.007

**Note on epoch count:** 1st place showed minimal difference between 250-epoch fine-tuned models (0.620 private) and 4000-epoch from-scratch (0.627 private). The gap was driven by ensemble diversity and post-processing, not training duration. Our 200-epoch training is in the right ballpark.

---

## How to Use

1. Open writeup URLs in browser (logged into Kaggle)
2. Paste content into the `## Summary` section of each .md file
3. Save images/screenshots into the companion asset folder
4. The structured sections (Architecture, Training, Post-Processing, etc.) can be filled in from the writeup content
