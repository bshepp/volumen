# AWS Training Guide for Vesuvius Surface Detection

**Alternative compute:** See `COMPUTE_OPTIONS.md` for HF Pro, Colab Pro, and Kaggle. AWS instances are currently terminated; this guide is preserved for relaunch.

## Upload code to S3 (before the next run)

The instance gets code from S3 at launch (see `aws/user-data.sh`). To deploy your latest local code so the **next** run uses it:

**From repo root (PowerShell):**
```powershell
.\aws\upload-code-to-s3.ps1
```

**Or manually:**
```powershell
aws s3 sync src/ s3://vesuvius-challenge-training-290318/code/src/ --delete
aws s3 cp requirements.txt s3://vesuvius-challenge-training-290318/code/requirements.txt
```

- **New instance:** Launch as usual; user-data will `aws s3 sync` this code onto the instance.
- **Existing instance:** SSH in and run `aws s3 sync s3://vesuvius-challenge-training-290318/code/ /home/ubuntu/vesuvius/code/ --region us-east-1`, then restart training if needed.

---

## Quick Start

### 1. Launch Instance
- **Current:** g5.xlarge (A10G 24GB, ~$1.01/hr on-demand, ~$0.35/hr spot)
- **Budget option:** g4dn.xlarge (T4 16GB, ~$0.53/hr on-demand)
- **AMI:** Deep Learning AMI (Ubuntu 22.04) — comes with PyTorch, CUDA, etc.
- **Storage:** 150 GB gp3 (dataset is ~27 GB, outputs ~2 GB)

### 2. Upload Data
```bash
# Option A: Upload from local (slow)
scp -r vesuvius-challenge-surface-detection/ ubuntu@<IP>:/home/ubuntu/data/

# Option B: Download from Kaggle directly on instance
pip install kaggle
kaggle competitions download -c vesuvius-challenge-surface-detection
unzip vesuvius-challenge-surface-detection.zip -d /home/ubuntu/data/vesuvius-challenge-surface-detection
```

### 3. Upload Code
```bash
scp -r src/ configs/ requirements.txt run_training.sh ubuntu@<IP>:/home/ubuntu/vesuvius/
```

### 4. Install Dependencies
```bash
ssh ubuntu@<IP>
cd /home/ubuntu/vesuvius
pip install -r requirements.txt
```

### 5. Run Training

The `user-data.sh` script automatically launches V2 training on instance boot. To run manually or switch pipelines:

```bash
# Pipeline V2 (default — Focal + DeepSup + SkeletonRecall, ~8-12 hrs on A10G)
python -m src_v2.train \
    --data-dir /home/ubuntu/vesuvius/data/vesuvius-challenge-surface-detection \
    --output-dir /home/ubuntu/vesuvius/outputs_v2 \
    --epochs 200 --patch-size 128 --base-filters 32 --depth 4 \
    --focal-gamma 2.0 --skeleton-dilation 2 --amp

# Pipeline V3 (multi-scale fusion, ~12-18 hrs on A10G)
python -m src_v3.train \
    --data-dir /home/ubuntu/vesuvius/data/vesuvius-challenge-surface-detection \
    --output-dir /home/ubuntu/vesuvius/outputs_v3 \
    --epochs 200 --patch-size 128 --base-filters 16 \
    --focal-gamma 2.0 --skeleton-dilation 2 --amp
```

To launch V3 instead of V2 on boot, set `PIPELINE=v3` in `user-data.sh`.

### 6. Download Results
```bash
scp ubuntu@<IP>:/home/ubuntu/vesuvius/outputs_v2/best_model_v2.pth ./outputs_aws/
scp ubuntu@<IP>:/home/ubuntu/vesuvius/outputs_v2/history_v2.json ./outputs_aws/
```

## Estimated Costs

| Instance | GPU | On-Demand $/hr | Spot $/hr | V2 Training (200 ep) | V3 Training (200 ep) |
|----------|-----|----------------|-----------|----------------------|----------------------|
| g5.xlarge | A10G 24GB | ~$1.01 | ~$0.35 | ~8-12 hrs | ~12-18 hrs |
| g4dn.xlarge | T4 16GB | ~$0.53 | ~$0.21 | ~20-25 hrs | ~30-40 hrs |

## Training Configuration

See `configs/default.yaml` and `configs/default_v3.yaml`. Key settings per pipeline:

| Setting | V1 (completed) | V2 (completed) | V3 (paused) |
|---------|------------|-------------|-------------|
| Patch size | 128³ | 128³ | 128³ |
| Base filters | 32 | 32 | 16 |
| Depth | 4 | 4 | 4/4/3 |
| Params | 27M | ~27M | ~15M |
| Loss | CE+Dice+clDice+Boundary | Focal+Dice+Skel+Boundary | Focal+Dice+Skel+Boundary |
| Optimizer | AdamW, lr=1e-3, cosine | AdamW, lr=1e-3, cosine | AdamW, lr=1e-3, cosine |
| Validation | scroll 26002 | scroll 26002 | scroll 26002 |

## Training History

All AWS training instances were **terminated on Feb 27, 2026** after checkpoints and histories were downloaded.

| Pipeline | Instance | GPU | Epochs | Best Val Loss | Best Surface Dice | Status |
|----------|----------|-----|--------|--------------|-------------------|--------|
| V1 | g4dn.xlarge | T4 16GB | 200/200 | 1.3639 | 0.1162 | Completed |
| V2 | g4dn.xlarge | T4 16GB | 200/200 | **0.6728** | **0.2538** | Completed |
| V3 | g5.xlarge | A10G 24GB | ~53/200 | 0.7016 | 0.2258 | NaN at ~ep55 |

**V3 NaN Issue (fixed):** Training diverged around epoch 55 due to FP16/AMP numerical instability. The best checkpoint (saved before NaN) is intact. NaN guards have been implemented: FP32 loss computation via `@torch.amp.custom_fwd(cast_inputs=torch.float32)` and `isfinite` skip in the training loop. To resume, load `checkpoint_v3_epoch50.pth`.

All checkpoints and `history_*.json` files are stored locally in `outputs_aws/v1/`, `v2/`, `v3/` and backed up in S3.

## Performance Optimizations (V2/V3)

Both V2 and V3 training scripts enable two performance flags on CUDA:

- **TF32 matmul precision** (`torch.set_float32_matmul_precision("medium")`): Uses Tensor Float 32 for matmuls on Ampere+ GPUs (A10G, A100). Faster with negligible accuracy impact.
- **cuDNN benchmark** (`torch.backends.cudnn.benchmark = True`): Auto-tunes convolution algorithms for fixed input sizes.

These are applied automatically in `main()` when running on CUDA. No flags needed.

**Removed:** `torch.compile(mode="reduce-overhead")` was tested during V3 epochs 7-26 and showed no measurable speedup for our 3D conv-heavy models (epoch times remained ~134 min, identical to pre-compile). The compilation overhead and checkpoint complexity (`_orig_mod.` key prefix) were not worth the zero benefit. Removed Feb 9, 2026.

## Kaggle Submission

The best model for submission is **V2** (`outputs_aws/v2/best_model_v2.pth`, val_loss=0.6728, surface Dice=0.2538) with the 1st place post-processing pipeline.

### Setup

1. Upload `best_model_v2.pth` as a Kaggle Model (slug: `vesuvius-v2-weights`, framework: `pytorch`)
2. Create a new Kaggle Notebook from `notebooks/submission.ipynb`
3. Add both datasets: competition data + your model weights
4. Add `imagecodecs` via Kaggle's Dependency Manager (Settings > Dependency Manager) — Kaggle's offline environment cannot `pip install`
5. Set GPU accelerator, commit and submit

### Submission notebook settings

```
MODEL_DIR = /kaggle/input/models/briansheppard/vesuvius-v2-weights/pytorch/default/1
PATCH_SIZE = 64        # reduced from 128 to fit T4 GPU memory
STRIDE = 48            # 25% overlap — good balance of speed vs quality
BATCH_SIZE = 2
USE_TTA = True         # 8-flip test-time augmentation
USE_POSTPROCESS = True # 1st place post-processing pipeline
```

### Results

| Version | Date | Description | Public LB | Private LB | Notes |
|---------|------|-------------|-----------|------------|-------|
| V5 | Feb 28 | Original postproc, TTA=True | 0.390 | 0.409 | First scored submission |
| V6–V9 | Feb 28–Mar 1 | 1st-place postproc, cuda/amp variants | — | — | Failed (timeouts/errors) |
| V10 | Mar 2 | 1st-place postproc + tuned settings | 0.405 | 0.426 | Previous best |
| V11 | Mar 2 | Latest iteration | — | — | Not scored |
| **V12** | **Mar 3** | **Latest iteration** | **0.433** | **0.449** | **Best submission** |

Best submission: **0.433 public / 0.449 private** (V12), up from 0.405/0.426 (V10) and 0.390/0.409 (V5). 11 total submissions, 3 scored.

### Lessons learned

- **Patch size matters for GPU memory**: `PATCH_SIZE=128` OOMs on Kaggle's T4 (15GB). `PATCH_SIZE=64` with `STRIDE=32` fits comfortably and runs at ~30 min/volume.
- **CPU inference is too slow**: The hidden test set has many volumes; CPU inference exceeds the 9-hour time limit.
- **`imagecodecs` must be pre-installed**: Kaggle submission kernels have no internet access. Use the Dependency Manager, not `pip install`.

## nnU-Net Training on AWS

The nnU-Net pipeline runs on a g5.xlarge (A10G 24GB) spot instance. Data is already on S3 from prior training runs — no upload needed.

### Launch

```powershell
# 1. Upload code (includes src_nnunet/)
.\aws\upload-code-to-s3.ps1

# 2. Launch spot instance
.\aws\launch-spot-nnunet.ps1
```

The instance automatically:
1. Syncs data + code from S3
2. Installs `nnunetv2`
3. Converts data to nnU-Net format (symlinks)
4. Runs `nnUNetv2_plan_and_preprocess`
5. Trains for 200 epochs with periodic S3 checkpoint uploads (every 30 min)
6. Uploads final model to `s3://vesuvius-challenge-training-290318/outputs_nnunet/`
7. Auto-shuts down 5 minutes after training completes

### Estimated cost

| Instance | GPU | Spot $/hr | Est. Training Time | Est. Total |
|----------|-----|-----------|--------------------|------------|
| g5.xlarge | A10G 24GB | ~$0.42 | ~10-12 hrs | **~$4-5** |

### Monitoring

```bash
# SSH in to check progress
ssh -i ~/.ssh/3body-compute.pem ubuntu@<IP>
tail -f /home/ubuntu/vesuvius/nnunet_training.log

# Or check setup log
sudo cat /var/log/vesuvius-setup.log
```

### Files

- `aws/launch-spot-nnunet.ps1` — Launch script (AMI: `ami-0016081b488c7376d`, PyTorch 2.7 DL AMI)
- `aws/user-data-nnunet.sh` — Bootstrap script (data sync, conversion, preprocessing, training, upload)
- `src_nnunet/convert_dataset.py` — Data format conversion
- `src_nnunet/README.md` — Full nnU-Net pipeline documentation

---

## Local Validation Results (5 epochs, reduced model)

From our test with a tiny model (1.6M params, 5 epochs):
- Score: 0.26 (raw) / 0.26 (post-processed)
- This is expected to be low — full training with 27M params for 200 epochs
  on the complete dataset should approach/exceed the 0.543 baseline.
