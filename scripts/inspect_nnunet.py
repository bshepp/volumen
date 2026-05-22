"""Inspect nnU-Net training outputs for model card generation."""
import json

with open(r"f:\kaggle\vesuvius_challenge\outputs_aws\nnunet\plans.json") as f:
    plans = json.load(f)

cfg = plans["configurations"]["3d_fullres"]
arch = cfg["architecture"]
ak = arch["arch_kwargs"]

print("=== 3d_fullres Configuration ===")
print(f"Patch size: {cfg['patch_size']}")
print(f"Batch size: {cfg['batch_size']}")
print(f"Spacing: {cfg['spacing']}")
print(f"Normalization: {cfg['normalization_schemes']}")
print()
print("=== Architecture ===")
print(f"Network: {arch['network_class_name']}")
print(f"Stages: {ak['n_stages']}")
print(f"Features: {ak['features_per_stage']}")
print(f"Conv op: {ak['conv_op']}")
print(f"Kernel sizes: {ak['kernel_sizes']}")
print(f"Strides: {ak['strides']}")
print(f"Conv per stage (encoder): {ak['n_conv_per_stage']}")
print(f"Conv per stage (decoder): {ak['n_conv_per_stage_decoder']}")

print()
with open(r"f:\kaggle\vesuvius_challenge\outputs_aws\nnunet\dataset.json") as f:
    ds = json.load(f)
print("=== Dataset ===")
print(json.dumps(ds, indent=2))

print()
with open(r"f:\kaggle\vesuvius_challenge\outputs_aws\nnunet\dataset_fingerprint.json") as f:
    fp = json.load(f)
print("=== Dataset Fingerprint ===")
print(json.dumps(fp, indent=2))

print()
with open(r"f:\kaggle\vesuvius_challenge\outputs_aws\nnunet\fold_all\training_log_2026_3_3_22_05_45.txt") as f:
    log = f.read()
print("=== Training Log (last 50 lines) ===")
for line in log.strip().split("\n")[-50:]:
    print(line)

print()
with open(r"f:\kaggle\vesuvius_challenge\outputs_aws\nnunet\fold_all\debug.json") as f:
    dbg = json.load(f)
print("=== Debug Info ===")
print(json.dumps(dbg, indent=2))
